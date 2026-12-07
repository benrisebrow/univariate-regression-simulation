"""Paired multidimensional Monte Carlo simulation with resumable work units."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from itertools import islice
import csv
import fcntl
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform
import tempfile
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from .multidim_signals import SHAPES, TWO_COORDINATE_LAYOUTS, TWO_COORDINATE_SHAPES, get_signal, region_masks
from .simulate import _error_detail, _init_worker
from .types import Fit

STUDY = Path("followup/multidimensional")
MAIN_CONFIG = STUDY / "configs/main.json"
PILOT_CONFIG = STUDY / "configs/pilot.json"
RAW_NAME = "raw_losses.csv.gz"
METHODS = ("smoothing_spline", "random_forest", "neural_fixed")
REGIONS = ("left", "right", "boundary")
REGION_KEYS = ("left_interior", "right_interior", "boundary")
FIELDS = (
    "shape", "layout", "d", "n", "sigma", "repetition", "method", "test_mse",
    *(f"{region}_mse" for region in REGIONS), *(f"{region}_n" for region in REGIONS),
    "train_seed", "test_seed", "model_seed", "status", "detail", "tuning",
)
SOURCES = (
    "multidim_run.py", "multidim_signals.py", "multidim_neural.py", "multidim_spline.py",
    "multidim_forest.py", "neural.py", "methods.py", "functions.py", "types.py",
)
NUMERICAL_ERRORS = (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError)


@dataclass(frozen=True)
class Config:
    master_seed: int
    namespace: int
    shapes: tuple[str, ...]
    dimensions: tuple[int, ...]
    sample_sizes: tuple[int, ...]
    noise_levels: tuple[float, ...]
    repetitions: int
    test_size: int

    def cases(self, d):
        for shape in self.shapes:
            for layout in ("fixed", "stable", "switching"):
                yield shape, layout
            if d == 5 and shape in TWO_COORDINATE_SHAPES:
                for layout in TWO_COORDINATE_LAYOUTS:
                    yield shape, layout


@dataclass(frozen=True)
class Job:
    d: int
    n: int
    sigma: float
    repetition: int

    @property
    def filename(self):
        return f"r{self.repetition:03d}-n{self.n}-sigma{round(100 * self.sigma):03d}-d{self.d}.csv.gz"


def read_config(path):
    data = json.loads(Path(path).read_text())
    for name in ("shapes", "dimensions", "sample_sizes", "noise_levels"):
        data[name] = tuple(data[name])
        if not data[name] or len(set(data[name])) != len(data[name]):
            raise ValueError(f"Configuration requires distinct nonempty {name}")
    config = Config(**data)
    if not set(config.shapes) <= set(SHAPES) or not set(config.dimensions) <= {2, 3, 5}:
        raise ValueError("Unknown signal shape or dimension")
    if min(config.sample_sizes) < 30 or min(config.repetitions, config.test_size) < 1:
        raise ValueError("Invalid sample size, repetition count, or test size")
    if any(sigma < 0 or round(100 * sigma) / 100 != sigma for sigma in config.noise_levels):
        raise ValueError("Noise levels must be nonnegative with at most two decimal places")
    return config


def jobs_for(config):
    return tuple(
        Job(d, n, sigma, repetition)
        for repetition in range(config.repetitions)
        for sigma in config.noise_levels
        for n in config.sample_sizes
        for d in config.dimensions
    )


def seeds_for(config, job):
    key = (config.master_seed, config.namespace, job.n, round(100 * job.sigma), job.repetition)
    seeds = {}
    for index, stream in enumerate(("train", "test", *METHODS)):
        suffix = (index,) if index < 2 else (index, job.d)
        dtype = np.uint32 if stream == "random_forest" else np.uint64
        seeds[stream] = int(np.random.SeedSequence((*key, *suffix)).generate_state(1, dtype=dtype)[0])
    return seeds


def _sample(size, seed, sigma):
    rng = np.random.Generator(np.random.PCG64(seed))
    x = rng.uniform(0, 1, size=(size, 5))
    error = rng.normal(0, sigma, size=size)
    x.setflags(write=False)
    error.setflags(write=False)
    return x, error


def _preparations(train_x, test_x, seeds):
    from .multidim_forest import fit_multidim_forest, prepare_forest_queries
    from .multidim_neural import prepare_neural
    from .multidim_spline import prepare_thin_plate

    def spline():
        design = prepare_thin_plate(train_x)
        return design.fit, design.prepare_queries(test_x)

    def forest():
        x32 = np.ascontiguousarray(train_x, dtype=np.float32)
        query = prepare_forest_queries(test_x)

        def fit(y):
            return fit_multidim_forest(x32, y, seed=seeds["random_forest"])

        return fit, query

    def neural():
        return prepare_neural(train_x, seeds["neural_fixed"]).fit, test_x

    return (spline, forest, neural)


def _score(fit_factory, query, train_y, test_y, masks):
    try:
        fit = fit_factory(train_y)
    except NUMERICAL_ERRORS as error:
        fit = Fit(None, status="fit_error", detail=_error_detail(error))
    if fit.status != "ok":
        return fit.status, fit.detail, None, {}, fit.tuning
    try:
        predicted = np.asarray(fit.predict(query), dtype=np.float64)
        if predicted.shape != test_y.shape or not np.isfinite(predicted).all():
            raise ValueError("Wrong prediction shape or nonfinite predictions")
        with np.errstate(over="raise", invalid="raise"):
            squared_error = np.square(test_y - predicted)
            total = float(squared_error.mean())
            regional = {name: float(squared_error[mask].mean()) for name, mask in masks.items() if mask.any()}
        if not np.isfinite(total):
            raise ValueError("Nonfinite test MSE")
        return "ok", "", total, regional, fit.tuning
    except NUMERICAL_ERRORS as error:
        return "predict_error", _error_detail(error), None, {}, fit.tuning


def _work(config, job, cases=None):
    start = monotonic()
    seeds = seeds_for(config, job)
    train, train_noise = _sample(job.n, seeds["train"], job.sigma)
    test, test_noise = _sample(config.test_size, seeds["test"], job.sigma)
    train_x = train[:, :job.d]
    test_x = test[:, :job.d]
    original_masks = region_masks(test_x)
    masks = dict(zip(REGIONS, (original_masks[key] for key in REGION_KEYS), strict=True))
    counts = {region: int(mask.sum()) for region, mask in masks.items()}
    prep = {}
    elapsed = {}
    for method, prepare in zip(METHODS, _preparations(train_x, test_x, seeds), strict=True):
        method_start = monotonic()
        try:
            prep[method] = prepare()
        except NUMERICAL_ERRORS as error:
            detail = _error_detail(error)

            def failure(y, detail=detail):
                return Fit(None, status="fit_error", detail=detail)

            prep[method] = failure, None
        elapsed[method] = monotonic() - method_start
    rows = []
    for shape, layout in config.cases(job.d) if cases is None else cases:
        signal = get_signal(shape, layout, job.d)
        train_y = signal(train_x) + train_noise
        test_y = signal(test_x) + test_noise
        regional_masks = {} if layout == "fixed" else masks
        regional_counts = {} if layout == "fixed" else counts
        for method, (fit, query) in prep.items():
            method_start = monotonic()
            status, detail, loss, regional, tuning = _score(fit, query, train_y, test_y, regional_masks)
            elapsed[method] += monotonic() - method_start
            rows.append({
                "shape": shape, "layout": layout, **asdict(job), "method": method, "test_mse": loss,
                **{f"{region}_mse": regional.get(region) for region in REGIONS},
                **{f"{region}_n": regional_counts.get(region) for region in REGIONS},
                "train_seed": seeds["train"], "test_seed": seeds["test"], "model_seed": seeds[method],
                "status": status, "detail": detail,
                "tuning": json.dumps(tuning, sort_keys=True, separators=(",", ":"), allow_nan=False),
            })
    elapsed["total"] = monotonic() - start
    return rows, elapsed


def _write_rows(path, rows):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            with gzip.GzipFile(filename="", fileobj=temporary, mode="wb", compresslevel=5, mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)
            temporary.flush()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected CSV columns in {path}")
        yield from reader


def _read_unit(config, job, path):
    rows = list(read_rows(path))
    _validate_unit(config, job, rows)
    return rows


def _validate_unit(config, job, rows):
    seeds = seeds_for(config, job)
    expected = [(shape, layout, method) for shape, layout in config.cases(job.d) for method in METHODS]
    if [(row["shape"], row["layout"], row["method"]) for row in rows] != expected:
        raise ValueError(f"Unexpected set of results for {job}")
    for row in rows:
        if (int(row["d"]), int(row["n"]), float(row["sigma"]), int(row["repetition"])) != (
            job.d, job.n, job.sigma, job.repetition
        ):
            raise ValueError(f"Mismatched work unit {job}")
        if int(row["train_seed"]) != seeds["train"] or int(row["test_seed"]) != seeds["test"]:
            raise ValueError(f"Mismatched data streams for {job}")
        if int(row["model_seed"]) != seeds[row["method"]]:
            raise ValueError(f"Mismatched model stream for {job}")


def _write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n")
    temporary.replace(path)


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _checkpoint_manifest(config, checkpoint):
    payload = {
        "configuration": asdict(config),
        "model_sources_sha256": {source: _sha256(Path(__file__).with_name(source)) for source in SOURCES},
    }
    path = checkpoint / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(payload)):
        raise ValueError("Configuration or scientific source changed. Use a fresh output directory.")
    if not path.exists():
        _write_json(path, payload)
    return payload


def _run(config, output, checkpoints, workers, max_jobs):
    manifest = _checkpoint_manifest(config, checkpoints)
    jobs = jobs_for(config)
    missing = []
    for job in jobs:
        path = checkpoints / job.filename
        if path.exists():
            try:
                _read_unit(config, job, path)
                continue
            except (EOFError, KeyError, ValueError, OSError) as error:
                print(f"Replacing invalid checkpoint {path.name}: {error}", flush=True)
        missing.append(job)
    todo = missing if max_jobs is None else missing[:max_jobs]
    prior = len(jobs) - len(missing)
    print(f"Checkpoints {prior}/{len(jobs)} · running {len(todo)} on {workers} worker(s)", flush=True)
    start = log_start = monotonic()
    totals = {name: 0.0 for name in (*METHODS, "total")}
    by_cell = {}

    def save(job, result, count):
        nonlocal log_start
        rows, timings = result
        _write_rows(checkpoints / job.filename, rows)
        for name, seconds in timings.items():
            totals[name] += seconds
        cell_key = f"n{job.n}-d{job.d}"
        cell = by_cell.setdefault(cell_key, {"units": 0, "settings_evaluated": 0, "seconds": 0.0})
        cell["units"] += 1
        cell["settings_evaluated"] += len(rows) // len(METHODS)
        cell["seconds"] += timings["total"]
        now = monotonic()
        if count in (1, len(todo)) or now - log_start >= 30:
            log_start = now
            print(f"Completed {prior + count}/{len(jobs)} units · {now - start:.1f}s", flush=True)

    if workers == 1:
        with threadpool_limits(limits=1):
            for count, job in enumerate(todo, 1):
                save(job, _work(config, job), count)
    elif todo:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            remaining = iter(todo)
            pending = {pool.submit(_work, config, job): job for job in islice(remaining, workers * 2)}
            count = 0
            while pending:
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    job = pending.pop(future)
                    count += 1
                    save(job, future.result(), count)
                    if (next_job := next(remaining, None)) is not None:
                        pending[pool.submit(_work, config, next_job)] = next_job

    elapsed = round(monotonic() - start, 3)
    if len(todo) != len(missing):
        return False
    _write_rows(output / RAW_NAME, (row for job in jobs for row in _read_unit(config, job, checkpoints / job.filename)))
    if todo or not (output / "run_manifest.json").exists():
        _write_json(output / "run_manifest.json", {
            **manifest, "workers": workers, "elapsed_seconds": elapsed,
            "units_in_final_invocation": len(todo), "units_total": len(jobs),
            "worker_seconds": totals, "timing_by_cell": by_cell,
            "python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}",
        })
    print(f"Wrote {output / RAW_NAME}", flush=True)
    return True


def simulate(config, output, *, workers=1, max_jobs=None):
    output = Path(output)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    with (checkpoints / "simulation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is writing to {output}") from error
        return _run(config, output, checkpoints, workers, max_jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or (args.max_jobs is not None and args.max_jobs < 0):
        parser.error("Workers must be positive and max-jobs must be nonnegative")
    source = args.config or (PILOT_CONFIG if args.pilot else MAIN_CONFIG)
    output = args.output or STUDY / ("pilot" if args.pilot else "results")
    simulate(read_config(source), output, workers=args.workers, max_jobs=args.max_jobs)


if __name__ == "__main__":
    main()
