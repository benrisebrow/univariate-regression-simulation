"""Run and resume the paired oblique-signal regression experiment."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from itertools import islice
import csv
import fcntl
import gzip
import io
import json
from pathlib import Path
import platform
import tempfile
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from .multidim_run import METHODS, NUMERICAL_ERRORS, _preparations, _score, _sha256, _write_json
from .oblique_signals import RIDGE_SHAPES, SHAPES, get_signal, householder, sample_latent
from .simulate import _error_detail, _init_worker
from .types import Fit

STUDY = Path("followup/oblique-signals")
MAIN_CONFIG = STUDY / "configs/main.json"
PILOT_CONFIG = STUDY / "configs/pilot.json"
RAW_NAME = "raw_losses.csv.gz"
ORIENTATIONS = ("aligned", "oblique")
FIELDS = (
    "shape", "orientation", "d", "n", "sigma", "repetition", "method", "test_mse",
    "train_seed", "test_seed", "model_seed", "status", "detail", "tuning",
)
SOURCES = (
    "oblique_run.py", "oblique_signals.py", "multidim_run.py", "multidim_forest.py",
    "multidim_spline.py", "multidim_neural.py", "methods.py", "neural.py",
    "neural_budget_model.py", "types.py",
)


@dataclass(frozen=True)
class Config:
    namespace: int
    master_seed: int
    dimensions: tuple[int, ...]
    sample_sizes: tuple[int, ...]
    large_d5_n: int | None
    noise_levels: tuple[float, ...]
    repetitions: int
    test_size: int

    def shapes_for(self, n):
        return RIDGE_SHAPES if n == self.large_d5_n else SHAPES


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
    options = json.loads(Path(path).read_text())
    for name in ("dimensions", "sample_sizes", "noise_levels"):
        options[name] = tuple(options[name])
        if not options[name] or len(options[name]) != len(set(options[name])):
            raise ValueError(f"Configuration requires distinct nonempty {name}")
    config = Config(**options)
    if not set(config.dimensions) <= {2, 3, 5} or min(config.sample_sizes) < 30:
        raise ValueError("Training sizes must be at least 30, and dimensions must be 2, 3, or 5")
    if config.large_d5_n is not None and (
        5 not in config.dimensions or config.large_d5_n <= max(config.sample_sizes)
    ):
        raise ValueError("The large sample size requires d=5 and must exceed the core sizes")
    if min(config.repetitions, config.test_size) < 1 or any(
        not np.isfinite(sigma) or sigma < 0 or round(100 * sigma) / 100 != sigma for sigma in config.noise_levels
    ):
        raise ValueError("Invalid repetition count, test size, or noise levels")
    return config


def jobs_for(config):
    sizes_by_dimension = {
        d: (*config.sample_sizes, config.large_d5_n) if d == 5 and config.large_d5_n is not None
        else config.sample_sizes
        for d in config.dimensions
    }
    return tuple(
        Job(d, n, sigma, repetition)
        for repetition in range(config.repetitions)
        for sigma in config.noise_levels
        for d, sizes in sizes_by_dimension.items()
        for n in sizes
    )


def cases_for(config, job):
    return tuple((shape, orientation) for shape in config.shapes_for(job.n)
                 for orientation in (ORIENTATIONS if shape in RIDGE_SHAPES else ("aligned",)))


def seeds_for(config, job):
    key = (config.master_seed, config.namespace, job.d, job.n, round(100 * job.sigma), job.repetition)
    seeds = {}
    for stream, name in enumerate(("train", "test", *METHODS)):
        dtype = np.uint32 if name == "random_forest" else np.uint64
        seeds[name] = int(np.random.SeedSequence((*key, stream)).generate_state(1, dtype=dtype)[0])
    return seeds


def _sample(n, d, sigma, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    return sample_latent(rng, n, d), rng.normal(0, sigma, size=n)


def _responses(latent_train, latent_test, train_noise, test_noise, shape, d):
    signal = get_signal(shape, d)
    training = signal(latent_train) + train_noise
    test = signal(latent_test) + test_noise
    training.setflags(write=False)
    test.setflags(write=False)
    return training, test


def _work(config, job, cases=None):
    start = monotonic()
    seeds = seeds_for(config, job)
    z_train, train_noise = _sample(job.n, job.d, job.sigma, seeds["train"])
    z_test, test_noise = _sample(config.test_size, job.d, job.sigma, seeds["test"])
    rotation = householder(job.d)
    cases = cases_for(config, job) if cases is None else cases
    fitted = {}
    timings = dict.fromkeys(METHODS, 0.0)
    for orientation in dict.fromkeys(presentation for _, presentation in cases):
        x_train, x_test = z_train, z_test
        if orientation == "oblique":
            x_train, x_test = z_train @ rotation, z_test @ rotation
        factories = _preparations((x_train + 1) / 2, (x_test + 1) / 2, seeds)
        fitted[orientation] = {}
        for name, family in zip(METHODS, factories, strict=True):
            method_start = monotonic()
            try:
                fitted[orientation][name] = family()
            except NUMERICAL_ERRORS as error:
                detail = _error_detail(error)

                def failure(y, detail=detail):
                    return Fit(None, status="fit_error", detail=detail)

                fitted[orientation][name] = failure, None
            timings[name] += monotonic() - method_start

    responses = {shape: _responses(z_train, z_test, train_noise, test_noise, shape, job.d)
                 for shape in dict.fromkeys(shape for shape, _ in cases)}
    rows = []
    for shape, orientation in cases:
        train_y, test_y = responses[shape]
        for name, (fit, query) in fitted[orientation].items():
            method_start = monotonic()
            status, detail, mse, _, tune = _score(fit, query, train_y, test_y, {})
            timings[name] += monotonic() - method_start
            rows.append({
                "shape": shape, "orientation": orientation, **asdict(job), "method": name, "test_mse": mse,
                "train_seed": seeds["train"], "test_seed": seeds["test"], "model_seed": seeds[name],
                "status": status, "detail": detail,
                "tuning": json.dumps(tune, sort_keys=True, separators=(",", ":"), allow_nan=False),
            })
    timings["total"] = monotonic() - start
    return rows, timings


def _write_rows(path, rows):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as temporary:
        destination = Path(temporary.name)
        try:
            with gzip.GzipFile(filename="", fileobj=temporary, mode="wb", compresslevel=5, mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)
            temporary.flush()
            destination.replace(path)
        finally:
            destination.unlink(missing_ok=True)


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected CSV columns in {path}")
        yield from reader


def row_job(row):
    return Job(int(row["d"]), int(row["n"]), float(row["sigma"]), int(row["repetition"]))


def validate_unit(config, job, rows):
    expected = [(shape, orientation, method) for shape, orientation in cases_for(config, job) for method in METHODS]
    if [(r["shape"], r["orientation"], r["method"]) for r in rows] != expected:
        raise ValueError(f"Unexpected row keys in {job}")
    seeds = seeds_for(config, job)
    for r in rows:
        if row_job(r) != job or (int(r["train_seed"]), int(r["test_seed"]), int(r["model_seed"])) != (
            seeds["train"], seeds["test"], seeds[r["method"]]
        ):
            raise ValueError(f"Setting or seed mismatch in {job}")
        if not isinstance(json.loads(r["tuning"]), dict):
            raise ValueError(f"Invalid tuning metadata in {job}")
        if r["status"] == "ok":
            mse = float(r["test_mse"])
            if not np.isfinite(mse) or mse < 0:
                raise ValueError(f"Invalid MSE in {job}")
        elif r["status"] not in ("fit_error", "predict_error") or not r["detail"] or r["test_mse"]:
            raise ValueError(f"Malformed failure in {job}")


def _read_unit(config, job, path):
    rows = list(read_rows(path))
    validate_unit(config, job, rows)
    return rows


def _manifest(config, checkpoints):
    manifest = {
        "configuration": asdict(config),
        "model_sources_sha256": {source: _sha256(Path(__file__).with_name(source)) for source in SOURCES},
    }
    path = checkpoints / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError(f"Configuration or model sources changed for {checkpoints}")
    if not path.exists():
        _write_json(path, manifest)
    return manifest


def _run(config, output, checkpoints, workers, max_jobs):
    manifest = _manifest(config, checkpoints)
    jobs = jobs_for(config)
    missing = []
    for job in jobs:
        path = checkpoints / job.filename
        if path.exists():
            try:
                _read_unit(config, job, path)
                continue
            except (ValueError, OSError, EOFError, KeyError) as error:
                print(f"Replacing invalid checkpoint {path.name}: {error}", flush=True)
        missing.append(job)
    todo = missing if max_jobs is None else missing[:max_jobs]
    prior = len(jobs) - len(missing)
    print(f"Checkpoints {prior}/{len(jobs)} · running {len(todo)} with {workers} workers", flush=True)
    start = logged = monotonic()
    method_totals = dict.fromkeys((*METHODS, "total"), 0.0)
    by_cell = {}

    def save(job, result, count):
        nonlocal logged
        rows, timings = result
        _write_rows(checkpoints / job.filename, rows)
        for method, elapsed in timings.items():
            method_totals[method] += elapsed
        by_cell.setdefault(f"d{job.d}-n{job.n}-sigma{round(100 * job.sigma):03d}", []).append(timings["total"])
        now = monotonic()
        if count in (1, len(todo)) or now - logged >= 30:
            logged = now
            print(f"Completed {prior + count}/{len(jobs)} units · {now-start:.1f}s", flush=True)

    if workers == 1:
        with threadpool_limits(limits=1):
            for count, job in enumerate(todo, 1):
                save(job, _work(config, job), count)
    elif todo:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            remaining = iter(todo)
            pending = {pool.submit(_work, config, job): job for job in islice(remaining, 2 * workers)}
            count = 0
            while pending:
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    job = pending.pop(future)
                    count += 1
                    save(job, future.result(), count)
                    if (next_job := next(remaining, None)) is not None:
                        pending[pool.submit(_work, config, next_job)] = next_job

    elapsed = round(monotonic() - start, 3)
    if len(todo) != len(missing):
        return False
    raw = output / RAW_NAME
    _write_rows(raw, (row for job in jobs for row in _read_unit(config, job, checkpoints / job.filename)))
    if todo or not (output / "run_manifest.json").exists():
        _write_json(output / "run_manifest.json", {
            **manifest, "workers": workers, "elapsed_seconds": elapsed, "units_in_final_invocation": len(todo),
            "units_total": len(jobs), "worker_seconds": method_totals,
            "timing_by_cell": {key: {"units": len(values), "seconds": sum(values)} for key, values in by_cell.items()},
            "python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}",
        })
    print(f"Wrote {raw}", flush=True)
    return True


def simulate(config, output, *, workers=1, max_jobs=None):
    output = Path(output)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    with (checkpoints / "simulation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another simulator is already writing to {output}") from error
        return _run(config, output, checkpoints, workers, max_jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-jobs", type=int)
    args = parser.parse_args()
    if args.workers < 1 or (args.max_jobs is not None and args.max_jobs < 0):
        parser.error("Workers must be positive and max-jobs nonnegative")
    config = read_config(args.config or (PILOT_CONFIG if args.pilot else MAIN_CONFIG))
    simulate(config, args.output or STUDY / ("pilot" if args.pilot else "results"),
             workers=args.workers, max_jobs=args.max_jobs)


if __name__ == "__main__":
    main()
