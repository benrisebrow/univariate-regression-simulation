"""Run and resume the matched regression regimes study."""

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

from .multidim_run import METHODS, NUMERICAL_ERRORS, _preparations, _sha256, _write_json
from .oblique_run import Job
from .regime_neural import prepare_full_neural
from .regime_signals import DIMENSIONS, SHAPES, get_signal, orientation_matrix, orientations_for, sample_latent
from .simulate import _error_detail, _init_worker
from .types import Fit

STUDY = Path("followup/method-regimes")
MAIN_CONFIG = STUDY / "configs/main.json"
PILOT_CONFIG = STUDY / "configs/pilot.json"
RAW_NAME = "raw_losses.csv.gz"
SENSITIVITY_NAME = "sensitivity_losses.csv.gz"
FULL_METHOD = "neural_full"
SENTINELS = {
    ("smooth_transition", "oblique"), ("jump", "aligned"),
    ("quadrants", "aligned"), ("radial_gaussian", "invariant"),
}
FIELDS = (
    "shape", "orientation", "d", "n", "sigma", "repetition", "method", "test_mse", "signal_mse",
    "train_seed", "test_seed", "model_seed", "status", "detail", "tuning",
)
SOURCES = (
    "regime_run.py", "regime_signals.py", "regime_neural.py", "oblique_signals.py", "oblique_run.py",
    "multidim_run.py", "multidim_forest.py", "multidim_spline.py", "multidim_neural.py",
    "methods.py", "neural.py", "neural_budget_model.py", "types.py",
)
CASES = tuple((shape, orientation) for shape in SHAPES for orientation in orientations_for(shape))


@dataclass(frozen=True)
class Config:
    namespace: int
    master_seed: int
    dimensions: tuple[int, ...]
    sample_sizes: tuple[int, ...]
    noise_levels: tuple[float, ...]
    repetitions: int
    test_size: int


def read_config(path):
    options = json.loads(Path(path).read_text())
    for key in ("dimensions", "sample_sizes", "noise_levels"):
        options[key] = tuple(options[key])
        if not options[key] or len(options[key]) != len(set(options[key])):
            raise ValueError(f"Configuration needs distinct nonempty {key}")
    config = Config(**options)
    if not set(config.dimensions) <= set(DIMENSIONS) or min(config.sample_sizes) < 30:
        raise ValueError("Use dimensions 2 and 5 and sample sizes of at least 30")
    if min(config.repetitions, config.test_size) < 1 or any(
        not np.isfinite(sigma) or sigma < 0 or round(100 * sigma) / 100 != sigma for sigma in config.noise_levels
    ):
        raise ValueError("Invalid repetition count, test size, or noise levels")
    return config


def jobs_for(config):
    return tuple(Job(d, n, sigma, repetition) for repetition in range(config.repetitions)
                 for d in config.dimensions for n in config.sample_sizes for sigma in config.noise_levels)


def is_sentinel(job, shape, orientation):
    return job.d == 5 and job.n == 2000 and (shape, orientation) in SENTINELS


def seeds_for(config, job):
    key = (config.master_seed, config.namespace, job.d, job.repetition)
    seeds = {}
    for stream, name in enumerate(("train", "test", *METHODS)):
        suffix = (stream,) if stream < 2 else (job.n, stream)
        dtype = np.uint32 if name == "random_forest" else np.uint64
        seeds[name] = int(np.random.SeedSequence((*key, *suffix)).generate_state(1, dtype=dtype)[0])
    seeds[FULL_METHOD] = seeds["neural_fixed"]
    return seeds


def _sample(n, d, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    return sample_latent(rng, n, d), rng.standard_normal(n)


def _paired_data(config, job, seeds):
    latent, noise = _sample(max(config.sample_sizes), job.d, seeds["train"])
    test, test_noise = _sample(config.test_size, job.d, seeds["test"])
    return latent[:job.n], noise[:job.n], test, test_noise


def _prepare(factory):
    try:
        return factory()
    except NUMERICAL_ERRORS as error:
        detail = _error_detail(error)

        def failed(y):
            return Fit(None, status="fit_error", detail=detail)

        return failed, None


def _score(fit_factory, query, train_y, test_y, test_truth):
    try:
        fit = fit_factory(train_y)
    except NUMERICAL_ERRORS as error:
        return "fit_error", _error_detail(error), None, None, {}
    if fit.status != "ok":
        return fit.status, fit.detail, None, None, fit.tuning
    try:
        predicted = np.asarray(fit.predict(query), dtype=np.float64)
        if predicted.shape != test_y.shape or not np.isfinite(predicted).all():
            raise ValueError("Wrong prediction shape or nonfinite predictions")
        with np.errstate(over="raise", invalid="raise"):
            mse = float(np.square(test_y - predicted).mean())
            signal_mse = float(np.square(test_truth - predicted).mean())
        return "ok", "", mse, signal_mse, fit.tuning
    except NUMERICAL_ERRORS as error:
        return "predict_error", _error_detail(error), None, None, fit.tuning


def _responses(z, noise, test, test_noise, d, sigma, shape):
    signal = get_signal(shape, d)
    train_y = signal(z) + sigma * noise
    truth = signal(test)
    test_y = truth + sigma * test_noise
    for item in (train_y, truth, test_y):
        item.setflags(write=False)
    return train_y, test_y, truth


def _work(config, job, cases=CASES):
    start = monotonic()
    seeds = seeds_for(config, job)
    latent, error, test, test_error = _paired_data(config, job, seeds)
    factories = {}
    timings = dict.fromkeys((*METHODS, FULL_METHOD), 0.0)
    for orientation in dict.fromkeys(presentation for _, presentation in cases):
        rotation = orientation_matrix(job.d, orientation)
        train_x = (latent @ rotation + 1) / 2
        test_x = (test @ rotation + 1) / 2
        prepared = {}
        for name, factory in zip(METHODS, _preparations(train_x, test_x, seeds), strict=True):
            method_start = monotonic()
            prepared[name] = _prepare(factory)
            timings[name] += monotonic() - method_start
        if any(is_sentinel(job, shape, orientation) for shape, case_orientation in cases if case_orientation == orientation):
            method_start = monotonic()
            prepared[FULL_METHOD] = _prepare(
                lambda: (prepare_full_neural(train_x, seeds[FULL_METHOD]).fit, test_x)
            )
            timings[FULL_METHOD] += monotonic() - method_start
        factories[orientation] = prepared

    responses = {shape: _responses(latent, error, test, test_error, job.d, job.sigma, shape)
                 for shape in dict.fromkeys(shape for shape, _ in cases)}
    rows = []
    for shape, orientation in cases:
        for method, (fit, query) in factories[orientation].items():
            if method == FULL_METHOD and not is_sentinel(job, shape, orientation):
                continue
            method_start = monotonic()
            status, detail, mse, clean_mse, tuning = _score(fit, query, *responses[shape])
            timings[method] += monotonic() - method_start
            rows.append({
                "shape": shape, "orientation": orientation, **asdict(job), "method": method,
                "test_mse": mse, "signal_mse": clean_mse,
                "train_seed": seeds["train"], "test_seed": seeds["test"], "model_seed": seeds[method],
                "status": status, "detail": detail,
                "tuning": json.dumps(tuning, sort_keys=True, separators=(",", ":"), allow_nan=False),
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


def validate_unit(config, job, rows, *, mode="both"):
    expected = []
    for shape, orientation in CASES:
        names = [] if mode == "sensitivity" else list(METHODS)
        if mode != "primary" and is_sentinel(job, shape, orientation):
            names.append(FULL_METHOD)
        expected.extend((shape, orientation, name) for name in names)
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
            if any(not np.isfinite(v) or v < 0 for v in (float(r["test_mse"]), float(r["signal_mse"]))):
                raise ValueError(f"Invalid MSE in {job}")
        elif (r["status"] not in ("fit_error", "predict_error") or not r["detail"]
              or r["test_mse"] or r["signal_mse"]):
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
    method_totals = dict.fromkeys((*METHODS, FULL_METHOD, "total"), 0.0)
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
    reports = [_read_unit(config, job, checkpoints / job.filename) for job in jobs]
    _write_rows(output / RAW_NAME, (row for block in reports for row in block if row["method"] != FULL_METHOD))
    _write_rows(output / SENSITIVITY_NAME, (row for block in reports for row in block if row["method"] == FULL_METHOD))
    if todo or not (output / "run_manifest.json").exists():
        _write_json(output / "run_manifest.json", {
            **manifest, "workers": workers, "elapsed_seconds": elapsed, "units_in_final_invocation": len(todo),
            "units_total": len(jobs), "worker_seconds": method_totals,
            "timing_by_cell": {key: {"units": len(values), "seconds": sum(values)} for key, values in by_cell.items()},
            "python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}",
        })
    print(f"Wrote primary and sensitivity archives to {output}", flush=True)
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
        parser.error("Workers must be positive and max-jobs must be nonnegative")
    config = read_config(args.config or (PILOT_CONFIG if args.pilot else MAIN_CONFIG))
    simulate(config, args.output or STUDY / ("pilot" if args.pilot else "results"),
             workers=args.workers, max_jobs=args.max_jobs)


if __name__ == "__main__":
    main()
