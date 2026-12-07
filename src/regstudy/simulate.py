"""Run a small or full paired simulation with atomic, resumable batches."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import islice
import csv
import fcntl
from dataclasses import asdict, dataclass
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .design import MAIN_CONFIG, STREAMS, Config, Scenario, derive_seeds, generate_data, generate_sample, load_config
from .functions import FUNCTIONS
from .types import Fit, METHODS, NEURAL_METHODS

FIELDS = (
    "function", "family", "n", "sigma", "repetition", "method",
    "test_mse", "status", "detail", *(f"{stream}_seed" for stream in STREAMS),
    "tuning", "region_mse",
)
RAW_NAME = "raw_losses.csv.gz"
MODEL_SOURCES = (
    "design.py", "functions.py", "methods.py", "neural.py", "simulate.py", "spline.py", "types.py",
)
_WORKER_LIMITS = None


def _error_detail(error):
    return f"{type(error).__name__}: {error}"


def fit_predictors(x, y, seeds, method_names=METHODS):
    """Fit the selected procedures using a common training sample."""
    classical = tuple(method for method in method_names if method not in NEURAL_METHODS)
    neural = tuple(method for method in method_names if method in NEURAL_METHODS)
    fits = {}
    if classical:
        from .methods import fit_methods

        fits.update(fit_methods(x, y, cv_seed=seeds["cv"], forest_seed=seeds["forest"], method_names=classical))
    if neural:
        from .neural import fit_neural

        try:
            fits.update(fit_neural(x, y, neural_seed=seeds["neural"]))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as error:
            fits.update({name: Fit(None, status="fit_error", detail=_error_detail(error)) for name in neural})
    return {name: fits[name] for name in method_names}


def regenerate_fit(function, n, sigma, repetition, method, *, config=None, seeds=None):
    """Re-fit one procedure using its original training data and derived seeds."""
    config = config if isinstance(config, Config) else load_config(config)
    scenario = Scenario(function, int(n), float(sigma))
    derived = derive_seeds(config, scenario, int(repetition))
    if seeds is not None and {name: int(seeds[name]) for name in STREAMS} != derived:
        raise ValueError("Saved seeds do not match the selected repetition")
    seeds = derived if seeds is None else {name: int(seeds[name]) for name in STREAMS}
    x, y = generate_sample(config.design, scenario.function, scenario.n, scenario.sigma, seeds["train"])
    with threadpool_limits(limits=1):
        return fit_predictors(x, y, seeds, (method,))[method]


def region_masks(function, x):
    return {
        slug: (x >= left) & ((x <= right) if right == 1 else (x < right))
        for slug, left, right in FUNCTIONS[function].regions
    }


def run_repetition(config, scenario, repetition, *, seeds=None):
    seeds = derive_seeds(config, scenario, repetition) if seeds is None else seeds
    (train_x, train_y), (test_x, test_y) = generate_data(config, scenario, seeds)
    fits = fit_predictors(train_x, train_y, seeds)
    regions = region_masks(scenario.function, test_x)
    common = {
        "function": scenario.function,
        "family": FUNCTIONS[scenario.function].family,
        "n": scenario.n,
        "sigma": scenario.sigma,
        "repetition": repetition,
        **{f"{stream}_seed": seeds[stream] for stream in STREAMS},
    }
    rows = []
    for method, fit in fits.items():
        status, detail = fit.status, fit.detail
        test_mse = None
        regional = {}
        if status == "ok":
            try:
                predictions = np.asarray(fit.predict(test_x), dtype=np.float64)
                if predictions.shape != test_y.shape or not np.isfinite(predictions).all():
                    raise ValueError("Wrong prediction shape or nonfinite predictions")
                with np.errstate(over="raise", invalid="raise"):
                    squared_error = np.square(test_y - predictions)
                    test_mse = float(squared_error.mean())
                    regional = {
                        region: float(squared_error[mask].mean()) if mask.any() else None
                        for region, mask in regions.items()
                    }
                if not np.isfinite(test_mse):
                    raise ValueError("Nonfinite test MSE")
            except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as error:
                status, detail = "predict_error", _error_detail(error)
                test_mse, regional = None, {}
        rows.append({
            **common, "method": method, "test_mse": test_mse, "status": status, "detail": detail,
            "tuning": json.dumps(fit.tuning, sort_keys=True, separators=(",", ":"), allow_nan=False),
            "region_mse": json.dumps(regional, sort_keys=True, separators=(",", ":"), allow_nan=False),
        })
    return rows


@dataclass(frozen=True)
class Batch:
    scenario: Scenario
    start: int
    stop: int

    @property
    def filename(self):
        s = self.scenario
        return f"{s.function}-n{s.n}-sigma{round(100 * s.sigma):03d}-r{self.start:03d}-{self.stop:03d}.csv.gz"


def planned_batches(config):
    return [
        Batch(scenario, start, min(start + config.batch_size, config.repetitions))
        for scenario in config.scenarios
        for start in range(0, config.repetitions, config.batch_size)
    ]


def _worker(config, batch):
    return [
        row
        for repetition in range(batch.start, batch.stop)
        for row in run_repetition(config, batch.scenario, repetition)
    ]


def _init_worker():
    # Keep one numerical-library thread per worker. Forests themselves use one job.
    global _WORKER_LIMITS
    _WORKER_LIMITS = threadpool_limits(limits=1)


def _write_rows(path, rows):
    """Publish a whole gzip CSV atomically with a reproducible gzip header."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            with gzip.GzipFile(filename="", fileobj=temporary, mode="wb", compresslevel=5, mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as output:
                    writer = csv.DictWriter(output, FIELDS, lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)
            temporary.flush()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected CSV columns in {path}")
        yield from reader


def _validated_rows(path, batch, config):
    rows = list(read_rows(path))
    expected = [(rep, method) for rep in range(batch.start, batch.stop) for method in METHODS]
    observed = [(int(row["repetition"]), row["method"]) for row in rows]
    if observed != expected:
        raise ValueError("Checkpoint does not contain its planned repetitions and methods in order")
    scenario = batch.scenario
    for start in range(0, len(rows), len(METHODS)):
        repetition = int(rows[start]["repetition"])
        seeds = derive_seeds(config, scenario, repetition)
        for row in rows[start:start + len(METHODS)]:
            if (row["function"], int(row["n"]), float(row["sigma"])) != (scenario.function, scenario.n, scenario.sigma):
                raise ValueError("Checkpoint contains a different scenario")
            if any(int(row[f"{stream}_seed"]) != seeds[stream] for stream in STREAMS):
                raise ValueError("Checkpoint contains mismatched seeds")
    return rows


def _check_manifest(config, directory):
    digest = hashlib.sha256()
    for name in MODEL_SOURCES:
        source = Path(__file__).with_name(name)
        digest.update(name.encode())
        digest.update(source.read_bytes())
    manifest = json.dumps({"config": asdict(config), "model_sources_sha256": digest.hexdigest()}, indent=2) + "\n"
    path = directory / "manifest.json"
    if path.exists():
        if path.read_text() != manifest:
            raise ValueError(f"Configuration or model source changed for {directory}; use a new output directory")
    else:
        with tempfile.NamedTemporaryFile(dir=directory, mode="w", prefix=".manifest-", delete=False) as temporary:
            temporary.write(manifest)
            temporary_path = Path(temporary.name)
        temporary_path.replace(path)


def _checkpoint_progress(config, checkpoints, batches):
    todo = []
    for batch in batches:
        path = checkpoints / batch.filename
        if path.exists():
            try:
                _validated_rows(path, batch, config)
                continue
            except (ValueError, OSError, EOFError, KeyError) as error:
                print(f"Recomputing invalid checkpoint {path.name}: {_error_detail(error)}", file=sys.stderr, flush=True)
        todo.append(batch)
    return todo


def simulate(config, output, *, workers=1, max_batches=None):
    """Resume a simulation or start it, then consolidate complete batches."""
    output = Path(output)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    with (checkpoints / "simulation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A simulator is already writing to {output}") from error
        return _simulate(config, output, checkpoints, workers, max_batches)


def _simulate(config, output, checkpoints, workers, max_batches):
    _check_manifest(config, checkpoints)
    batches = planned_batches(config)
    missing = _checkpoint_progress(config, checkpoints, batches)
    todo = missing if max_batches is None else missing[:max_batches]
    previous = len(batches) - len(missing)
    print(f"Checkpoints complete {previous}/{len(batches)} · running {len(todo)} with {workers} worker(s)", flush=True)
    start = last_log = time.monotonic()

    def save(batch, rows, count):
        nonlocal last_log
        _write_rows(checkpoints / batch.filename, rows)
        now = time.monotonic()
        if count == 1 or count == len(todo) or now - last_log >= 15:
            elapsed = now - start
            print(f"Completed {previous + count}/{len(batches)} batches · {elapsed:.1f}s this invocation", flush=True)
            last_log = now

    if workers == 1:
        with threadpool_limits(limits=1):
            for count, batch in enumerate(todo, 1):
                save(batch, _worker(config, batch), count)
    elif todo:
        # Keep a bounded queue, and save as each worker finishes.
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            remaining = iter(todo)
            pending = {pool.submit(_worker, config, batch): batch for batch in islice(remaining, workers * 2)}
            count = 0
            while pending:
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    batch = pending.pop(future)
                    count += 1
                    save(batch, future.result(), count)
                    next_batch = next(remaining, None)
                    if next_batch is not None:
                        pending[pool.submit(_worker, config, next_batch)] = next_batch

    if len(todo) == len(missing):
        raw = output / RAW_NAME
        _write_rows(raw, (row for batch in batches for row in _validated_rows(checkpoints / batch.filename, batch, config)))
        print(f"Wrote {raw}", flush=True)
        return raw
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=MAIN_CONFIG)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-batches", type=int, help="Limit newly computed batches in this invocation")
    args = parser.parse_args()
    if args.workers < 1 or (args.max_batches is not None and args.max_batches < 0):
        parser.error("Workers must be positive and the batch limit must be nonnegative")
    simulate(load_config(args.config), args.output, workers=args.workers, max_batches=args.max_batches)


if __name__ == "__main__":
    main()
