"""Replay neural fits on the frozen original paired experiment."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, replace
import fcntl
import hashlib
from itertools import groupby, islice
import json
from pathlib import Path
import platform
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .design import MAIN_CONFIG, STREAMS, Scenario, derive_seeds, generate_data, generate_sample, load_config
from .functions import FUNCTIONS
from .neural_budget_model import fit_budget_neural
from .simulate import RAW_NAME, _error_detail, _init_worker, _write_rows, planned_batches, read_rows, region_masks
from .types import Fit, METHODS, NEURAL_METHODS

STUDY = Path("followup/neural-budget")
OUTPUT = STUDY / "results"
BASELINE = Path("results") / RAW_NAME
BASELINE_HASH = "9fbdd4ae0bec7f32244db565b560101c5439f628d6a23882df348ec0f316d0d0"
DIAGNOSTICS = ("wide_short", "narrow_long")
EXPANDED_METHODS = (*NEURAL_METHODS, *DIAGNOSTICS)
DIAGNOSTIC_NAME = "diagnostic_losses.csv.gz"
PILOT_FUNCTIONS = ("linear", "blocks", "cusp_sharp", "weierstrass_050", "three_regime")
REPLAY_SEED = 20261209


def _sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def study_config(pilot=False):
    config = load_config(MAIN_CONFIG)
    if pilot:
        return replace(config, functions=PILOT_FUNCTIONS, repetitions=2, batch_size=1)
    return config


def _fit_neural(x, y, seed, methods=EXPANDED_METHODS):
    try:
        return fit_budget_neural(x, y, neural_seed=seed, method_names=methods)
    except (ValueError, ArithmeticError, RuntimeError) as error:
        return {method: Fit(None, status="fit_error", detail=_error_detail(error)) for method in methods}


def regenerate_budget_fit(function, n, sigma, repetition, method, *, config, seeds):
    """Refit one displayed expanded procedure using the original training data."""
    scenario = Scenario(function, int(n), float(sigma))
    expected = derive_seeds(config, scenario, int(repetition))
    actual = expected if seeds is None else {name: int(seeds[name]) for name in STREAMS}
    if actual != expected:
        raise ValueError("Saved seeds do not match the selected repetition")
    x, y = generate_sample(config.design, scenario.function, scenario.n, scenario.sigma, actual["train"])
    with threadpool_limits(limits=1):
        return _fit_neural(x, y, actual["neural"], (method,))[method]


def budget_repetition(config, scenario, repetition):
    seeds = derive_seeds(config, scenario, repetition)
    (train_x, train_y), (test_x, test_y) = generate_data(config, scenario, seeds)
    fits = _fit_neural(train_x, train_y, seeds["neural"])
    regions = region_masks(scenario.function, test_x)
    identity = {
        "function": scenario.function, "family": FUNCTIONS[scenario.function].family, "n": scenario.n,
        "sigma": scenario.sigma, "repetition": repetition, **{f"{key}_seed": value for key, value in seeds.items()},
    }
    rows = []
    for method in EXPANDED_METHODS:
        fit = fits[method]
        status, detail = fit.status, fit.detail
        test_mse, regional = None, {}
        if status == "ok":
            try:
                predictions = np.asarray(fit.predict(test_x), dtype=np.float64)
                if predictions.shape != test_y.shape or not np.isfinite(predictions).all():
                    raise ValueError("Wrong prediction shape or nonfinite predictions")
                with np.errstate(over="raise", invalid="raise"):
                    squared = np.square(test_y - predictions)
                    test_mse = float(squared.mean())
                    regional = {name: float(squared[mask].mean()) if mask.any() else None for name, mask in regions.items()}
                if not np.isfinite(test_mse):
                    raise ValueError("Nonfinite test MSE")
            except (ValueError, ArithmeticError, RuntimeError) as error:
                status, detail = "predict_error", _error_detail(error)
                test_mse, regional = None, {}
        rows.append({
            **identity, "method": method, "test_mse": test_mse, "status": status, "detail": detail,
            "tuning": json.dumps(fit.tuning, sort_keys=True, separators=(",", ":"), allow_nan=False),
            "region_mse": json.dumps(regional, sort_keys=True, separators=(",", ":"), allow_nan=False),
        })
    return rows


def _key(row):
    return Scenario(row["function"], int(row["n"]), float(row["sigma"])), int(row["repetition"])


def _repetition_keys(config):
    return [(scenario, repetition) for scenario in config.scenarios for repetition in range(config.repetitions)]


def _groups(path, config):
    scenarios = set(config.scenarios)
    selected = ((key, list(rows)) for key, rows in groupby(read_rows(path), _key)
                if key[0] in scenarios and key[1] < config.repetitions)
    for expected, (key, rows) in zip(_repetition_keys(config), selected, strict=True):
        if key != expected:
            raise ValueError(f"Unexpected repetition in {path}: {key}")
        yield key, rows


def _validate_group(config, key, rows, expected_methods):
    if tuple(row["method"] for row in rows) != expected_methods:
        raise ValueError(f"Missing, duplicate or unordered methods for {key}")
    scenario, repetition = key
    seeds = derive_seeds(config, scenario, repetition)
    if any(_key(row) != key or row["family"] != FUNCTIONS[scenario.function].family
           or any(int(row[f"{name}_seed"]) != seeds[name] for name in STREAMS) for row in rows):
        raise ValueError(f"Mismatched scenario or seed in {key}")


def _checkpoint_rows(config, batch, path):
    rows = list(read_rows(path))
    if len(rows) != (batch.stop - batch.start) * len(EXPANDED_METHODS):
        raise ValueError(f"Unexpected row count in {path}")
    for repetition, group in zip(range(batch.start, batch.stop), groupby(rows, _key), strict=True):
        key, group_rows = group
        expected = (batch.scenario, repetition)
        if key != expected:
            raise ValueError(f"Unexpected repetition in {path}")
        _validate_group(config, key, list(group_rows), EXPANDED_METHODS)
    return rows


def _compute_batch(config, batch):
    return [row for repetition in range(batch.start, batch.stop)
            for row in budget_repetition(config, batch.scenario, repetition)]


def _manifest(config, checkpoint, baseline):
    original_hash = _sha256(baseline)
    if original_hash != BASELINE_HASH:
        raise ValueError("Original losses do not match the frozen publication SHA-256")
    sources = ("neural_budget_model.py", "neural_budget_run.py", "neural.py", "design.py", "functions.py", "simulate.py", "types.py")
    manifest = {
        "design": asdict(config),
        "original_raw_sha256": original_hash,
        "sources_sha256": {name: _sha256(Path(__file__).with_name(name)) for name in sources},
        "neural": {"widths": [24, 128], "epochs": [160, 1600], "expanded_patience": 160},
    }
    path = checkpoint / "manifest.json"
    expected = json.loads(json.dumps(manifest))
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"Configuration, original results, or model source changed for {checkpoint}")
    else:
        _json(path, manifest)
    return manifest


def _replay_groups(config, batches, checkpoint):
    for batch in batches:
        rows = _checkpoint_rows(config, batch, checkpoint / batch.filename)
        for key, group in groupby(rows, _key):
            yield key, list(group)


def _consolidate(config, batches, checkpoint, baseline, output):
    def merged():
        for (key, historical), (new_key, expanded) in zip(
            _groups(baseline, config), _replay_groups(config, batches, checkpoint), strict=True
        ):
            if key != new_key:
                raise ValueError("Expanded and original groups refer to different datasets")
            _validate_group(config, key, historical, METHODS)
            replacements = {row["method"]: row for row in expanded if row["method"] in NEURAL_METHODS}
            yield from (replacements.get(row["method"], row) for row in historical)

    _write_rows(output / RAW_NAME, merged())
    _write_rows(output / DIAGNOSTIC_NAME, (
        row for _, group in _replay_groups(config, batches, checkpoint)
        for row in group if row["method"] in DIAGNOSTICS
    ))


def _simulate(config, output, checkpoint, baseline, workers, max_batches):
    manifest = _manifest(config, checkpoint, baseline)
    batches = planned_batches(config)
    missing = []
    for batch in batches:
        path = checkpoint / batch.filename
        if path.exists():
            try:
                _checkpoint_rows(config, batch, path)
                continue
            except (EOFError, KeyError, ValueError, OSError) as error:
                print(f"Regenerating corrupt checkpoint {path.name}: {error}", flush=True)
        missing.append(batch)
    todo = missing if max_batches is None else missing[:max_batches]
    already = len(batches) - len(missing)
    print(f"Checkpoints {already}/{len(batches)} · running {len(todo)} on {workers} worker(s)", flush=True)
    start = last_log = time.monotonic()

    def save(batch, rows, count):
        nonlocal last_log
        _write_rows(checkpoint / batch.filename, rows)
        now = time.monotonic()
        if count in (1, len(todo)) or now - last_log >= 15:
            print(f"Completed {already + count}/{len(batches)} batches · {now - start:.1f}s", flush=True)
            last_log = now

    if workers == 1:
        with threadpool_limits(limits=1):
            for count, batch in enumerate(todo, 1):
                save(batch, _compute_batch(config, batch), count)
    elif todo:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            remaining = iter(todo)
            pending = {pool.submit(_compute_batch, config, batch): batch for batch in islice(remaining, workers * 2)}
            count = 0
            while pending:
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    batch = pending.pop(future)
                    count += 1
                    save(batch, future.result(), count)
                    if (next_batch := next(remaining, None)) is not None:
                        pending[pool.submit(_compute_batch, config, next_batch)] = next_batch

    elapsed = round(time.monotonic() - start, 3)
    if len(todo) != len(missing):
        return False
    _consolidate(config, batches, checkpoint, baseline, output)
    if todo or not (output / "run_manifest.json").exists():
        _json(output / "run_manifest.json", {
            **manifest, "workers": workers, "elapsed_seconds": elapsed,
            "batches_replayed_in_final_invocation": len(todo), "batches_total": len(batches),
            "scenarios": len(config.scenarios), "repetitions_per_scenario": config.repetitions,
            "python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}",
        })
    print(f"Wrote {output / RAW_NAME} and {output / DIAGNOSTIC_NAME}", flush=True)
    return True


def simulate(config, output, baseline, *, workers=1, max_batches=None):
    checkpoint = output / "checkpoints"
    checkpoint.mkdir(parents=True, exist_ok=True)
    with (checkpoint / "simulation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is writing to {output}") from error
        return _simulate(config, output, checkpoint, baseline, workers, max_batches)


def _validate_loss(row, function):
    if row["status"] != "ok":
        if row["status"] not in ("fit_error", "predict_error") or row["test_mse"] or not row["detail"]:
            raise ValueError(f"Malformed failure in {row}")
        return
    mse = float(row["test_mse"])
    region_losses = json.loads(row["region_mse"])
    expected_regions = {region[0] for region in FUNCTIONS[function].regions}
    if (not np.isfinite(mse) or mse < 0 or set(region_losses) != expected_regions
            or any(value is None or not np.isfinite(value) or value < 0 for value in region_losses.values())):
        raise ValueError(f"Invalid losses in {row}")


def audit(config, output, baseline, *, replays=8):
    if _sha256(baseline) != BASELINE_HASH:
        raise ValueError("Original losses do not match the frozen publication SHA-256")
    keys = _repetition_keys(config)
    rng = np.random.default_rng(REPLAY_SEED)
    replay_keys = {keys[index] for index in rng.choice(len(keys), size=min(replays, len(keys)), replace=False)}
    checked = []
    failures = Counter()
    prefix_error = 0.0
    historical = _groups(baseline, config)
    expanded = _groups(output / RAW_NAME, config)
    diagnostic = _groups(output / DIAGNOSTIC_NAME, config)
    with threadpool_limits(limits=1):
        for (key, base), (new_key, main), (diagnostic_key, extra) in zip(
            historical, expanded, diagnostic, strict=True
        ):
            if new_key != key or diagnostic_key != key:
                raise ValueError("Datasets differ between files")
            _validate_group(config, key, base, METHODS)
            _validate_group(config, key, main, METHODS)
            _validate_group(config, key, extra, DIAGNOSTICS)
            scenario, repetition = key
            for old, new in zip(base, main, strict=True):
                if old["method"] not in NEURAL_METHODS and old != new:
                    raise ValueError(f"Original classical result changed in {key}")
            neural_rows = [row for row in main if row["method"] in NEURAL_METHODS] + extra
            for row in (*main, *extra):
                _validate_loss(row, scenario.function)
                if row["status"] != "ok":
                    failures[row["method"]] += 1
            old_fixed = next(row for row in base if row["method"] == "neural_fixed")
            new_long = next(row for row in extra if row["method"] == "narrow_long")
            if old_fixed["status"] == new_long["status"] == "ok":
                old, new = json.loads(old_fixed["tuning"]), json.loads(new_long["tuning"])
                for split in ("training", "validation"):
                    original = old[f"fixed_{split}_mse"]
                    reproduced = new[f"checkpoint_{split}_mse"]["160"]
                    prefix_error = max(prefix_error, abs(original - reproduced))
                    if not np.isclose(original, reproduced, rtol=1e-8, atol=1e-10):
                        raise ValueError(f"Original epoch-160 narrow loss changed in {key}")
            if key in replay_keys:
                fresh = budget_repetition(config, scenario, repetition)
                for recorded, regenerated in zip(neural_rows, fresh, strict=True):
                    canonical = {name: "" if value is None else str(value) for name, value in regenerated.items()}
                    if recorded != canonical:
                        raise ValueError(f"Exact replay failed in {key} for {recorded['method']}")
                checked.append({**asdict(scenario), "repetition": repetition})
    payload = {
        "scenarios": len(config.scenarios), "paired_repetitions": len(keys),
        "primary_and_baseline_rows": len(keys) * len(METHODS),
        "diagnostic_rows": len(keys) * len(DIAGNOSTICS),
        "original_classical_and_mean_rows_preserved": len(keys) * (len(METHODS) - len(NEURAL_METHODS)),
        "recorded_failures": dict(failures), "maximum_original_narrow_prefix_mse_error": prefix_error,
        "exact_replays": checked, "original_raw_sha256": BASELINE_HASH,
        "raw_sha256": _sha256(output / RAW_NAME),
        "diagnostic_sha256": _sha256(output / DIAGNOSTIC_NAME),
    }
    _json(output / "audit.json", payload)
    print(json.dumps(payload, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--audit", action="store_true", help="Validate the stored results and replay eight repetitions")
    args = parser.parse_args()
    if args.workers < 1 or (args.max_batches is not None and args.max_batches < 0):
        parser.error("Workers must be positive and the batch limit must be nonnegative")
    config = study_config(args.pilot)
    output = args.output or (STUDY / "pilot" if args.pilot else OUTPUT)
    if args.audit:
        audit(config, output, args.baseline)
    else:
        simulate(config, output, args.baseline, workers=args.workers, max_batches=args.max_batches)


if __name__ == "__main__":
    main()
