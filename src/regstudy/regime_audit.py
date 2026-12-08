"""Audit coverage, shared draws, test losses, and exact saved-seed replays."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .multidim_run import _sha256, _write_json
from .regime_run import (
    CASES, FULL_METHOD, MAIN_CONFIG, PILOT_CONFIG, RAW_NAME, SENSITIVITY_NAME, STUDY,
    _sample, _work, is_sentinel, jobs_for, read_config, read_rows, row_job, seeds_for, validate_unit,
)


def _groups(config, path, *, sensitivity):
    jobs = jobs_for(config)
    if sensitivity:
        jobs = tuple(job for job in jobs if any(is_sentinel(job, *case) for case in CASES))
    for expected, (observed, records) in zip(jobs, groupby(read_rows(path), row_job), strict=True):
        if observed != expected:
            raise ValueError(f"Wrong or repeated result block {observed} in {path}")
        rows = list(records)
        validate_unit(config, observed, rows, mode="sensitivity" if sensitivity else "primary")
        yield observed, rows


def _selection(config, replays):
    jobs = jobs_for(config)
    candidates = [(job, case) for job in jobs for case in CASES]
    sensitivity = [(job, case) for job, case in candidates if is_sentinel(job, *case)]
    rng = np.random.default_rng(20261213)
    primary_keys = {candidates[i] for i in rng.choice(len(candidates), min(len(candidates), replays), replace=False)}
    sensitivity_keys = {sensitivity[i] for i in rng.choice(len(sensitivity), min(len(sensitivity), 2, replays),
                                                         replace=False)}
    return primary_keys, sensitivity_keys


def _check_loss(row, noise_mse):
    if row["status"] == "ok":
        test = float(row["test_mse"])
        signal = float(row["signal_mse"])
        # The difference left after adding the two squared terms is a cross
        # product with realised test noise, bounded by Cauchy-Schwarz.
        if abs(test - signal - noise_mse) > 2*np.sqrt(signal*noise_mse) + 1e-12*max(1.0, test):
            raise ValueError(f"Test and signal MSE disagree with realised noise in {row}")


def audit(config, results, *, replays=8):
    raw, sensitivity = results / RAW_NAME, results / SENSITIVITY_NAME
    primary_keys, sensitivity_keys = _selection(config, replays)
    saved = {}
    counts, failures = Counter(), Counter()
    noise_power = {}
    shared_seeds = {}
    for is_full, path, keys in ((False, raw, primary_keys), (True, sensitivity, sensitivity_keys)):
        for job, rows in _groups(config, path, sensitivity=is_full):
            seeds = seeds_for(config, job)
            block = (job.d, job.repetition)
            pair = (seeds["train"], seeds["test"])
            if block not in shared_seeds:
                shared_seeds[block] = pair
                _, errors = _sample(config.test_size, job.d, seeds["test"])
                noise_power[block] = np.square(errors).mean()
            elif shared_seeds[block] != pair:
                raise ValueError(f"Changed data seeds inside {block}")
            realised_noise_mse = job.sigma**2 * noise_power[block]
            for row in rows:
                counts[row["method"]] += 1
                if row["status"] != "ok":
                    failures[row["method"]] += 1
                _check_loss(row, realised_noise_mse)
                case = (row["shape"], row["orientation"])
                if (job, case) in keys:
                    saved.setdefault((job, case, is_full), []).append(row)
    unique = {seed for pair in shared_seeds.values() for seed in pair}
    if len(unique) != 2*len(config.dimensions)*config.repetitions:
        raise ValueError("Independent blocks reuse data seeds or some blocks are missing")

    replayed = []
    with threadpool_limits(limits=1):
        for (job, case, sensitivity_only), observed in saved.items():
            recomputed, _ = _work(config, job, (case,))
            wanted = [row for row in recomputed if (row["method"] == FULL_METHOD) == sensitivity_only]
            exact = [{key: "" if value is None else str(value) for key, value in row.items()} for row in wanted]
            if observed != exact:
                raise ValueError(f"Replay changed at {job}, {case}, sensitivity={sensitivity_only}")
            replayed.append({**asdict(job), "shape": case[0], "orientation": case[1], "sensitivity": sensitivity_only})
    return {
        "settings": len(CASES)*len(config.dimensions)*len(config.sample_sizes)*len(config.noise_levels),
        "repetitions_per_setting": config.repetitions, "test_size": config.test_size,
        "independent_data_blocks": len(shared_seeds),
        "method_rows": dict(counts), "primary_rows": sum(value for name, value in counts.items() if name != FULL_METHOD),
        "sensitivity_rows": counts[FULL_METHOD], "recorded_failures": dict(failures),
        "raw_sha256": _sha256(raw), "sensitivity_sha256": _sha256(sensitivity), "exact_replays": replayed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--replays", type=int, default=8)
    args = parser.parse_args()
    if args.replays < 0:
        parser.error("Replay count must be nonnegative")
    config = read_config(args.config or (PILOT_CONFIG if args.pilot else MAIN_CONFIG))
    output = args.results or STUDY / ("pilot" if args.pilot else "results")
    outcome = audit(config, output, replays=args.replays)
    _write_json(output / "audit.json", outcome)
    print(json.dumps(outcome, indent=2), flush=True)


if __name__ == "__main__":
    main()
