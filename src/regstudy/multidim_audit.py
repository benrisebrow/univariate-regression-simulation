"""Audit the full multidimensional result file, shared draws, and exact replays."""

import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .multidim_run import (
    MAIN_CONFIG, METHODS, PILOT_CONFIG, RAW_NAME, REGIONS, REGION_KEYS, STUDY, Job,
    _sample, _sha256, _validate_unit, _work, _write_json, jobs_for, read_config, read_rows, seeds_for,
)
from .multidim_signals import region_masks


def _job(row):
    return Job(int(row["d"]), int(row["n"]), float(row["sigma"]), int(row["repetition"]))


def _case(row):
    return row["shape"], row["layout"]


def _validate_loss(row, counts):
    if not isinstance(json.loads(row["tuning"]), dict):
        raise ValueError(f"Invalid tuning metadata at {_job(row)}")
    fixed = row["layout"] == "fixed"
    for region, count in zip(REGIONS, counts, strict=True):
        expected = "" if fixed else str(count)
        if row[f"{region}_n"] != expected:
            raise ValueError(f"Wrong region count at {_job(row)}")
    if row["status"] != "ok":
        if (row["status"] not in ("fit_error", "predict_error") or row["test_mse"] or not row["detail"]
                or any(row[f"{name}_mse"] for name in REGIONS)):
            raise ValueError(f"Malformed failure at {_job(row)}")
        return False
    mse = float(row["test_mse"])
    if not np.isfinite(mse) or mse < 0:
        raise ValueError(f"Invalid successful MSE at {_job(row)}")
    if fixed:
        if any(row[f"{name}_mse"] for name in REGIONS):
            raise ValueError(f"Fixed layout has region losses at {_job(row)}")
    else:
        losses = [float(row[f"{name}_mse"]) if count else 0.0 for name, count in zip(REGIONS, counts, strict=True)]
        if (not np.all(np.isfinite(losses)) or min(losses) < 0
                or not np.isclose(np.dot(losses, counts) / sum(counts), mse, rtol=1e-13, atol=1e-14)):
            raise ValueError(f"Regional errors disagree with total at {_job(row)}")
    return True


def audit(config, raw, *, replays=8):
    jobs = jobs_for(config)
    all_cases = [(job, case) for job in jobs for case in config.cases(job.d)]
    selected = np.random.default_rng(20261211).choice(len(all_cases), size=min(replays, len(all_cases)), replace=False)
    replay_keys = {all_cases[index] for index in selected}
    expected_rows = sum(len(tuple(config.cases(job.d))) for job in jobs) * len(METHODS)
    recorded_replays = {}
    seed_counts = {}
    failures = Counter()
    model_counts = Counter()
    for expected, (observed, records) in zip(jobs, groupby(read_rows(raw), _job), strict=True):
        if expected != observed:
            raise ValueError(f"Unexpected work unit {observed}, expected {expected}")
        rows = list(records)
        _validate_unit(config, expected, rows)
        seeds = seeds_for(config, expected)
        key = (seeds["train"], seeds["test"])
        if key not in seed_counts:
            test, _ = _sample(config.test_size, seeds["test"], expected.sigma)
            masks = region_masks(test)
            seed_counts[key] = tuple(int(masks[name].sum()) for name in REGION_KEYS)
        counts = seed_counts[key]
        for row in rows:
            ok = _validate_loss(row, counts)
            model_counts[row["method"]] += 1
            if not ok:
                failures[row["method"]] += 1
            case_key = expected, _case(row)
            if case_key in replay_keys:
                recorded_replays.setdefault(case_key, []).append(row)
    if sum(model_counts.values()) != expected_rows or len(seed_counts) != len(jobs) // len(config.dimensions):
        raise ValueError("Unexpected row count or missing or repeated independent data block")
    replayed = []
    with threadpool_limits(limits=1):
        for (job, case), recorded in recorded_replays.items():
            recomputed, _ = _work(config, job, cases=(case,))
            canonical = [{key: "" if value is None else str(value) for key, value in row.items()} for row in recomputed]
            if canonical != recorded:
                variable = [key for a, b in zip(canonical, recorded, strict=True) for key in a if a[key] != b[key]]
                raise ValueError(f"Exact replay differed at {job} {case}: {variable}")
            replayed.append({"shape": case[0], "layout": case[1], "d": job.d,
                             "n": job.n, "sigma": job.sigma, "repetition": job.repetition})
    return {
        "settings": sum(len(tuple(config.cases(d))) for d in config.dimensions)
                    * len(config.sample_sizes) * len(config.noise_levels),
        "repetitions_per_setting": config.repetitions,
        "test_size": config.test_size,
        "independent_data_blocks": len(seed_counts),
        "method_rows": dict(model_counts),
        "total_rows": expected_rows,
        "recorded_failures": dict(failures),
        "raw_sha256": _sha256(raw),
        "exact_replays": replayed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--replays", type=int, default=8)
    args = parser.parse_args()
    if args.replays < 0:
        parser.error("replays must be nonnegative")
    source = args.config or (PILOT_CONFIG if args.pilot else MAIN_CONFIG)
    results = args.results or STUDY / ("pilot" if args.pilot else "results")
    outcome = audit(read_config(source), results / RAW_NAME, replays=args.replays)
    _write_json(results / "audit.json", outcome)
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
