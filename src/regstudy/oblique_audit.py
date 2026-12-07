"""Check complete oblique results and replay selected saved-seed rotation pairs."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .multidim_run import _sha256, _write_json
from .oblique_run import (
    MAIN_CONFIG, PILOT_CONFIG, RAW_NAME, STUDY, _work, cases_for, jobs_for, read_config, read_rows,
    row_job, seeds_for, validate_unit,
)


def audit(config, raw, replays=8):
    jobs = jobs_for(config)
    candidates = [(job, shape) for job in jobs for shape in config.shapes_for(job.n)]
    rng = np.random.default_rng(20261212)
    chosen = {candidates[index] for index in rng.choice(len(candidates), size=min(len(candidates), replays), replace=False)}
    recorded = {}
    failures = Counter()
    totals = Counter()
    data_seeds = set()
    for expected, (observed, records) in zip(jobs, groupby(read_rows(raw), row_job), strict=True):
        if observed != expected:
            raise ValueError(f"Wrong or repeated result block: {observed}")
        seeds = seeds_for(config, observed)
        if seeds["train"] in data_seeds or seeds["test"] in data_seeds or seeds["train"] == seeds["test"]:
            raise ValueError(f"Reused an independent data seed for {observed}")
        data_seeds.update((seeds["train"], seeds["test"]))
        rows = list(records)
        validate_unit(config, observed, rows)
        for row in rows:
            totals[row["method"]] += 1
            if row["status"] != "ok":
                failures[row["method"]] += 1
            key = observed, row["shape"]
            if key in chosen:
                recorded.setdefault(key, []).append(row)

    replayed = []
    with threadpool_limits(limits=1):
        for (job, shape), rows in recorded.items():
            cases = tuple(case for case in cases_for(config, job) if case[0] == shape)
            regenerated, _ = _work(config, job, cases)
            canonical = [{k: "" if v is None else str(v) for k, v in row.items()} for row in regenerated]
            if canonical != rows:
                raise ValueError(f"Exact replay changed at {job} {shape}")
            replayed.append({**asdict(job), "shape": shape, "presentations": [orientation for _, orientation in cases]})
    publications = {(job.d, job.n, job.sigma, *case) for job in jobs for case in cases_for(config, job)}
    return {
        "settings": len(publications), "repetitions_per_setting": config.repetitions, "test_size": config.test_size,
        "independent_data_blocks": len(data_seeds) // 2, "method_rows": dict(totals),
        "total_rows": sum(totals.values()), "recorded_failures": dict(failures),
        "raw_sha256": _sha256(raw), "exact_replays": replayed,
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
    results = args.results or STUDY / ("pilot" if args.pilot else "results")
    result = audit(config, results / RAW_NAME, replays=args.replays)
    _write_json(results / "audit.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
