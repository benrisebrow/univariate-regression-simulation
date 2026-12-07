"""Verify the complete raw experiment and replay randomly selected repetitions."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .design import MAIN_CONFIG, STREAMS, Scenario, derive_seeds, load_config
from .functions import FUNCTIONS
from .simulate import read_rows, run_repetition
from .types import METHODS


def audit(config, raw, replay_count=8):
    expected = [(scenario, repetition) for scenario in config.scenarios for repetition in range(config.repetitions)]
    rng = np.random.default_rng(20261208)
    indices = rng.choice(len(expected), size=min(replay_count, len(expected)), replace=False)
    replay_keys = {expected[index] for index in indices}
    replay_rows = {}
    training_seeds = set()
    test_seeds = set()
    counts = Counter()
    failures = Counter()
    rows = iter(read_rows(raw))
    for scenario, repetition in expected:
        seeds = derive_seeds(config, scenario, repetition)
        training_seeds.add(seeds["train"])
        test_seeds.add(seeds["test"])
        expected_regions = {region[0] for region in FUNCTIONS[scenario.function].regions}
        for method in METHODS:
            row = next(rows, None)
            if row is None:
                raise ValueError(f"Missing row for {scenario}, repetition {repetition}, {method}")
            actual = (Scenario(row["function"], int(row["n"]), float(row["sigma"])), int(row["repetition"]), row["method"])
            if actual != (scenario, repetition, method):
                raise ValueError(f"Unexpected row or duplicate at {actual}")
            if row["family"] != FUNCTIONS[scenario.function].family:
                raise ValueError(f"Wrong family for {scenario}")
            if any(int(row[f"{stream}_seed"]) != seeds[stream] for stream in STREAMS):
                raise ValueError(f"Seed mismatch at {actual}")
            if not isinstance(json.loads(row["tuning"]), dict):
                raise ValueError(f"Invalid tuning object at {actual}")
            region = json.loads(row["region_mse"])
            if row["status"] == "ok":
                if not row["test_mse"] or not math.isfinite(float(row["test_mse"])) or float(row["test_mse"]) < 0:
                    raise ValueError(f"Invalid recorded loss at {actual}")
                if set(region) != expected_regions:
                    raise ValueError(f"Missing or unexpected regions at {actual}")
                if any(value is None or not math.isfinite(value) or value < 0 for value in region.values()):
                    raise ValueError(f"Invalid regional loss at {actual}")
            elif row["status"] in {"fit_error", "predict_error"} and row["detail"] and not row["test_mse"] and not region:
                failures[f"{method}/{row['status']}"] += 1
            else:
                raise ValueError(f"Unrecorded or malformed failure at {actual}")
            if (scenario, repetition) in replay_keys:
                replay_rows.setdefault((scenario, repetition), []).append(row)
            counts[method] += 1
    if next(rows, None) is not None:
        raise ValueError("Additional or duplicated rows follow the configured design")
    if len(training_seeds) != len(expected) or len(test_seeds) != len(expected) or training_seeds & test_seeds:
        raise ValueError("Training and test seeds must be distinct throughout the study")
    with threadpool_limits(limits=1):
        for (scenario, repetition), saved in replay_rows.items():
            seeds = {stream: int(saved[0][f"{stream}_seed"]) for stream in STREAMS}
            repeated = run_repetition(config, scenario, repetition, seeds=seeds)
            for original, replay in zip(saved, repeated, strict=True):
                canonical = {key: str(value) if value is not None else "" for key, value in replay.items()}
                if original != canonical:
                    differing = [key for key in original if original[key] != canonical[key]]
                    raise ValueError(f"Replay changed {differing} at {scenario}, repetition {repetition}, {original['method']}")
    with Path(raw).open("rb") as source:
        raw_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    return {
        "scenarios": len(config.scenarios),
        "repetitions_per_scenario": config.repetitions,
        "paired_repetitions": len(expected),
        "test_observations_per_repetition": config.test_size,
        "method_rows": sum(counts.values()),
        "rows_per_method": dict(counts),
        "recorded_failures": dict(failures),
        "exact_replays": [dict(function=s.function, n=s.n, sigma=s.sigma, repetition=r) for s, r in replay_rows],
        "raw_sha256": raw_sha256,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=MAIN_CONFIG)
    parser.add_argument("--raw", type=Path, default=Path("results/raw_losses.csv.gz"))
    parser.add_argument("--replays", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.replays < 0:
        parser.error("The replay count must be nonnegative")
    report = audit(load_config(args.config), args.raw, args.replays)
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
