"""Summarise repetition-level prediction losses with paired inference."""

from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .spline import SPLINE_LAMBDAS
from .types import METHODS, NEURAL_METHODS, PRIMARY_METHODS

SCENARIO = ["function", "family", "n", "sigma"]
IDENTITY = [*SCENARIO, "repetition", "method"]
SEED_DTYPES = {
    "train_seed": "uint64", "test_seed": "uint64", "cv_seed": "uint32",
    "forest_seed": "uint32", "neural_seed": "uint64",
}
INPUT_COLUMNS = [*IDENTITY, "test_mse", "status", "detail", "region_mse", "tuning", *SEED_DTYPES]
PAIRS = tuple(combinations(PRIMARY_METHODS, 2))
PAIR_ALPHA = 0.05 / len(PAIRS)
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh",
            "eighth", "ninth", "tenth")


@lru_cache
def _critical_value(repetitions: int, alpha: float) -> float:
    return float(t.isf(alpha / 2, repetitions - 1))


def _moments(values: np.ndarray, alpha: float = 0.05) -> tuple:
    count = len(values)
    if count == 0:
        return np.nan, np.nan, np.nan, np.nan
    mean = float(values.mean())
    if count == 1:
        return mean, np.nan, np.nan, np.nan
    mcse = float(values.std(ddof=1) / np.sqrt(count))
    margin = _critical_value(count, alpha) * mcse
    return mean, mcse, mean - margin, mean + margin


def _performance_rows(scenario: dict, losses: pd.DataFrame, paired: pd.DataFrame):
    for method in METHODS:
        rows = losses.loc[losses.method == method]
        values = rows.usable_mse.dropna().to_numpy()
        mean, mcse, lower, upper = _moments(values)
        quantiles = np.quantile(values, [0.025, 0.5, 0.975]) if len(values) else [np.nan] * 3
        yield {
            **scenario, "method": method, "repetitions": len(rows),
            "successful": len(values), "failed": len(rows) - len(values),
            "mean_mse": mean, "mcse": mcse, "median_mse": quantiles[1],
            "q025_mse": quantiles[0], "q975_mse": quantiles[2],
            "ci_low": lower, "ci_high": upper,
            "paired_repetitions": len(paired) if method in PRIMARY_METHODS else np.nan,
            "paired_mean_mse": paired[method].mean() if method in PRIMARY_METHODS else np.nan,
        }


def _primary_comparisons(scenario: dict, paired: pd.DataFrame):
    better_than = {method: 0 for method in PRIMARY_METHODS}
    worse_than = {method: 0 for method in PRIMARY_METHODS}
    preference = "unresolved"
    comparisons = []
    for method_a, method_b in PAIRS:
        differences = (paired[method_a] - paired[method_b]).to_numpy()
        mean, mcse, lower, upper = _moments(differences, PAIR_ALPHA)
        comparisons.append({
            **scenario, "method_a": method_a, "method_b": method_b, "paired": len(paired),
            "mean_difference": mean, "mcse": mcse, "ci_low": lower, "ci_high": upper,
        })
        if upper < 0:
            better_than[method_a] += 1
            worse_than[method_b] += 1
            if (method_a, method_b) == NEURAL_METHODS:
                preference = method_a
        elif lower > 0:
            better_than[method_b] += 1
            worse_than[method_a] += 1
            if (method_a, method_b) == NEURAL_METHODS:
                preference = method_b

    means = paired.mean().sort_values(kind="stable")
    best_mean = means.iloc[0]
    rankings = []
    for position, (method, mean) in enumerate(means.items(), start=1):
        best_rank = worse_than[method] + 1
        worst_rank = len(PRIMARY_METHODS) - better_than[method]
        clear_rank = best_rank if best_rank == worst_rank else np.nan
        # A clear first place must also have the lowest numerical mean.
        clear_winner = clear_rank == 1 and position == 1
        if best_mean > 0:
            ratio_to_best = mean / best_mean
        else:
            ratio_to_best = 1.0 if best_mean == mean == 0.0 else np.nan
        rankings.append({
            **scenario, "method": method, "paired": len(paired), "mean_mse": mean,
            "numerical_rank": position if len(paired) else np.nan,
            "rank_low": best_rank, "rank_high": worst_rank, "clear_rank": clear_rank,
            "clear_winner": clear_winner, "excess_mse": mean - best_mean,
            "ratio_to_best": ratio_to_best,
        })
    return comparisons, rankings, preference


def _representative_row(scenario: dict, ranking: dict, paired: pd.DataFrame) -> dict | None:
    if not np.isfinite(ranking["numerical_rank"]):
        return None
    method = ranking["method"]
    successful = paired[method]
    ordered_losses = successful.sort_values().to_numpy()
    # The two central losses for an even sample are equally close to the exact median.
    central = ordered_losses[[(len(ordered_losses) - 1) // 2, len(ordered_losses) // 2]]
    repetition = successful.index[successful.isin(central)].min()
    return {
        **scenario, "method": method, "repetition": int(repetition),
        "test_mse": successful.loc[repetition], "clear_winner": ranking["clear_winner"],
    }


def _neural_scenario(scenario: dict, wide: pd.DataFrame, preference: str, comparison: dict) -> dict:
    matched = wide.loc[:, list(NEURAL_METHODS)].dropna()
    difference = (matched.neural_early - matched.neural_fixed).to_numpy()
    mean, mcse, lower, upper = _moments(difference)
    return {
        **scenario, "paired": len(matched), "primary_paired": comparison["paired"],
        "mean_difference": mean, "mcse": mcse, "ci_low": lower, "ci_high": upper,
        "simultaneous_ci_low": comparison["ci_low"], "simultaneous_ci_high": comparison["ci_high"],
        "clear_preference": preference,
    }


def _strata(table: pd.DataFrame):
    yield "overall", "All", table
    for stratum in ("n", "sigma", "family"):
        for level, rows in table.groupby(stratum, sort=True):
            yield stratum, level, rows


def _rank_summary(rankings: pd.DataFrame) -> pd.DataFrame:
    summary = []
    for stratum, level, rows in _strata(rankings):
        for method in PRIMARY_METHODS:
            method_rows = rows.loc[rows.method == method]
            placements = {
                f"clear_{ordinal}": int((method_rows.clear_rank == rank).sum())
                for rank, ordinal in enumerate(ORDINALS, start=1)
            }
            summary.append({
                "stratum": stratum, "level": level, "method": method,
                "scenarios": len(method_rows), **placements,
                "unresolved": int(method_rows.clear_rank.isna().sum()),
                "mean_excess_mse": method_rows.excess_mse.mean(),
                "mean_ratio_to_best": method_rows.ratio_to_best.mean(),
            })
    return pd.DataFrame(summary)


def _family_balance(summary: pd.DataFrame) -> pd.DataFrame:
    by_family = summary.loc[summary.stratum == "family"].copy()
    counts = [*(f"clear_{ordinal}" for ordinal in ORDINALS), "unresolved"]
    rate_columns = [f"{count}_rate" for count in counts]
    by_family[rate_columns] = by_family[counts].div(by_family.scenarios, axis=0)
    mean_columns = ["mean_excess_mse", "mean_ratio_to_best", *rate_columns]
    grouped = by_family.groupby("method", sort=False)
    balanced = grouped[mean_columns].mean()
    balanced.insert(0, "families", grouped.size())
    return balanced.reset_index()


def _neural_summary(neural: pd.DataFrame) -> pd.DataFrame:
    summary = []
    for stratum, level, rows in _strata(neural):
        estimable = rows.loc[rows.mcse.notna()]
        count = len(estimable)
        mean = mcse = lower = upper = degrees = np.nan
        if count:
            mean = estimable.mean_difference.mean()
            variance_terms = estimable.mcse**2 / count**2
            mcse = np.sqrt(variance_terms.sum())
            denominator = (variance_terms**2 / (estimable.paired - 1)).sum()
            margin = 0.0
            if denominator > 0:
                degrees = variance_terms.sum()**2 / denominator
                margin = t.isf(0.025, degrees) * mcse
            lower, upper = mean - margin, mean + margin
        summary.append({
            "stratum": stratum, "level": level, "scenarios": len(rows),
            "estimable_scenarios": count, "mean_difference": mean,
            "mcse": mcse, "ci_low": lower, "ci_high": upper,
            "degrees_of_freedom": degrees,
            "early_clear": int((rows.clear_preference == "neural_early").sum()),
            "fixed_clear": int((rows.clear_preference == "neural_fixed").sum()),
            "unresolved": int((rows.clear_preference == "unresolved").sum()),
        })
    return pd.DataFrame(summary)


def _regional_performance(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    relevant = raw.loc[raw.usable_mse.notna() & raw.region_mse.notna() & (raw.region_mse != "{}")]
    for row in relevant[[*SCENARIO, "method", "region_mse"]].itertuples(index=False, name=None):
        *keys, encoded = row
        for region, loss in json.loads(encoded).items():
            if loss is not None and np.isfinite(loss) and loss >= 0:
                rows.append((*keys, region, loss))
    group_keys = [*SCENARIO, "method", "region"]
    columns = [*group_keys, "repetitions", "mean_mse", "mcse", "median_mse", "ci_low", "ci_high"]
    summary = []
    regional = pd.DataFrame(rows, columns=[*group_keys, "loss"])
    for keys, values in regional.groupby(group_keys, sort=True).loss:
        mean, mcse, lower, upper = _moments(values.to_numpy())
        summary.append((*keys, len(values), mean, mcse, values.median(), lower, upper))
    return pd.DataFrame(summary, columns=columns)


def _neural_checkpoints(raw: pd.DataFrame) -> pd.DataFrame:
    epoch_columns = ["early_epoch", "fixed_epoch", "patience_trigger_epoch"]
    loss_columns = ["early_training_mse", "fixed_training_mse", "early_validation_mse", "fixed_validation_mse"]
    fields = [*epoch_columns, *loss_columns]
    trajectories = []
    early = raw.loc[raw.method.eq("neural_early") & raw.tuning.notna(), [*SCENARIO, "tuning"]]
    for row in early.itertuples(index=False, name=None):
        *keys, encoded = row
        metadata = json.loads(encoded)
        if all(field in metadata for field in fields):
            trajectories.append((*keys, *(metadata[field] for field in fields)))
    trajectory_table = pd.DataFrame(trajectories, columns=[*SCENARIO, *fields])
    summary = []
    for stratum, level, rows in _strata(trajectory_table):
        epochs = rows.early_epoch
        summary.append({
            "stratum": stratum, "level": level, "trajectories": len(rows),
            "mean_early_epoch": epochs.mean(), "median_early_epoch": epochs.median(),
            "q25_early_epoch": epochs.quantile(0.25), "q75_early_epoch": epochs.quantile(0.75),
            "patience_triggers": int(rows.patience_trigger_epoch.notna().sum()),
            "same_checkpoint": int(rows.early_epoch.eq(rows.fixed_epoch).sum()),
            "mean_training_difference": (rows.early_training_mse - rows.fixed_training_mse).mean(),
            "mean_validation_difference": (rows.early_validation_mse - rows.fixed_validation_mse).mean(),
        })
    return pd.DataFrame(summary)


def _tuning_boundaries(raw: pd.DataFrame) -> pd.DataFrame:
    methods = ("knn", "local_linear", "smoothing_spline")
    tuned = raw.loc[raw.method.isin(methods) & raw.usable_mse.notna() & raw.tuning.notna()]
    keys = [*SCENARIO, "method"]
    endpoints = ["lower", "upper", "linear_limit"]
    choices = []
    for row in tuned[[*keys, "tuning"]].itertuples(index=False, name=None):
        *scenario_method, encoded = row
        tuning = json.loads(encoded)
        if scenario_method[-1] == "smoothing_spline" and "lambda" in tuning:
            value = tuning["lambda"]
            flags = (value == SPLINE_LAMBDAS[0], value == SPLINE_LAMBDAS[-1], value == "linear_limit")
        elif "grid_index" in tuning and "grid_size" in tuning:
            flags = (tuning["grid_index"] == 0, tuning["grid_index"] == tuning["grid_size"] - 1, False)
        else:
            continue
        choices.append((*scenario_method, *(int(flag) for flag in flags)))
    selected = pd.DataFrame(choices, columns=[*keys, *endpoints])
    summaries = []
    for level, group_keys in [("overall", ["method"]), ("scenario", keys)]:
        grouped = selected.groupby(group_keys, sort=True)
        counts = grouped[endpoints].sum().reset_index(names=group_keys)
        counts.insert(0, "stratum", level)
        counts["selections"] = grouped.size().to_numpy()
        for endpoint in endpoints:
            counts[f"{endpoint}_fraction"] = counts[endpoint] / counts.selections
        summaries.append(counts.rename(columns={endpoint: f"{endpoint}_count" for endpoint in endpoints}))
    return pd.concat(summaries, ignore_index=True)[[
        "stratum", *keys, "selections",
        *(f"{endpoint}_{suffix}" for endpoint in endpoints for suffix in ("count", "fraction")),
    ]]


def analyse(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build all report tables from one tidy repetition-level loss table."""
    missing = set(INPUT_COLUMNS) - set(raw)
    if missing:
        raise ValueError(f"Raw losses are missing columns {sorted(missing)}")
    if raw.empty or raw[IDENTITY].isna().any().any():
        raise ValueError("Raw losses must contain observations with complete repetition keys")
    if raw.duplicated(IDENTITY).any():
        raise ValueError("Raw losses contain duplicate scenario, repetition and method keys")
    unexpected_methods = set(raw.method) - set(METHODS)
    if unexpected_methods:
        raise ValueError(f"Raw losses contain unknown methods {sorted(unexpected_methods)}")
    valid = raw.status.eq("ok") & np.isfinite(raw.test_mse) & raw.test_mse.ge(0)
    raw = raw.assign(usable_mse=raw.test_mse.where(valid))

    performance, pairwise, rankings, representatives, neural, outcomes = [], [], [], [], [], []
    for keys, losses in raw.groupby(SCENARIO, sort=True):
        scenario = dict(zip(SCENARIO, keys, strict=True))
        wide = losses.pivot(index="repetition", columns="method", values="usable_mse").reindex(columns=METHODS)
        paired = wide.dropna(subset=list(PRIMARY_METHODS))
        performance.extend(_performance_rows(scenario, losses, paired))
        comparisons, scenario_rankings, preference = _primary_comparisons(
            scenario, paired.loc[:, list(PRIMARY_METHODS)],
        )
        pairwise.extend(comparisons)
        rankings.extend(scenario_rankings)
        best = scenario_rankings[0]
        outcomes.append({
            **scenario, "paired": len(paired),
            "lowest_mean_method": best["method"] if len(paired) else "",
            "winner": best["method"] if best["clear_winner"] else "NO CLEAR WINNER",
        })
        selected = _representative_row(scenario, best, paired)
        if selected is not None:
            representatives.append(selected)
        stopping_comparison = next(
            row for row in comparisons if (row["method_a"], row["method_b"]) == NEURAL_METHODS
        )
        neural.append(_neural_scenario(scenario, wide, preference, stopping_comparison))

    ranking_table = pd.DataFrame(rankings)
    neural_table = pd.DataFrame(neural)
    rank_summary = _rank_summary(ranking_table)
    failures = raw.loc[~valid, [*IDENTITY, "status", "detail", "test_mse"]]
    representative_columns = [*IDENTITY, "test_mse", "clear_winner"]
    selected = pd.DataFrame(representatives, columns=representative_columns)
    selected = selected.merge(raw[[*IDENTITY, *SEED_DTYPES]], on=IDENTITY, validate="one_to_one")
    return {
        "performance": pd.DataFrame(performance),
        "pairwise": pd.DataFrame(pairwise),
        "rankings": ranking_table,
        "scenario_outcomes": pd.DataFrame(outcomes),
        "representative_fits": selected,
        "rank_summary": rank_summary,
        "family_balanced": _family_balance(rank_summary),
        "neural_scenarios": neural_table,
        "neural_stopping": _neural_summary(neural_table),
        "neural_checkpoints": _neural_checkpoints(raw),
        "regional_performance": _regional_performance(raw),
        "tuning_boundaries": _tuning_boundaries(raw),
        "failures": failures,
    }


def rebuild(raw_path: Path, output: Path) -> None:
    raw = pd.read_csv(raw_path, usecols=INPUT_COLUMNS, dtype=SEED_DTYPES, float_precision="round_trip")
    tables = analyse(raw)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("results/raw_losses.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    arguments = parser.parse_args()
    rebuild(arguments.raw, arguments.output)


if __name__ == "__main__":
    main()
