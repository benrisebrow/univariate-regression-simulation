"""Paired inference for the shared-draw multidimensional regression study."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .analysis import _moments


METHODS = ("smoothing_spline", "random_forest", "neural_fixed")
METHOD_PAIRS = tuple(combinations(METHODS, 2))
PAIR_ALPHA = 0.05 / len(METHOD_PAIRS)
SETTINGS = ["shape", "layout", "d", "n", "sigma"]
LEVELS = ["shape", "n", "sigma"]
BLOCK = ["n", "sigma", "repetition"]
IDENTITY = [*SETTINGS, "repetition", "method"]
SEED_DTYPES = {"train_seed": "uint64", "test_seed": "uint64", "model_seed": "uint64"}
REGIONS = {"left": "left_interior", "right": "right_interior", "boundary": "boundary"}
COLUMNS = [
    *IDENTITY, "test_mse", *(f"{key}_mse" for key in REGIONS), *(f"{key}_n" for key in REGIONS),
    *SEED_DTYPES, "status", "detail", "tuning",
]
OUTPUT = Path("followup/multidimensional/results")
EXTREME_MSE = 10.0
NEAR_BASIS = 0.90
REGIONAL_METRICS = (*REGIONS.values(), "pooled_interior", "boundary_minus_interior")


@dataclass(frozen=True)
class PlannedContrast:
    name: str
    earlier: tuple[str, int]
    later: tuple[str, int]
    switching_cost: bool = False


PLANNED = (
    PlannedContrast("padding_fixed_2_to_3", ("fixed", 2), ("fixed", 3)),
    PlannedContrast("padding_fixed_2_to_5", ("fixed", 2), ("fixed", 5)),
    PlannedContrast("padding_switching_3_to_5", ("switching", 3), ("switching", 5)),
    *(PlannedContrast(f"switching_vs_stable_d{d}", ("stable", d), ("switching", d), True) for d in (2, 3, 5)),
    PlannedContrast("switching_two_vs_stable_two_d5", ("stable_two", 5), ("switching_two", 5), True),
)


def _valid_loss(values: pd.Series) -> pd.Series:
    return np.isfinite(values) & values.ge(0)


def _prepare(raw: pd.DataFrame) -> pd.DataFrame:
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing loss columns {sorted(missing)}")
    if raw.empty or raw[[*IDENTITY, *SEED_DTYPES]].isna().any().any():
        raise ValueError("Loss data must have complete repetition and seed keys")
    if raw.duplicated(IDENTITY).any() or not set(raw.method) <= set(METHODS):
        raise ValueError("Loss data contain duplicate keys or an unknown method")
    seeds = raw[[*BLOCK, "train_seed", "test_seed"]].drop_duplicates()
    if seeds.duplicated(BLOCK).any():
        raise ValueError("Training and test seeds vary inside a shared repetition block")
    successful = raw.status.eq("ok") & _valid_loss(raw.test_mse)
    losses = raw.assign(total=raw.test_mse.where(successful))
    for key, region in REGIONS.items():
        mse = raw[f"{key}_mse"]
        losses[region] = mse.where(successful & _valid_loss(mse) & raw[f"{key}_n"].gt(0))
    regional = losses.loc[losses.layout.ne("fixed"), [*BLOCK, *(f"{key}_n" for key in REGIONS)]]
    if regional.dropna().drop_duplicates().duplicated(BLOCK).any():
        raise ValueError("Region counts vary inside a shared repetition block")
    left, right = losses.left_n, losses.right_n
    losses["pooled_interior"] = (losses.left_interior * left + losses.right_interior * right) / (left + right)
    losses["boundary_minus_interior"] = losses.boundary - losses.pooled_interior
    return losses


def _primary_tables(losses: pd.DataFrame) -> dict[str, pd.DataFrame]:
    performance, pairwise, rankings, outcomes = [], [], [], []
    for keys, rows in losses.groupby(SETTINGS, sort=True):
        scenario = dict(zip(SETTINGS, keys, strict=True))
        wide = rows.pivot(index="repetition", columns="method", values="total").reindex(columns=METHODS)
        matched = wide.dropna()
        for method in METHODS:
            selected = rows.loc[rows.method.eq(method)]
            values = selected.total.dropna().to_numpy()
            mean, mcse, lower, upper = _moments(values)
            median, q975 = np.quantile(values, [0.5, 0.975]) if len(values) else [np.nan] * 2
            maximum = values.max() if len(values) else np.nan
            performance.append({
                **scenario, "method": method, "repetitions": len(selected), "successful": len(values),
                "failed": len(selected) - len(values), "mean_mse": mean, "mcse": mcse, "median_mse": median,
                "ci_low": lower, "ci_high": upper, "sd_mse": mcse * np.sqrt(len(values)), "q975_mse": q975,
                "maximum_mse": maximum, "max_to_median": maximum / median if median > 0 else np.nan,
                "extreme_count": int((values >= EXTREME_MSE).sum()), "paired_repetitions": len(matched),
                "paired_mean_mse": matched[method].mean(),
            })

        worse_than = dict.fromkeys(METHODS, 0)
        better_than = dict.fromkeys(METHODS, 0)
        for method_a, method_b in METHOD_PAIRS:
            mean, mcse, lower, upper = _moments((matched[method_a] - matched[method_b]).to_numpy(), PAIR_ALPHA)
            pairwise.append({
                **scenario, "method_a": method_a, "method_b": method_b, "paired": len(matched),
                "mean_difference": mean, "mcse": mcse, "ci_low": lower, "ci_high": upper,
            })
            if upper < 0:
                better_than[method_a] += 1
                worse_than[method_b] += 1
            elif lower > 0:
                better_than[method_b] += 1
                worse_than[method_a] += 1

        means = matched.mean().sort_values(kind="stable")
        leader = means.index[0] if len(matched) else ""
        best = means.iloc[0]
        winner = "NO CLEAR WINNER"
        for position, (method, mean) in enumerate(means.items(), start=1):
            lowest = 1 + worse_than[method]
            highest = len(METHODS) - better_than[method]
            rank = lowest if lowest == highest else np.nan
            clear_winner = rank == 1 and method == leader
            if clear_winner:
                winner = method
            rankings.append({
                **scenario, "method": method, "paired": len(matched), "mean_mse": mean,
                "numerical_rank": position if len(matched) else np.nan,
                "rank_low": lowest, "rank_high": highest, "clear_rank": rank, "clear_winner": clear_winner,
                "excess_mse": mean - best, "ratio_to_best": mean / best if best > 0 else np.nan,
            })
        outcomes.append({**scenario, "paired": len(matched), "lowest_mean_method": leader, "winner": winner})
    return {
        "performance": pd.DataFrame(performance), "pairwise": pd.DataFrame(pairwise),
        "rankings": pd.DataFrame(rankings), "scenario_outcomes": pd.DataFrame(outcomes),
    }


def _strata(raw: pd.DataFrame, columns: tuple[str, ...]):
    yield "overall", "All", raw
    for column in columns:
        for value, subset in raw.groupby(column, sort=True):
            yield column, value, subset


def _rank_summary(rankings: pd.DataFrame) -> pd.DataFrame:
    records = []
    for stratum, level, data in _strata(rankings, ("d", "n", "sigma", "layout", "shape")):
        for method in METHODS:
            rows = data.loc[data.method.eq(method)]
            records.append({
                "stratum": stratum, "level": level, "method": method, "settings": len(rows),
                "lowest_mean": int(rows.numerical_rank.eq(1).sum()),
                "clear_first": int(rows.clear_rank.eq(1).sum()), "clear_second": int(rows.clear_rank.eq(2).sum()),
                "clear_third": int(rows.clear_rank.eq(3).sum()), "unresolved": int(rows.clear_rank.isna().sum()),
                "mean_excess_mse": rows.excess_mse.mean(), "mean_ratio_to_best": rows.ratio_to_best.mean(),
            })
    return pd.DataFrame(records)


def _regional_performance(losses: pd.DataFrame) -> pd.DataFrame:
    records = []
    routed = losses.loc[losses.layout.ne("fixed")]
    for keys, rows in routed.groupby([*SETTINGS, "method"], sort=True):
        scenario = dict(zip([*SETTINGS, "method"], keys, strict=True))
        counts = rows[[f"{key}_n" for key in REGIONS]].sum(axis=1, min_count=len(REGIONS))
        for key, region in [*REGIONS.items(), ("interior", "pooled_interior")]:
            count = rows.left_n + rows.right_n if key == "interior" else rows[f"{key}_n"]
            values = rows[region].dropna().to_numpy()
            mean, mcse, lower, upper = _moments(values)
            records.append({
                **scenario, "region": region, "repetitions": len(values),
                "mean_mse": mean, "mcse": mcse, "median_mse": np.median(values) if len(values) else np.nan,
                "ci_low": lower, "ci_high": upper, "mean_test_count": count.mean(),
                "mean_test_share": (count / counts).mean(),
            })
    columns = [*SETTINGS, "method", "region", "repetitions", "mean_mse", "mcse", "median_mse", "ci_low", "ci_high",
               "mean_test_count", "mean_test_share"]
    return pd.DataFrame(records, columns=columns)


def _spline_diagnostics(losses: pd.DataFrame) -> pd.DataFrame:
    records = []
    selected = losses.loc[losses.method.eq("smoothing_spline") & losses.tuning.notna(), [*SETTINGS, "tuning"]]
    diagnostics = []
    for row in selected.itertuples(index=False, name=None):
        *settings, encoded = row
        tuning = json.loads(encoded)
        if "edf" in tuning and "basis_limit" in tuning:
            diagnostics.append((*settings, tuning["edf"], tuning["basis_limit"]))
    data = pd.DataFrame(diagnostics, columns=[*SETTINGS, "edf", "basis_limit"])
    for stratum, level, rows in _strata(data, ("d", "n", "sigma", "layout", "shape")):
        close = int(rows.edf.ge(NEAR_BASIS * rows.basis_limit).sum())
        records.append({
            "stratum": stratum, "level": level, "settings": len(rows[SETTINGS].drop_duplicates()), "fits": len(rows),
            "mean_edf": rows.edf.mean(), "median_edf": rows.edf.median(), "mean_basis_limit": rows.basis_limit.mean(),
            "near_basis_limit": close, "near_basis_fraction": close / len(rows) if len(rows) else np.nan,
        })
    return pd.DataFrame(records)


def _percent(difference: float, reference: float) -> float:
    return 100 * difference / reference if reference > 0 else np.nan


def _setting_effects(data: pd.DataFrame, label: dict):
    for key, setting in data.groupby(LEVELS, sort=True):
        matched = setting.loc[setting.difference.notna()]
        mean, mcse, lower, upper = _moments(matched.difference.to_numpy())
        reference = matched.reference.mean()
        yield {
            **label, **dict(zip(LEVELS, key, strict=True)), "repetitions": len(setting), "paired": len(matched),
            "mean_difference": mean, "mcse": mcse, "ci_low": lower, "ci_high": upper,
            "mean_reference_mse": reference, "percent_change": _percent(mean, reference),
        }


def _combined_effect(data: pd.DataFrame) -> dict:
    blocks = []
    for _, block in data.groupby(["n", "sigma"], sort=True):
        effects = block.pivot(index="repetition", columns="shape", values="difference")
        complete = effects.dropna()
        if len(complete) < 2:
            blocks.append((effects.shape[1], len(complete), np.nan, np.nan, np.nan))
            continue
        mean, mcse, _, _ = _moments(complete.mean(axis=1).to_numpy())
        reference = block.loc[block.repetition.isin(complete.index), "reference"].mean()
        blocks.append((effects.shape[1], len(complete), mean, mcse, reference))

    eligible = np.array([block for block in blocks if block[1] >= 2], dtype=float)
    mean = mcse = lower = upper = reference = degrees = np.nan
    settings_used = matched_repetitions = 0
    if len(eligible):
        settings, repetitions, means, ses, references = eligible.T
        weights = settings / settings.sum()
        settings_used = int(settings.sum())
        matched_repetitions = int(repetitions.sum())
        mean = float(np.dot(weights, means))
        reference = float(np.dot(weights, references))
        variance_terms = (weights * ses)**2
        variance = variance_terms.sum()
        mcse = np.sqrt(variance)
        denominator = (variance_terms**2 / (repetitions - 1)).sum()
        margin = 0.0
        if denominator > 0:
            degrees = variance**2 / denominator
            margin = t.isf(0.025, degrees) * mcse
        lower, upper = mean - margin, mean + margin
    return {
        "settings": sum(block[0] for block in blocks), "estimable_settings": settings_used,
        "blocks": len(blocks), "estimable_blocks": len(eligible), "paired_block_repetitions": matched_repetitions,
        "mean_difference": mean, "mcse": mcse, "ci_low": lower, "ci_high": upper, "degrees_of_freedom": degrees,
        "mean_reference_mse": reference, "percent_change": _percent(mean, reference),
    }


def _contrast_data(losses: pd.DataFrame, spec: PlannedContrast):
    metrics = ("total", *REGIONAL_METRICS) if spec.switching_cost else ("total",)
    keys = [*LEVELS, "repetition", "method"]
    earlier = losses.loc[losses.layout.eq(spec.earlier[0]) & losses.d.eq(spec.earlier[1]), [*keys, *metrics]]
    later = losses.loc[losses.layout.eq(spec.later[0]) & losses.d.eq(spec.later[1]), [*keys, *metrics]]
    matched_levels = earlier[LEVELS].drop_duplicates().merge(later[LEVELS].drop_duplicates(), on=LEVELS)
    matched = earlier.merge(later, on=keys, how="outer", suffixes=("_reference", "_candidate"), validate="one_to_one")
    matched = matched.merge(matched_levels, on=LEVELS, validate="many_to_one")
    if matched.empty:
        return
    for metric in metrics:
        reference = matched[f"{metric}_reference"]
        costs = matched[keys].assign(difference=matched[f"{metric}_candidate"] - reference)
        comparisons = costs.pivot(index=[*LEVELS, "repetition"], columns="method", values="difference").reindex(columns=METHODS)
        for method in METHODS:
            rows = costs.loc[costs.method.eq(method)].drop(columns="method")
            rows["reference"] = np.nan if metric == "boundary_minus_interior" else reference.loc[rows.index]
            yield metric, method, "", rows
        if spec.switching_cost:
            for method_a, method_b in METHOD_PAIRS:
                difference = comparisons[method_a] - comparisons[method_b]
                yield metric, method_a, method_b, difference.rename("difference").reset_index().assign(reference=np.nan)


def _planned_contrasts(losses: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    settings, summary = [], []
    for spec in PLANNED:
        for metric, method_a, method_b, data in _contrast_data(losses, spec):
            label = {"contrast": spec.name, "metric": metric, "method_a": method_a, "method_b": method_b}
            settings.extend(_setting_effects(data, label))
            for stratum, level, rows in _strata(data, ("n", "sigma", "shape")):
                summary.append({**label, "stratum": stratum, "level": level, **_combined_effect(rows)})
    labels = ["contrast", "metric", "method_a", "method_b"]
    effect = ["mean_difference", "mcse", "ci_low", "ci_high", "mean_reference_mse", "percent_change"]
    group = ["stratum", "level", "settings", "estimable_settings", "blocks", "estimable_blocks", "paired_block_repetitions"]
    return (
        pd.DataFrame(settings, columns=[*labels, *LEVELS, "repetitions", "paired", *effect]),
        pd.DataFrame(summary, columns=[*labels, *group, *effect, "degrees_of_freedom"]),
    )


def analyse(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Make primary ranks, diagnostics, and block-stratified matched contrasts."""
    losses = _prepare(raw)
    primary = _primary_tables(losses)
    settings, summary = _planned_contrasts(losses)
    diagnostic_keys = [*IDENTITY, *SEED_DTYPES, "status", "detail", "test_mse"]
    return {
        **primary, "rank_summary": _rank_summary(primary["rankings"]),
        "regional_performance": _regional_performance(losses), "spline_diagnostics": _spline_diagnostics(losses),
        "contrast_settings": settings, "contrast_summary": summary,
        "extreme_losses": losses.loc[losses.total.ge(EXTREME_MSE), diagnostic_keys],
        "failures": losses.loc[losses.total.isna(), diagnostic_keys],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=OUTPUT / "raw_losses.csv.gz")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    raw = pd.read_csv(arguments.raw, usecols=COLUMNS, dtype=SEED_DTYPES, float_precision="round_trip")
    tables = analyse(raw)
    arguments.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(arguments.output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
