"""Analyse method regimes using shared dimension-level repetition blocks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .analysis import _moments
from .multidim_analysis import EXTREME_MSE, METHODS, METHOD_PAIRS, SEED_DTYPES, _percent, _strata, _valid_loss
from .oblique_analysis import (
    EFFECT_COLUMNS, IDENTITY, SETTINGS, SPLINE_TOLERANCE, SUPPORT_COLUMNS, _effects, _preference_counts, _primary,
)


OUTPUT = Path("followup/method-regimes/results")
METRICS = ("test_mse", "signal_mse")
COLUMNS = [*IDENTITY, *METRICS, *SEED_DTYPES, "status", "detail", "tuning"]
SHAPE_FAMILY = {
    "smooth_transition": "transition", "sharp_transition": "transition", "jump": "transition",
    "quadrants": "transfer", "two_ridges": "transfer", "radial_gaussian": "control",
}
MATERIAL_MSE = 0.02
CONTRAST_STRATA = ("d", "n", "sigma", "shape", "orientation")
FULL = "neural_full"
SENSITIVITY_COMPARATORS = {
    "full_minus_80_percent": "neural_fixed",
    "full_minus_spline": "smoothing_spline",
    "full_minus_forest": "random_forest",
}


@dataclass(frozen=True)
class Contrast:
    name: str
    axis: str
    reference: str | int
    candidate: str | int
    families: tuple[str, ...]


CONTRASTS = (
    Contrast("rotation_partial_aligned", "orientation", "aligned", "partial", ("transition",)),
    Contrast("rotation_oblique_aligned", "orientation", "aligned", "oblique", ("transition", "transfer")),
    Contrast("sharp_minus_smooth", "shape", "smooth_transition", "sharp_transition", ("transition",)),
    Contrast("jump_minus_smooth", "shape", "smooth_transition", "jump", ("transition",)),
    Contrast("n2000_minus_n500", "n", 500, 2000, tuple(dict.fromkeys(SHAPE_FAMILY.values()))),
)


def _prepare(raw: pd.DataFrame, methods: tuple[str, ...]) -> pd.DataFrame:
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing loss columns {sorted(missing)}")
    if raw.empty or raw[[*IDENTITY, *SEED_DTYPES]].isna().any().any():
        raise ValueError("Loss data must have complete repetition and seed keys")
    if raw.duplicated(IDENTITY).any() or set(raw.method) != set(methods):
        raise ValueError("Loss data contain duplicate keys or an incorrect roster of methods")
    family = raw["shape"].map(SHAPE_FAMILY)
    if family.isna().any():
        raise ValueError("Loss data contain an unknown shape")
    data_keys = ["d", "repetition"]
    data_seeds = raw[[*data_keys, "train_seed", "test_seed"]].drop_duplicates()
    if data_seeds.duplicated(data_keys).any():
        raise ValueError("Training and test seeds vary inside a shared dimension repetition")
    model_keys = ["d", "n", "repetition", "method"]
    model_seeds = raw[[*model_keys, "model_seed"]].drop_duplicates()
    if model_seeds.duplicated(model_keys).any():
        raise ValueError("Model seeds vary inside a shared n and dimension repetition")
    okay = raw.status.eq("ok")
    return raw.assign(
        family=family,
        total=raw.test_mse.where(okay & _valid_loss(raw.test_mse)),
        structural=raw.signal_mse.where(okay & _valid_loss(raw.signal_mse)),
    )


def _near_best_and_practical(tables: dict[str, pd.DataFrame]) -> None:
    pairs = tables["pairwise"]
    first = pairs.loc[pairs.ci_high.lt(-MATERIAL_MSE), [*SETTINGS, "method_a"]].rename(columns={"method_a": "method"})
    second = pairs.loc[pairs.ci_low.gt(MATERIAL_MSE), [*SETTINGS, "method_b"]].rename(columns={"method_b": "method"})
    votes = pd.concat([first, second]).groupby([*SETTINGS, "method"]).size().rename("practical_votes").reset_index()
    rankings = tables["rankings"].merge(votes, on=[*SETTINGS, "method"], how="left", validate="one_to_one")
    minimum = rankings.groupby(SETTINGS).mean_mse.transform("min")
    rankings["near_best"] = rankings.mean_mse.le(minimum + MATERIAL_MSE)
    rankings["practical_winner"] = rankings.numerical_rank.eq(1) & rankings.practical_votes.eq(len(METHODS) - 1)
    tables["rankings"] = rankings.drop(columns="practical_votes")
    winners = rankings.loc[rankings.practical_winner, [*SETTINGS, "method"]].rename(columns={"method": "practical_winner"})
    outcomes = tables["scenario_outcomes"].merge(winners, on=SETTINGS, how="left", validate="one_to_one")
    outcomes["practical_winner"] = outcomes.practical_winner.fillna("NO PRACTICAL WINNER")
    tables["scenario_outcomes"] = outcomes

    strata = []
    for stratum, level, rows in _strata(rankings, CONTRAST_STRATA):
        counts = rows.groupby("method")[["near_best", "practical_winner"]].sum().reset_index()
        strata.append(counts.assign(stratum=stratum, level=level).rename(columns={"practical_winner": "practical_first"}))
    tables["rank_summary"] = tables["rank_summary"].merge(pd.concat(strata), on=["stratum", "level", "method"], validate="one_to_one")


def _signal_performance(losses: pd.DataFrame) -> pd.DataFrame:
    summaries = []
    keys = [*SETTINGS, "method"]
    for values, group in losses.groupby(keys, sort=True):
        estimates = group.structural.dropna().to_numpy()
        mean, mcse, low, high = _moments(estimates)
        summaries.append({
            **dict(zip(keys, values, strict=True)), "signal_successful": len(estimates), "mean_signal_mse": mean,
            "median_signal_mse": np.median(estimates) if len(estimates) else np.nan,
            "signal_mcse": mcse, "signal_ci_low": low, "signal_ci_high": high,
        })
    return pd.DataFrame(summaries)


def _combined_effect(data: pd.DataFrame) -> dict:
    dimensions = []
    columns = [key for key in SETTINGS if key != "d"]
    for _, block in data.groupby("d", sort=True):
        effects = block.pivot(index="repetition", columns=columns, values="difference")
        complete = effects.dropna()
        if len(complete) < 2:
            dimensions.append((effects.shape[1], len(complete), np.nan, np.nan, np.nan))
            continue
        mean, mcse, _, _ = _moments(complete.mean(axis=1).to_numpy())
        reference = block.loc[block.repetition.isin(complete.index), "reference"].mean()
        dimensions.append((effects.shape[1], len(complete), mean, mcse, reference))

    eligible = np.array([dimension for dimension in dimensions if dimension[1] >= 2], dtype=float)
    mean = mcse = low = high = reference = degrees = np.nan
    settings_used = matched_repetitions = 0
    if len(eligible):
        settings, repetitions, means, ses, references = eligible.T
        weights = settings / settings.sum()
        settings_used = int(settings.sum())
        matched_repetitions = int(repetitions.sum())
        mean, reference = np.dot(weights, means), np.dot(weights, references)
        variance_terms = (weights * ses)**2
        variance = variance_terms.sum()
        mcse = np.sqrt(variance)
        denominator = (variance_terms**2 / (repetitions - 1)).sum()
        margin = 0.0
        if denominator > 0:
            degrees = variance**2 / denominator
            margin = t.isf(0.025, degrees) * mcse
        low, high = mean - margin, mean + margin
    return {
        "settings": sum(dimension[0] for dimension in dimensions), "estimable_settings": settings_used,
        "blocks": len(dimensions), "estimable_blocks": len(eligible), "paired_block_repetitions": matched_repetitions,
        "mean_difference": mean, "mcse": mcse, "ci_low": low, "ci_high": high, "degrees_of_freedom": degrees,
        "mean_reference_mse": reference, "percent_change": _percent(mean, reference),
    }


def _wide(losses: pd.DataFrame, metric: str) -> pd.DataFrame:
    values = "total" if metric == "test_mse" else "structural"
    losses = losses.pivot(index=[*SETTINGS, "repetition"], columns="method", values=values).reindex(columns=METHODS)
    return losses.where(losses.notna().all(axis=1), np.nan)


def _match_settings(wide: pd.DataFrame, contrast: Contrast, family: str) -> pd.DataFrame:
    """Keep the two setting rosters and align their common sampled repetitions."""
    values = wide.reset_index()
    values = values.loc[values["shape"].map(SHAPE_FAMILY).eq(family)]
    keys = [key for key in SETTINGS if key != contrast.axis]
    earlier = values.loc[values[contrast.axis].eq(contrast.reference)].drop(columns=contrast.axis)
    later = values.loc[values[contrast.axis].eq(contrast.candidate)].drop(columns=contrast.axis)
    settings = earlier[keys].drop_duplicates().merge(later[keys].drop_duplicates(), on=keys, validate="one_to_one")
    rows = earlier.merge(later, on=[*keys, "repetition"], how="outer", suffixes=("_reference", "_candidate"), validate="one_to_one")
    return rows.merge(settings, on=keys, validate="many_to_one").assign(**{contrast.axis: contrast.candidate})


def _records(rows: pd.DataFrame, label: dict, settings: list, summary: list) -> None:
    settings.extend({**label, **effect} for effect in _effects(SETTINGS, rows))
    for stratum, level, subset in _strata(rows, CONTRAST_STRATA):
        summary.append({**label, "stratum": stratum, "level": level, **_combined_effect(subset)})


def _contrast_frames(settings: list, summary: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = ["contrast", "family", "metric", "method_a", "method_b"]
    return (
        pd.DataFrame(settings, columns=[*labels, *SETTINGS, "repetitions", "paired", *EFFECT_COLUMNS]),
        pd.DataFrame(summary, columns=[*labels, "stratum", "level", *SUPPORT_COLUMNS, *EFFECT_COLUMNS, "degrees_of_freedom"]),
    )


def _planned(losses: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    settings, summary = [], []
    comparators = (*((method, "") for method in METHODS), *METHOD_PAIRS)
    for metric in METRICS:
        wide = _wide(losses, metric)
        for contrast in CONTRASTS:
            for family in contrast.families:
                paired = _match_settings(wide, contrast, family)
                if paired.empty:
                    continue
                deltas = {method: paired[f"{method}_candidate"] - paired[f"{method}_reference"] for method in METHODS}
                for method_a, method_b in comparators:
                    difference = deltas[method_a] - deltas[method_b] if method_b else deltas[method_a]
                    reference = np.nan if method_b else paired[f"{method_a}_reference"]
                    rows = paired[[*SETTINGS, "repetition"]].assign(difference=difference, reference=reference)
                    label = {"contrast": contrast.name, "family": family, "metric": metric, "method_a": method_a, "method_b": method_b}
                    _records(rows, label, settings, summary)
    return _contrast_frames(settings, summary)


def _head_to_head(losses: pd.DataFrame, primary_pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    neural = "neural_fixed"
    wide = _wide(losses, "test_mse")
    intervals = primary_pairs.loc[primary_pairs.method_b.eq(neural)]
    settings, summary = [], []
    for competitor in SENSITIVITY_COMPARATORS.values():
        if competitor == neural:
            continue
        values = (wide[neural] - wide[competitor]).rename("difference").to_frame().assign(reference=wide[competitor]).reset_index()
        effects = pd.DataFrame(_effects(SETTINGS, values))
        primary = intervals.loc[intervals.method_a.eq(competitor), [*SETTINGS, "ci_low", "ci_high"]]
        primary = primary.rename(columns={"ci_low": "simultaneous_ci_high", "ci_high": "simultaneous_ci_low"})
        primary[["simultaneous_ci_low", "simultaneous_ci_high"]] *= -1
        effects = effects.merge(primary, on=SETTINGS, validate="one_to_one")
        effects["supported_decision"] = np.select(
            [effects.simultaneous_ci_high.lt(0), effects.simultaneous_ci_low.gt(0)],
            ["neural", "competitor"], default="unresolved",
        )
        effects["practical_decision"] = np.select(
            [effects.simultaneous_ci_high.lt(-MATERIAL_MSE), effects.simultaneous_ci_low.gt(MATERIAL_MSE)],
            ["neural", "competitor"], default="unresolved",
        )
        label = {"method_a": neural, "method_b": competitor}
        settings.append(effects.assign(**label))
        for stratum, level, subset in _strata(values, CONTRAST_STRATA):
            included = effects.merge(subset[SETTINGS].drop_duplicates(), on=SETTINGS)
            summary.append({
                **label, "stratum": stratum, "level": level, **_combined_effect(subset), **_preference_counts(included),
                "neural_practical": int(included.practical_decision.eq("neural").sum()),
                "competitor_practical": int(included.practical_decision.eq("competitor").sum()),
            })
    return pd.concat(settings, ignore_index=True), pd.DataFrame(summary)


def _sensitivity(losses: pd.DataFrame, sensitivity: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    settings, summary = [], []
    keys = [*SETTINGS, "repetition"]
    blocks = sensitivity[keys].drop_duplicates().sort_values(keys).reset_index(drop=True)
    corresponding = losses.loc[losses.method.eq("neural_fixed")].merge(blocks, on=keys, validate="one_to_one")
    columns = [*keys, *SEED_DTYPES]
    main_keys = corresponding[columns].sort_values(keys).reset_index(drop=True)
    sensitivity_keys = sensitivity[columns].sort_values(keys).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(main_keys, sensitivity_keys, check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise ValueError("Sensitivity inputs do not match the primary network's settings, repetitions, and seeds") from error

    for metric in METRICS:
        wide = _wide(losses, metric).reset_index()
        diagnostic = sensitivity[[*keys, "total" if metric == "test_mse" else "structural"]].rename(columns={
            "total": FULL, "structural": FULL,
        })
        values = wide.merge(diagnostic, on=keys, validate="one_to_one")
        full = values[FULL].where(values[[*METHODS, FULL]].notna().all(axis=1))
        for contrast, comparator in SENSITIVITY_COMPARATORS.items():
            records = values[keys].assign(difference=full - values[comparator], reference=values[comparator])
            records = records.assign(family=records["shape"].map(SHAPE_FAMILY))
            label = {"contrast": contrast, "metric": metric, "method_a": FULL, "method_b": comparator}
            for family, rows in records.groupby("family", sort=True):
                _records(rows, {**label, "family": family}, settings, summary)
            for stratum, level, subset in _strata(records, CONTRAST_STRATA):
                summary.append({**label, "family": "all", "stratum": stratum, "level": level, **_combined_effect(subset)})
    return _contrast_frames(settings, summary)


def _spline_equivalence(losses: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected = losses.loc[losses.method.eq("smoothing_spline")]
    setting_keys = [key for key in SETTINGS if key != "orientation"]
    keys = [*setting_keys, "repetition", *SEED_DTYPES]
    equivalence, exceptions = [], []
    for metric, column in zip(METRICS, ("total", "structural"), strict=True):
        wide = selected.pivot(index=keys, columns="orientation", values=column)
        for orientation in ("partial", "oblique"):
            aligned = wide.reindex(columns=["aligned", orientation]).dropna().reset_index()
            aligned = aligned.rename(columns={"aligned": "aligned_mse", orientation: "rotated_mse"})
            absolute = (aligned.rotated_mse - aligned.aligned_mse).abs()
            scale = aligned.aligned_mse.abs().clip(lower=1.0)
            paired = aligned.assign(
                absolute_difference=absolute, scaled_absolute_difference=absolute / scale,
                tolerance=SPLINE_TOLERANCE * scale, exceeds_tolerance=absolute.gt(SPLINE_TOLERANCE * scale),
                family=aligned["shape"].map(SHAPE_FAMILY),
            )
            label = {"metric": metric, "orientation": orientation}
            exceptions.append(paired.loc[paired.exceeds_tolerance].assign(**label))
            for stratum, level, rows in _strata(paired, ("d", "n", "sigma", "shape", "family")):
                equivalence.append({
                    **label, "stratum": stratum, "level": level, "settings": len(rows[setting_keys].drop_duplicates()),
                    "paired": len(rows), "mean_abs_mse_difference": rows.absolute_difference.mean(),
                    "q95_abs_mse_difference": rows.absolute_difference.quantile(0.95),
                    "max_abs_mse_difference": rows.absolute_difference.max(),
                    "max_scaled_absolute_difference": rows.scaled_absolute_difference.max(),
                    "relative_tolerance": SPLINE_TOLERANCE, "above_tolerance": int(rows.exceeds_tolerance.sum()),
                })
    return pd.DataFrame(equivalence), pd.concat(exceptions, ignore_index=True)


def analyse(raw: pd.DataFrame, sensitivity_raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build primary ranks, practical comparisons, and tagged diagnostic contrasts."""
    losses = _prepare(raw, METHODS)
    sensitivity = _prepare(sensitivity_raw, (FULL,))
    primary = _primary(losses)
    _near_best_and_practical(primary)
    primary["performance"] = primary["performance"].merge(_signal_performance(losses), on=[*SETTINGS, "method"], validate="one_to_one")
    contrast_settings, contrast_summary = _planned(losses)
    sensitivity_settings, sensitivity_summary = _sensitivity(losses, sensitivity)
    head_to_head_settings, head_to_head_summary = _head_to_head(losses, primary["pairwise"])
    spline_equivalence, spline_exceptions = _spline_equivalence(losses)
    flags = [*IDENTITY, *SEED_DTYPES, "status", "detail", *METRICS]
    failed = losses.total.isna() | losses.structural.isna()
    sensitivity_failed = sensitivity.total.isna() | sensitivity.structural.isna()
    return {
        **primary, "contrast_settings": contrast_settings, "contrast_summary": contrast_summary,
        "sensitivity_settings": sensitivity_settings, "sensitivity_summary": sensitivity_summary,
        "head_to_head_settings": head_to_head_settings, "head_to_head_summary": head_to_head_summary,
        "spline_equivalence": spline_equivalence, "spline_equivalence_exceptions": spline_exceptions,
        "failures": losses.loc[failed, flags], "sensitivity_failures": sensitivity.loc[sensitivity_failed, flags],
        "extreme_losses": losses.loc[losses.total.ge(EXTREME_MSE), flags],
    }


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=COLUMNS, dtype=SEED_DTYPES, float_precision="round_trip")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=OUTPUT / "raw_losses.csv.gz")
    parser.add_argument("--sensitivity", type=Path, default=OUTPUT / "sensitivity_losses.csv.gz")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    tables = analyse(_read(args.raw), _read(args.sensitivity))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
