"""Paired analysis of regression prediction on aligned and rotated designs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .analysis import _moments
from .multidim_analysis import (
    EXTREME_MSE, METHODS, METHOD_PAIRS, SEED_DTYPES, _percent, _primary_tables,
    _rank_summary, _spline_diagnostics, _strata, _valid_loss,
)


CELL = ["d", "n", "sigma"]
SETTINGS = ["shape", "orientation", *CELL]
ROTATION_SETTINGS = ["shape", *CELL]
BLOCK = [*CELL, "repetition"]
IDENTITY = [*SETTINGS, "repetition", "method"]
COLUMNS = [*IDENTITY, "test_mse", *SEED_DTYPES, "status", "detail", "tuning"]
ORIENTATIONS = ("aligned", "oblique")
REFERENCE_METHODS = ("smoothing_spline", "random_forest")
CONTROL = "radial_quadratic"
SPLINE_TOLERANCE = 1e-8
OUTPUT = Path("followup/oblique-signals/results")
CONTRAST_STRATA = ("d", "n", "sigma", "shape")
EFFECT_COLUMNS = ["mean_difference", "mcse", "ci_low", "ci_high", "mean_reference_mse", "percent_change"]
SUPPORT_COLUMNS = ["settings", "estimable_settings", "blocks", "estimable_blocks", "paired_block_repetitions"]


def _prepare(raw: pd.DataFrame) -> pd.DataFrame:
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing loss columns {sorted(missing)}")
    if raw.empty or raw[[*IDENTITY, *SEED_DTYPES]].isna().any().any():
        raise ValueError("Loss data must have complete repetition and seed keys")
    if raw.duplicated(IDENTITY).any() or not set(raw.method) <= set(METHODS):
        raise ValueError("Loss data contain duplicate keys or an unknown method")
    if not set(raw.orientation) <= set(ORIENTATIONS):
        raise ValueError("Loss data contain an unknown orientation")
    if (raw["shape"].eq(CONTROL) & raw.orientation.eq("oblique")).any():
        raise ValueError("The radial control must have only the aligned label")
    seeds = raw[[*BLOCK, "train_seed", "test_seed"]].drop_duplicates()
    if seeds.duplicated(BLOCK).any():
        raise ValueError("Training and test seeds vary inside a shared repetition block")
    model_keys = [*BLOCK, "method"]
    model_seeds = raw[[*model_keys, "model_seed"]].drop_duplicates()
    if model_seeds.duplicated(model_keys).any():
        raise ValueError("A method's seed varies inside a shared repetition block")
    return raw.assign(total=raw.test_mse.where(raw.status.eq("ok") & _valid_loss(raw.test_mse)))


def _primary(losses: pd.DataFrame) -> dict[str, pd.DataFrame]:
    renamed = losses.rename(columns={"orientation": "layout"})
    output = _primary_tables(renamed)
    output["rank_summary"] = _rank_summary(output["rankings"])
    output["spline_diagnostics"] = _spline_diagnostics(renamed)
    for name, table in output.items():
        output[name] = table.rename(columns={"layout": "orientation"})
        if "stratum" in table:
            output[name]["stratum"] = table.stratum.replace({"layout": "orientation"})
    return output


def _effects(keys: list[str], rows: pd.DataFrame):
    for key, setting in rows.groupby(keys, sort=True):
        paired = setting.loc[setting.difference.notna()]
        mean, mcse, low, high = _moments(paired.difference.to_numpy())
        reference = paired.reference.mean()
        yield {
            **dict(zip(keys, key, strict=True)), "repetitions": len(setting), "paired": len(paired),
            "mean_difference": mean, "mcse": mcse, "ci_low": low, "ci_high": high,
            "mean_reference_mse": reference, "percent_change": _percent(mean, reference),
        }


def _combined_effect(data: pd.DataFrame) -> dict:
    blocks = []
    for _, block in data.groupby(CELL, sort=True):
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


def _rotation(losses: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = [*ROTATION_SETTINGS, "repetition"]
    counts = losses.groupby(ROTATION_SETTINGS, sort=True).orientation.nunique().rename("orientation_count")
    paired_settings = counts[counts.eq(len(ORIENTATIONS))].reset_index()[ROTATION_SETTINGS]
    eligible = losses.merge(paired_settings, on=ROTATION_SETTINGS, validate="many_to_one")
    values = eligible.pivot(index=keys, columns=["orientation", "method"], values="total")
    values = values.reindex(columns=pd.MultiIndex.from_product([ORIENTATIONS, METHODS]))
    complete = values.notna().all(axis=1)
    reference = values["aligned"].where(complete, np.nan)
    deltas = values["oblique"] - reference

    settings, summary = [], []
    pairs = (*((method, "") for method in METHODS), *METHOD_PAIRS)
    for method_a, method_b in pairs:
        rows = deltas[method_a].rename("difference").to_frame()
        if method_b:
            rows["difference"] -= deltas[method_b]
        rows["reference"] = np.nan if method_b else reference[method_a]
        rows = rows.reset_index()
        label = {"method_a": method_a, "method_b": method_b}
        settings.extend({**label, **record} for record in _effects(ROTATION_SETTINGS, rows))
        for stratum, level, data in _strata(rows, CONTRAST_STRATA):
            summary.append({**label, "stratum": stratum, "level": level, **_combined_effect(data)})
    return (
        pd.DataFrame(settings, columns=[*ROTATION_SETTINGS, "method_a", "method_b", "repetitions", "paired", *EFFECT_COLUMNS]),
        pd.DataFrame(summary),
    )


def _preference_counts(rows: pd.DataFrame) -> dict:
    return {
        "neural_lower_mean": int(rows.mean_difference.lt(0).sum()),
        "competitor_lower_mean": int(rows.mean_difference.gt(0).sum()),
        "equal_mean": int(rows.mean_difference.eq(0).sum()),
        "unavailable_mean": int(rows.mean_difference.isna().sum()),
        "neural_supported": int(rows.supported_decision.eq("neural").sum()),
        "competitor_supported": int(rows.supported_decision.eq("competitor").sum()),
        "unresolved": int(rows.supported_decision.eq("unresolved").sum()),
    }


def _head_to_head(losses: pd.DataFrame, primary_pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    neural = "neural_fixed"
    primary = primary_pairs.loc[primary_pairs.method_b.eq(neural), [*SETTINGS, "method_a", "ci_low", "ci_high"]]
    wide = losses.pivot(index=[*SETTINGS, "repetition"], columns="method", values="total").reindex(columns=METHODS)
    wide = wide.where(wide.notna().all(axis=1), np.nan)
    settings, summaries = [], []
    for competitor in REFERENCE_METHODS:
        difference = wide[neural] - wide[competitor]
        values = difference.rename("difference").to_frame().assign(reference=wide[competitor]).reset_index()
        rows = pd.DataFrame(_effects(SETTINGS, values))
        interval = primary.loc[primary.method_a.eq(competitor)].drop(columns="method_a")
        intervals = interval.rename(columns={"ci_low": "simultaneous_ci_high", "ci_high": "simultaneous_ci_low"})
        intervals[["simultaneous_ci_low", "simultaneous_ci_high"]] *= -1
        rows = rows.merge(intervals, on=SETTINGS, validate="one_to_one")
        rows["supported_decision"] = np.select(
            [rows.simultaneous_ci_high.lt(0), rows.simultaneous_ci_low.gt(0)],
            ["neural", "competitor"], default="unresolved",
        )
        settings.append(rows.assign(method_a=neural, method_b=competitor))

        for orientation, oriented in values.groupby("orientation", sort=True):
            subsets = list(_strata(oriented, CONTRAST_STRATA))
            subsets.append(("ridge_overall", "All", oriented.loc[oriented["shape"].ne(CONTROL)]))
            for stratum, level, subset in subsets:
                included = rows.merge(subset[SETTINGS].drop_duplicates(), on=SETTINGS)
                summaries.append({
                    "orientation": orientation, "method_a": neural, "method_b": competitor,
                    "stratum": stratum, "level": level, **_combined_effect(subset), **_preference_counts(included),
                })
    return pd.concat(settings, ignore_index=True), pd.DataFrame(summaries)


def _spline_equivalence(losses: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    spline = losses.loc[losses.method.eq("smoothing_spline")]
    keys = [*ROTATION_SETTINGS, "repetition", *SEED_DTYPES]
    wide = spline.pivot(index=keys, columns="orientation", values="total").reindex(columns=ORIENTATIONS)
    paired = wide.dropna().reset_index().rename(columns={face: f"{face}_mse" for face in ORIENTATIONS})
    scale = paired.aligned_mse.clip(lower=1.0)
    paired["absolute_difference"] = (paired.oblique_mse - paired.aligned_mse).abs()
    paired["scaled_absolute_difference"] = paired.absolute_difference / scale
    paired["tolerance"] = SPLINE_TOLERANCE * scale
    paired["exceeds_tolerance"] = paired.absolute_difference.gt(paired.tolerance)
    output = []
    for stratum, level, rows in _strata(paired, CONTRAST_STRATA):
        output.append({
            "stratum": stratum, "level": level, "settings": len(rows[ROTATION_SETTINGS].drop_duplicates()),
            "paired": len(rows), "mean_abs_mse_difference": rows.absolute_difference.mean(),
            "q95_abs_mse_difference": rows.absolute_difference.quantile(0.95),
            "max_abs_mse_difference": rows.absolute_difference.max(),
            "max_scaled_absolute_difference": rows.scaled_absolute_difference.max(),
            "relative_tolerance": SPLINE_TOLERANCE, "above_tolerance": int(rows.exceeds_tolerance.sum()),
        })
    return pd.DataFrame(output), paired.loc[paired.exceeds_tolerance]


def analyse(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return primary rankings, planned rotations and NN comparisons, and diagnostics."""
    losses = _prepare(raw)
    primary = _primary(losses)
    rotation_settings, rotation_summary = _rotation(losses)
    head_settings, head_summary = _head_to_head(losses, primary["pairwise"])
    spline_equivalence, spline_exceptions = _spline_equivalence(losses)
    flags = [*IDENTITY, *SEED_DTYPES, "status", "detail", "test_mse"]
    return {
        **primary, "rotation_settings": rotation_settings, "rotation_summary": rotation_summary,
        "head_to_head_settings": head_settings, "head_to_head_summary": head_summary,
        "spline_equivalence": spline_equivalence, "spline_equivalence_exceptions": spline_exceptions,
        "failures": losses.loc[losses.total.isna(), flags],
        "extreme_losses": losses.loc[losses.total.ge(EXTREME_MSE), flags],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=OUTPUT / "raw_losses.csv.gz")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    raw = pd.read_csv(args.raw, usecols=COLUMNS, dtype=SEED_DTYPES, float_precision="round_trip")
    tables = analyse(raw)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
