"""Analyse matched network-width, training-budget, and stopping contrasts."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .analysis import INPUT_COLUMNS, SCENARIO, SEED_DTYPES, _moments, _strata, analyse
from .types import METHODS, NEURAL_METHODS


DATASET_KEYS = [*SCENARIO, "repetition"]
RAW_KEYS = [*DATASET_KEYS, "method"]
DIAGNOSTIC_METHODS = ("wide_short", "narrow_long")
ANCHORS = ("smoothing_spline", "local_linear", "random_forest")
FOLLOWUP = Path("followup/neural-budget/results")


@dataclass(frozen=True)
class Contrast:
    name: str
    terms: tuple[tuple[str, int], ...]


def _comparison(candidate: str, reference: str) -> Contrast:
    return Contrast(f"{candidate}_vs_{reference}", ((candidate, 1), (reference, -1)))


CONTRASTS = (
    _comparison("narrow_long", "narrow_short"),
    _comparison("wide_short", "narrow_short"),
    _comparison("wide_long", "wide_short"),
    _comparison("wide_long", "narrow_long"),
    Contrast("width_budget_interaction", (
        ("wide_long", 1), ("wide_short", -1), ("narrow_long", -1), ("narrow_short", 1),
    )),
    _comparison("wide_long", "narrow_short"),
    _comparison("wide_early", "wide_long"),
    _comparison("wide_early", "narrow_early"),
    *(_comparison(candidate, reference) for candidate in ("wide_early", "wide_long") for reference in ANCHORS),
)
ADJUSTED_ALPHA = 0.05 / len(CONTRASTS)


def _validate_input(frame: pd.DataFrame, methods: tuple[str, ...], name: str) -> pd.DataFrame:
    missing = set(INPUT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns {sorted(missing)}")
    if frame.empty or frame[[*RAW_KEYS, *SEED_DTYPES]].isna().any().any():
        raise ValueError(f"{name} must contain complete repetition and seed keys")
    if set(frame.method) != set(methods) or frame.duplicated(RAW_KEYS).any():
        raise ValueError(f"{name} contains incorrect or duplicate method keys")
    if not frame.groupby(DATASET_KEYS, sort=False).size().eq(len(methods)).all():
        raise ValueError(f"{name} is missing methods within a repetition")
    datasets = frame[[*DATASET_KEYS, *SEED_DTYPES]].drop_duplicates()
    if datasets.duplicated(DATASET_KEYS).any():
        raise ValueError(f"{name} contains inconsistent seeds within a repetition")
    return datasets.sort_values(DATASET_KEYS).reset_index(drop=True)


def _assert_reused_inputs(original: pd.DataFrame, expanded: pd.DataFrame, diagnostic: pd.DataFrame) -> None:
    original_keys = _validate_input(original, METHODS, "Original losses")
    expanded_keys = _validate_input(expanded, METHODS, "Expanded losses")
    diagnostic_keys = _validate_input(diagnostic, DIAGNOSTIC_METHODS, "Diagnostic losses")
    try:
        pd.testing.assert_frame_equal(original_keys, expanded_keys, check_dtype=False, check_exact=True)
        pd.testing.assert_frame_equal(original_keys, diagnostic_keys, check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise ValueError("The three input files must have identical datasets and seed identifiers") from error

    original_classical = original.loc[~original.method.isin(NEURAL_METHODS), INPUT_COLUMNS]
    expanded_classical = expanded.loc[~expanded.method.isin(NEURAL_METHODS), INPUT_COLUMNS]
    try:
        pd.testing.assert_frame_equal(
            original_classical.set_index(RAW_KEYS).sort_index(),
            expanded_classical.set_index(RAW_KEYS).sort_index(),
            check_dtype=False, check_exact=True,
        )
    except AssertionError as error:
        raise ValueError("Expanded losses changed one or more original classical or baseline rows") from error


def _usable(frame: pd.DataFrame) -> pd.Series:
    return frame.status.eq("ok") & np.isfinite(frame.test_mse) & frame.test_mse.ge(0)


def _matched_losses(original: pd.DataFrame, expanded: pd.DataFrame, diagnostic: pd.DataFrame) -> pd.DataFrame:
    pieces = []
    sources = (
        (original, {"neural_early": "narrow_early", "neural_fixed": "narrow_short", **{name: name for name in ANCHORS}}),
        (expanded, {"neural_early": "wide_early", "neural_fixed": "wide_long"}),
        (diagnostic, {name: name for name in DIAGNOSTIC_METHODS}),
    )
    for frame, names in sources:
        selected = frame.loc[frame.method.isin(names)]
        rows = selected.loc[:, RAW_KEYS].assign(
            test_mse=selected.test_mse.where(_usable(selected)).to_numpy(),
            method=selected.method.map(names).to_numpy(),
        )
        pieces.append(rows)
    return pd.concat(pieces).pivot(index=DATASET_KEYS, columns="method", values="test_mse").reset_index()


def _percent(difference: float, reference: float) -> float:
    return 100 * difference / reference if reference > 0 else np.nan


def _scenario_effects(matched: pd.DataFrame) -> pd.DataFrame:
    output = []
    for keys, scenario in matched.groupby(SCENARIO, sort=True):
        identity = dict(zip(SCENARIO, keys, strict=True))
        for contrast in CONTRASTS:
            methods, weights = zip(*contrast.terms, strict=True)
            paired = scenario.loc[:, list(methods)].dropna()
            differences = paired.to_numpy() @ np.asarray(weights)
            mean, mcse, lower, upper = _moments(differences, ADJUSTED_ALPHA)
            candidate = reference = np.nan
            if len(methods) == 2:
                candidate, reference = paired.mean().to_numpy()
            decision = "negative" if upper < 0 else "positive" if lower > 0 else "unresolved"
            output.append({
                **identity, "contrast": contrast.name, "repetitions": len(scenario), "paired": len(paired),
                "mean_difference": mean, "mcse": mcse, "ci_low": lower, "ci_high": upper,
                "mean_candidate_mse": candidate, "mean_reference_mse": reference,
                "percent_change": _percent(mean, reference), "decision": decision,
            })
    return pd.DataFrame(output)


def _summary_effects(scenarios: pd.DataFrame) -> pd.DataFrame:
    output = []
    for stratum, level, stratum_rows in _strata(scenarios):
        for contrast, rows in stratum_rows.groupby("contrast", sort=False):
            usable = rows.loc[rows.mcse.notna()]
            count = len(usable)
            mean = mcse = lower = upper = degrees = np.nan
            candidate = usable.mean_candidate_mse.mean()
            reference = usable.mean_reference_mse.mean()
            if count:
                mean = usable.mean_difference.mean()
                variance_terms = usable.mcse**2 / count**2
                variance = variance_terms.sum()
                mcse = np.sqrt(variance)
                denominator = (variance_terms**2 / (usable.paired - 1)).sum()
                margin = 0.0
                if denominator > 0:
                    degrees = variance**2 / denominator
                    margin = t.isf(0.025, degrees) * mcse
                lower, upper = mean - margin, mean + margin
            output.append({
                "stratum": stratum, "level": level, "contrast": contrast,
                "scenarios": len(rows), "estimable_scenarios": count,
                "repetitions": int(rows.repetitions.sum()), "paired": int(rows.paired.sum()),
                "mean_difference": mean, "mcse": mcse, "ci_low": lower, "ci_high": upper,
                "degrees_of_freedom": degrees,
                "mean_candidate_mse": candidate, "mean_reference_mse": reference,
                "percent_change": _percent(mean, reference),
                "negative_clear": int(rows.decision.eq("negative").sum()),
                "positive_clear": int(rows.decision.eq("positive").sum()),
                "unresolved": int(rows.decision.eq("unresolved").sum()),
            })
    return pd.DataFrame(output)


def _movements(original: dict, expanded: dict) -> dict[str, pd.DataFrame]:
    strata = ["stratum", "level"]
    placements = original["rank_summary"].merge(
        expanded["rank_summary"], on=[*strata, "method"], suffixes=("_original", "_expanded"), validate="one_to_one",
    )
    checkpoints = original["neural_checkpoints"].merge(
        expanded["neural_checkpoints"], on=strata, suffixes=("_original", "_expanded"), validate="one_to_one",
    )
    return {"budget_rank_changes": placements, "budget_checkpoint_changes": checkpoints}


def _training_paths(expanded: pd.DataFrame, diagnostic: pd.DataFrame) -> pd.DataFrame:
    records = []
    for frame, method in ((expanded, "neural_fixed"), (diagnostic, "narrow_long")):
        rows = frame.loc[frame.method.eq(method) & frame.tuning.notna(), [*SCENARIO, "tuning"]]
        for row in rows.itertuples(index=False, name=None):
            *scenario, encoded = row
            tuning = json.loads(encoded)
            training = tuning.get("checkpoint_training_mse", {})
            validation = tuning.get("checkpoint_validation_mse", {})
            for epoch in training.keys() & validation.keys():
                records.append((*scenario, tuning["width"], int(epoch), training[epoch], validation[epoch]))
    curves = pd.DataFrame(records, columns=[*SCENARIO, "width", "epoch", "training", "validation"])
    summary = []
    columns = [
        "stratum", "level", "width", "epoch", "trajectories", "mean_training_mse", "mean_validation_mse",
        "median_training_mse", "median_validation_mse",
    ]
    for stratum, level, rows in _strata(curves):
        for (width, epoch), checkpoint in rows.groupby(["width", "epoch"], sort=True):
            summary.append((
                stratum, level, width, epoch, len(checkpoint), checkpoint.training.mean(), checkpoint.validation.mean(),
                checkpoint.training.median(), checkpoint.validation.median(),
            ))
    return pd.DataFrame(summary, columns=columns)


def compare(original: pd.DataFrame, expanded: pd.DataFrame, diagnostic: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Recompute the replacement study and the 14 preregistered budget contrasts."""
    _assert_reused_inputs(original, expanded, diagnostic)
    scenarios = _scenario_effects(_matched_losses(original, expanded, diagnostic))
    original_tables = analyse(original)
    expanded_tables = analyse(expanded)
    failures = pd.concat([
        frame.loc[~_usable(frame), [*RAW_KEYS, "status", "detail", "test_mse"]].assign(source=name)
        for name, frame in [("original", original), ("expanded", expanded), ("diagnostic", diagnostic)]
    ], ignore_index=True)
    return {
        **expanded_tables, **_movements(original_tables, expanded_tables),
        "budget_scenarios": scenarios, "budget_summary": _summary_effects(scenarios),
        "budget_training_paths": _training_paths(expanded, diagnostic),
        "budget_failures": failures,
    }


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=INPUT_COLUMNS, dtype=SEED_DTYPES, float_precision="round_trip")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("results/raw_losses.csv.gz"))
    parser.add_argument("--expanded", type=Path, default=FOLLOWUP / "raw_losses.csv.gz")
    parser.add_argument("--diagnostic", type=Path, default=FOLLOWUP / "diagnostic_losses.csv.gz")
    parser.add_argument("--output", type=Path, default=FOLLOWUP)
    args = parser.parse_args()
    tables = compare(_read(args.original), _read(args.expanded), _read(args.diagnostic))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
