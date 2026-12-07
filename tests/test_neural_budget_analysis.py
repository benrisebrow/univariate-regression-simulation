"""Numerical and support checks for the matched neural budget comparisons."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from regstudy.neural_budget_analysis import compare
from regstudy.types import METHODS


def _frames(samples=8, function="example", slope=0.0, offset=0.0):
    original = []
    expanded = []
    diagnostic = []
    losses = {method: index + 3.0 for index, method in enumerate(METHODS)}
    losses.update(neural_early=7.5, neural_fixed=8.0)
    for repetition in range(samples):
        shared = 50.0 + 3 * repetition
        common = {
            "function": function, "family": "Smooth", "n": 100, "sigma": 0.25,
            "repetition": repetition, "status": "ok", "detail": "", "region_mse": "{}", "tuning": "{}",
            "train_seed": 2**63 + 7 + repetition, "test_seed": 2**63 + 14 + repetition,
            "cv_seed": 26 + repetition, "forest_seed": 100 + repetition, "neural_seed": 2**63 + 480 + repetition,
        }
        for method, loss in losses.items():
            row = {**common, "method": method, "test_mse": shared + loss}
            original.append(row)
            replacement = {"neural_early": 1, "neural_fixed": 2 + slope * repetition + offset}
            expanded.append({**row, "test_mse": shared + replacement.get(method, loss)})
        for method, loss in {"wide_short": 5, "narrow_long": 4}.items():
            diagnostic.append({**common, "method": method, "test_mse": shared + loss})
    return tuple(pd.DataFrame(rows) for rows in (original, expanded, diagnostic))


def test_factorial_effect_and_scenario_interval_are_paired_and_adjusted():
    tables = compare(*_frames(slope=0.2))
    scenarios = tables["budget_scenarios"].set_index("contrast")
    assert len(scenarios) == 14
    interaction = scenarios.loc["width_budget_interaction"]
    expected = 1 + 0.2 * np.arange(8)
    expected_mcse = expected.std(ddof=1) / np.sqrt(8)
    assert interaction.mean_difference == pytest.approx(expected.mean())
    assert interaction.mcse == pytest.approx(expected_mcse)
    assert interaction.ci_high == pytest.approx(expected.mean() + t.isf(0.05 / 28, 7) * expected_mcse)
    assert interaction.decision == "positive"
    assert np.isnan(interaction.percent_change)
    assert scenarios.loc["narrow_long_vs_narrow_short", "percent_change"] == pytest.approx(-400 / 68.5)
    assert len(tables["pairwise"]) == 45
    assert tables["scenario_outcomes"].iloc[0].winner == "neural_early"


def test_contrasts_keep_their_own_complete_cases_and_record_failed_rows():
    original, expanded, diagnostic = _frames()
    failed = expanded.method.eq("neural_fixed") & expanded.repetition.eq(0)
    expanded.loc[failed, ["status", "detail", "test_mse"]] = ["fit_error", "failed to train", np.nan]
    tables = compare(original, expanded, diagnostic)
    scenarios = tables["budget_scenarios"].set_index("contrast")
    assert scenarios.loc["wide_long_vs_wide_short", "paired"] == 7
    assert scenarios.loc["narrow_long_vs_narrow_short", "paired"] == 8
    assert scenarios.loc["width_budget_interaction", "paired"] == 7
    assert tables["budget_failures"].iloc[0].source == "expanded"


def test_summary_uses_equal_scenario_weights_and_satterthwaite_uncertainty():
    groups = [_frames(samples=8, function="short", slope=0.2), _frames(samples=12, function="long", slope=0.5)]
    tables = compare(*(pd.concat(position) for position in zip(*groups, strict=True)))
    contrast = "wide_long_vs_narrow_short"
    scenarios = tables["budget_scenarios"].query("contrast == @contrast")
    summary = tables["budget_summary"].query("stratum == 'overall' and contrast == @contrast").iloc[0]
    variance = scenarios.mcse.to_numpy()**2 / 4
    df = variance.sum()**2 / np.sum(variance**2 / (scenarios.paired.to_numpy() - 1))
    assert summary.mean_difference == pytest.approx(scenarios.mean_difference.mean())
    assert summary.degrees_of_freedom == pytest.approx(df)
    assert summary.ci_low == pytest.approx(summary.mean_difference - t.isf(0.025, df) * np.sqrt(variance.sum()))
    assert summary.percent_change == pytest.approx(100 * summary.mean_difference / scenarios.mean_reference_mse.mean())


def test_strictly_verifies_shared_seed_keys_and_all_original_classical_rows():
    original, expanded, diagnostic = _frames()
    mismatched = diagnostic.copy()
    mismatched.loc[mismatched.repetition.eq(0), "train_seed"] += np.uint64(1)
    with pytest.raises(ValueError, match="identical datasets and seed identifiers"):
        compare(original, expanded, mismatched)
    expanded.loc[expanded.method.eq("linear"), "test_mse"] += 0.01
    with pytest.raises(ValueError, match="changed one or more original classical"):
        compare(original, expanded, diagnostic)


def test_training_paths_count_one_trajectory_per_width_and_dataset():
    original, expanded, diagnostic = _frames()
    for frame, method, width in ((expanded, "neural_fixed", 128), (diagnostic, "narrow_long", 24)):
        frame.loc[frame.method.eq(method), "tuning"] = json.dumps({
            "width": width,
            "checkpoint_training_mse": {"160": 0.5, "400": 0.4, "800": 0.36, "1600": 0.35},
            "checkpoint_validation_mse": {"160": 0.6, "400": 0.53, "800": 0.50, "1600": 0.51},
        })
    tables = compare(original, expanded, diagnostic)
    paths = tables["budget_training_paths"].query("stratum == 'overall'")
    assert len(paths) == 8
    assert set(paths.width) == {24, 128}
    assert set(paths.epoch) == {160, 400, 800, 1600}
    assert paths.trajectories.eq(8).all()
    assert paths.query("epoch == 800").mean_validation_mse.eq(0.5).all()
