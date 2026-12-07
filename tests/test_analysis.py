"""Checks for paired inference, placement uncertainty, and reporting weights."""

import csv
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from regstudy.analysis import METHODS, analyse, rebuild
from regstudy.spline import SPLINE_LAMBDAS


def _scenario(function="example", family="Smooth", n=100, sigma=1.0, samples=8):
    rows = []
    for repetition in range(samples):
        shared = 100 + 25 * repetition
        for offset, method in enumerate(METHODS):
            rows.append({
                "function": function, "family": family, "n": n, "sigma": sigma,
                "repetition": repetition, "method": method, "test_mse": shared + offset,
                "status": "ok", "detail": "", "region_mse": "{}", "tuning": "{}",
                "train_seed": 18_446_744_073_709_551_610 + repetition % 5,
                "test_seed": 1_020_539_123_456_789_010 + repetition,
                "cv_seed": 4_294_967_290 + repetition % 5,
                "forest_seed": 4_214_967_290 + repetition,
                "neural_seed": 19_902_000_098_765_410 + repetition,
            })
    return pd.DataFrame(rows)


def test_pairing_resolves_order_despite_large_common_repetition_noise():
    tables = analyse(_scenario())
    pairs = tables["pairwise"]
    ranks = tables["rankings"].set_index("method")
    assert len(pairs) == 45
    assert pairs.iloc[0].mean_difference == -1
    assert pairs.iloc[0].ci_high == pairs.iloc[0].ci_low == -1
    assert ranks.clear_rank.tolist() == list(range(1, 11))
    assert ranks.loc["linear", "clear_winner"]
    assert "mean" in set(tables["performance"].method)
    assert "mean" not in ranks.index
    assert tables["representative_fits"].iloc[0].repetition == 3
    assert tables["neural_scenarios"].iloc[0].clear_preference == "neural_early"


def test_pairwise_interval_uses_bonferroni_and_keeps_best_pair_unresolved():
    data = _scenario(samples=8)
    quadratic_rows = data.method == "quadratic"
    difference = np.tile([-0.4, 0.38], 4)
    linear_losses = data.loc[data.method == "linear", "test_mse"].to_numpy()
    data["test_mse"] = data.test_mse.astype(float)
    data.loc[quadratic_rows, "test_mse"] = linear_losses - difference
    tables = analyse(data)
    comparison = tables["pairwise"].iloc[0]
    mcse = difference.std(ddof=1) / np.sqrt(len(difference))
    expected_upper = difference.mean() + t.isf(0.05 / (2 * 45), 7) * mcse
    assert comparison.ci_high == pytest.approx(expected_upper)
    ranks = tables["rankings"].set_index("method")
    assert ranks.loc["linear", "numerical_rank"] == 1
    assert ranks.loc["linear", "rank_low"] == 1
    assert ranks.loc["linear", "rank_high"] == 2
    assert pd.isna(ranks.loc["linear", "clear_rank"])
    assert pd.isna(ranks.loc["quadratic", "clear_rank"])
    assert ranks.loc["cubic", "clear_rank"] == 3
    assert not ranks.clear_winner.any()
    assert not tables["representative_fits"].iloc[0].clear_winner
    assert tables["scenario_outcomes"].iloc[0].winner == "NO CLEAR WINNER"


def test_failures_are_auditable_and_common_support_differs_from_neural_pair_support():
    data = _scenario(samples=5)
    failed = (data.method == "knn") & (data.repetition == 4)
    data.loc[failed, ["status", "detail"]] = ["fit_error", "arithmetic error"]
    data.loc[failed, "test_mse"] = np.nan
    tables = analyse(data)
    performance = tables["performance"].set_index("method")
    assert performance.loc["linear", "successful"] == 5
    assert performance.loc["linear", "paired_repetitions"] == 4
    assert performance.loc["knn", "failed"] == 1
    assert tables["pairwise"].paired.eq(4).all()
    assert tables["representative_fits"].iloc[0].repetition == 1
    assert tables["failures"].iloc[0].detail == "arithmetic error"
    assert tables["neural_scenarios"].iloc[0].paired == 5
    assert tables["neural_scenarios"].iloc[0].primary_paired == 4


def test_family_balance_equal_weights_families_and_neural_effect_equal_weights_scenarios():
    cases = [
        _scenario("a", "Smooth", n=100, samples=8),
        _scenario("b", "Smooth", n=500, samples=8),
        _scenario("c", "Rough", n=100, samples=10),
    ]
    last_linear = cases[-1].method == "linear"
    last_fixed = cases[-1].method == "neural_fixed"
    cases[-1].loc[last_linear, "test_mse"] += 5
    cases[-1].loc[last_fixed, "test_mse"] += 6
    tables = analyse(pd.concat(cases))
    balanced = tables["family_balanced"].set_index("method")
    assert balanced.loc["linear", "clear_first_rate"] == 0.5
    assert balanced.loc["linear", "mean_excess_mse"] == 2
    overall = tables["neural_stopping"].query("stratum == 'overall'").iloc[0]
    assert overall.mean_difference == pytest.approx((-1 - 1 - 7) / 3)
    assert overall.ci_high == pytest.approx(overall.mean_difference)


def test_regional_losses_and_duplicate_keys():
    data = _scenario()
    data["region_mse"] = '{"rough":5.0,"smooth":1.0}'
    regional = analyse(data)["regional_performance"]
    assert set(regional.region) == {"rough", "smooth"}
    assert regional.query("region == 'rough'").mean_mse.eq(5).all()
    with pytest.raises(ValueError, match="duplicate"):
        analyse(pd.concat([data, data.iloc[:1]]))


def test_checkpoint_summary_counts_each_shared_trajectory_once():
    data = _scenario()
    for repetition in range(8):
        neural = data.method.isin(["neural_early", "neural_fixed"])
        data.loc[neural & data.repetition.eq(repetition), "tuning"] = json.dumps({
            "early_epoch": 40 if repetition < 5 else 160,
            "fixed_epoch": 160, "patience_trigger_epoch": 60 if repetition < 5 else None,
            "early_training_mse": 0.55, "fixed_training_mse": 0.50,
            "early_validation_mse": 0.65, "fixed_validation_mse": 0.70,
        })
    overall = analyse(data)["neural_checkpoints"].query("stratum == 'overall'").iloc[0]
    assert overall.trajectories == 8
    assert overall.patience_triggers == 5
    assert overall.same_checkpoint == 3
    assert overall.median_early_epoch == 40
    assert overall.mean_training_difference == pytest.approx(0.05)
    assert overall.mean_validation_difference == pytest.approx(-0.05)


def test_representative_seed_identifiers_round_trip_as_unsigned_integers(tmp_path):
    source = tmp_path / "raw_losses.csv.gz"
    raw = _scenario()
    raw.to_csv(source, index=False)
    rebuild(source, tmp_path)
    with (tmp_path / "representative_fits.csv").open(newline="") as handle:
        chosen = next(csv.DictReader(handle))
    original = raw.loc[raw.repetition.eq(3) & raw.method.eq("linear")].iloc[0]
    fields = ["train_seed", "test_seed", "cv_seed", "forest_seed", "neural_seed"]
    for field in fields:
        assert chosen[field] == str(original[field])


def test_tuning_table_counts_cv_and_spline_boundary_choices():
    data = _scenario(samples=4)
    cv_middle = {"grid_index": 1, "grid_size": 3}
    cv_choices = [{"grid_index": 0, "grid_size": 3}, {"grid_index": 2, "grid_size": 3}, cv_middle, cv_middle]
    spline_choices = [{"lambda": value} for value in [SPLINE_LAMBDAS[0], SPLINE_LAMBDAS[-1], "linear_limit", 0.01]]
    data.loc[data.method.eq("knn"), "tuning"] = [json.dumps(choice) for choice in cv_choices]
    data.loc[data.method.eq("smoothing_spline"), "tuning"] = [json.dumps(choice) for choice in spline_choices]
    tuning = analyse(data)["tuning_boundaries"].query("stratum == 'overall'").set_index("method")
    assert tuning.loc["knn", ["lower_count", "upper_count", "linear_limit_count"]].tolist() == [1, 1, 0]
    assert tuning.loc["smoothing_spline", ["lower_fraction", "upper_fraction", "linear_limit_fraction"]].tolist() == [0.25, 0.25, 0.25]
