"""Check ranks, regional contrasts, and covariance in shared-draw summaries."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from regstudy.multidim_analysis import METHODS, analyse


def _setting(shape="linear", layout="fixed", d=2, n=100, sigma=0.25, offsets=(0, 0.2, 0.4), shifts=None):
    records = []
    shifts = np.zeros(4) if shifts is None else np.asarray(shifts)
    for rep, shift in enumerate(shifts):
        for method, offset in zip(METHODS, offsets, strict=True):
            common = 3.0 + rep / 2 + offset + shift
            row = {
                "shape": shape, "layout": layout, "d": d, "n": n, "sigma": sigma,
                "repetition": rep, "method": method, "test_mse": common,
                "train_seed": 2**63 + 4 * n + rep, "test_seed": 2**63 + 5 * n + rep,
                "model_seed": 2**63 + rep, "status": "ok", "detail": "",
                "tuning": json.dumps({"edf": 90, "basis_limit": 100}) if method == "smoothing_spline" else '{}',
            }
            if layout == "fixed":
                row.update(left_mse=np.nan, right_mse=np.nan, boundary_mse=np.nan, left_n=np.nan, right_n=np.nan, boundary_n=np.nan)
            else:
                row.update(left_mse=common, right_mse=common + 1.0, boundary_mse=common + 2.0,
                           left_n=4, right_n=5, boundary_n=1)
            records.append(row)
    return pd.DataFrame(records)


def _row(tables, name, contrast, metric="total", a="smoothing_spline", b="", **other):
    data = tables[name]
    field_values = {"contrast": contrast, "metric": metric, "method_a": a, "method_b": b, **other}
    for field, value in field_values.items():
        data = data.loc[data[field].eq(value)]
    assert len(data) == 1
    return data.iloc[0]


def test_primary_intervals_are_paired_bonferroni_and_unresolved_ranks_are_preserved():
    raw = _setting(offsets=(0, 0.02, 2.0))
    forest = raw.method.eq("random_forest")
    differences = np.array([-0.2, 0.16, -0.2, 0.16])
    raw.loc[forest, "test_mse"] = raw.loc[raw.method.eq("smoothing_spline"), "test_mse"].to_numpy() - differences
    tables = analyse(raw)
    first_pair = tables["pairwise"].iloc[0]
    se = differences.std(ddof=1) / np.sqrt(len(differences))
    assert first_pair.ci_high == pytest.approx(differences.mean() + t.isf(0.05 / 6, 3) * se)
    assert tables["scenario_outcomes"].iloc[0].winner == "NO CLEAR WINNER"
    ranks = tables["rankings"].set_index("method")
    assert ranks.loc["smoothing_spline", ["rank_low", "rank_high"]].tolist() == [1, 2]
    assert ranks.loc["neural_fixed", "clear_rank"] == 3


def test_aggregate_uses_the_variance_of_shared_repetition_blocks():
    shared = np.array([-1, 1, -1, 1])
    another = np.array([-0.4, 0.4, -0.4, 0.4])
    raw = pd.concat([
        _setting(shape="linear", d=2, n=100), _setting(shape="blocks", d=2, n=100),
        _setting(shape="linear", d=3, n=100, shifts=shared + 2),
        _setting(shape="blocks", d=3, n=100, shifts=shared + 4),
        _setting(shape="linear", d=2, n=500), _setting(shape="blocks", d=2, n=500),
        _setting(shape="linear", d=3, n=500, shifts=another + 6),
        _setting(shape="blocks", d=3, n=500, shifts=another + 8),
    ], ignore_index=True)
    tables = analyse(raw)
    aggregate = _row(tables, "contrast_summary", "padding_fixed_2_to_3", stratum="overall", level="All")
    block_terms = np.array([shared.var(ddof=1), another.var(ddof=1)]) / (4 * 4)
    expected_df = block_terms.sum()**2 / ((block_terms**2 / 3).sum())
    assert aggregate.settings == 4
    assert aggregate.paired_block_repetitions == 8
    assert aggregate.mean_difference == pytest.approx(5)
    assert aggregate.mcse == pytest.approx(np.sqrt(block_terms.sum()))
    assert aggregate.degrees_of_freedom == pytest.approx(expected_df)
    assert aggregate.ci_high == pytest.approx(5 + t.isf(0.025, expected_df) * aggregate.mcse)


def test_switching_costs_include_weighted_interior_and_direct_boundary_increment():
    stable = _setting(layout="stable", d=3)
    switching = _setting(layout="switching", d=3, offsets=(1.0, 3.2, 0.4))
    switching.loc[switching.method.eq("smoothing_spline"), "boundary_mse"] += 2.0
    tables = analyse(pd.concat([stable, switching], ignore_index=True))
    name = "switching_vs_stable_d3"
    contrast = _row(tables, "contrast_settings", name, metric="boundary_minus_interior")
    assert contrast.mean_difference == pytest.approx(2)
    assert np.isnan(contrast.percent_change)
    paired_cost = _row(tables, "contrast_settings", name, b="random_forest")
    assert paired_cost.mean_difference == pytest.approx(-2)
    regional = tables["regional_performance"].query(
        "layout == 'stable' and method == 'smoothing_spline' and region == 'pooled_interior'"
    ).iloc[0]
    assert regional.mean_test_share == pytest.approx(0.9)
    assert regional.mean_mse == pytest.approx(3.75 + 5 / 9)
    assert tables["spline_diagnostics"].iloc[0].near_basis_fraction == 1


def test_variant_labels_and_incomplete_support_remain_visible():
    frames = [
        _setting(shape="sigmoid", layout=layout, d=d)
        for layout, d in [("stable", 2), ("switching", 2), ("stable_two", 5), ("switching_two", 5)]
    ]
    failed = frames[-1].method.eq("neural_fixed") & frames[-1].repetition.eq(0)
    frames[-1].loc[failed, ["status", "detail"]] = ["predict_error", "test failure"]
    frames[-1].loc[frames[-1].method.eq("smoothing_spline"), "test_mse"] += 10
    tables = analyse(pd.concat(frames, ignore_index=True))
    two = _row(tables, "contrast_settings", "switching_two_vs_stable_two_d5", a="neural_fixed")
    two_cross = _row(tables, "contrast_settings", "switching_two_vs_stable_two_d5", b="neural_fixed")
    d2 = _row(tables, "contrast_settings", "switching_vs_stable_d2")
    assert two.paired == two_cross.paired == 3
    assert d2.paired == 4
    assert len(tables["failures"]) == 1
    assert len(tables["extreme_losses"]) == 4


def test_rejects_inconsistent_shared_data_seed_even_at_uint64_precision():
    earlier = _setting(d=2)
    later = _setting(d=3)
    later.loc[later.repetition.eq(0), "test_seed"] += np.uint64(1)
    with pytest.raises(ValueError, match="seeds vary"):
        analyse(pd.concat([earlier, later], ignore_index=True))
