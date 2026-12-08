"""Verify practical decisions and nested dimension-level paired inference."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from regstudy.regime_analysis import METHODS, analyse


def _setting(shape="smooth_transition", orientation="aligned", d=5, n=2000, sigma=0.25, effects=None):
    effects = {} if effects is None else effects
    rows = []
    for repetition in range(4):
        for index, method in enumerate(METHODS):
            change = np.broadcast_to(effects.get(method, 0.0), (4,))[repetition]
            loss = 3 + 0.1 * repetition + 0.10 * index + change
            rows.append({
                "shape": shape, "orientation": orientation, "d": d, "n": n, "sigma": sigma,
                "repetition": repetition, "method": method, "test_mse": loss, "signal_mse": loss - 1.0,
                "train_seed": 2**63 + d * 200 + repetition, "test_seed": 2**63 + d * 500 + repetition,
                "model_seed": 2**63 + (d + n) * 100 + 4 * repetition + index,
                "status": "ok", "detail": "", "tuning": json.dumps({"edf": 10, "basis_limit": 36}) if index == 0 else "{}",
            })
    return pd.DataFrame(rows)


def _sentinel(raw):
    neural = raw.loc[raw.method.eq("neural_fixed")].iloc[:4]
    return neural.assign(method="neural_full", test_mse=neural.test_mse - 0.05, signal_mse=neural.signal_mse - 0.05)


def _select(rows, **keys):
    for key, value in keys.items():
        rows = rows.loc[rows[key].eq(value)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_near_best_is_descriptive_and_practical_win_requires_both_intervals():
    aligned = _setting(effects={"random_forest": -0.09})  # 0.01 behind the spline
    partial = _setting(orientation="partial", effects={"random_forest": -0.075})  # 0.025 behind it
    raw = pd.concat([aligned, partial], ignore_index=True)
    tables = analyse(raw, _sentinel(raw))
    outcomes = tables["scenario_outcomes"]
    assert _select(outcomes, orientation="aligned").winner == "smoothing_spline"
    assert _select(outcomes, orientation="aligned").practical_winner == "NO PRACTICAL WINNER"
    assert _select(outcomes, orientation="partial").practical_winner == "smoothing_spline"
    rankings = tables["rankings"]
    assert _select(rankings, orientation="aligned", method="random_forest").near_best
    assert not _select(rankings, orientation="partial", method="random_forest").near_best
    overall = _select(tables["rank_summary"], stratum="overall", method="smoothing_spline")
    assert overall.clear_first == 2 and overall.practical_first == 1 and overall.near_best == 2


def test_aggregate_preserves_dependence_across_n_sigma_and_independence_across_d():
    a = np.array([-0.3, 0.3, -0.3, 0.3])
    b = np.array([-0.8, 0.8, -0.8, 0.8])
    frames = []
    for d, noise, mean in [(2, a, 1.0), (5, b, 1.5)]:
        for n, sigma in [(500, 1.0), (2000, 0.25)]:
            frames.append(_setting(d=d, n=n, sigma=sigma))
            frames.append(_setting(d=d, n=n, sigma=sigma, orientation="partial", effects={"random_forest": mean + noise}))
    raw = pd.concat(frames, ignore_index=True)
    tables = analyse(raw, _sentinel(raw))
    row = _select(tables["contrast_summary"], contrast="rotation_partial_aligned", metric="test_mse",
                  method_a="random_forest", method_b="", stratum="overall")
    variance_terms = np.array([a.var(ddof=1), b.var(ddof=1)]) / 16
    df = variance_terms.sum()**2 / np.sum(variance_terms**2 / 3)
    assert row.settings == 4 and row.blocks == 2 and row.paired_block_repetitions == 8
    assert row.mean_difference == pytest.approx(1.25)
    assert row.mcse == pytest.approx(np.sqrt(variance_terms.sum()))
    assert row.ci_high == pytest.approx(1.25 + t.isf(0.025, df) * row.mcse)


def test_rotation_sharpness_and_sample_size_differences_share_all_constituent_methods():
    raw = pd.concat([
        _setting(), _setting(n=500, effects={"neural_fixed": 0.30}),
        _setting(orientation="oblique", effects={"random_forest": 0.15}),
        _setting(shape="sharp_transition", effects={"neural_fixed": 0.05}),
        _setting(shape="sharp_transition", orientation="oblique", effects={"neural_fixed": 0.15}),
    ], ignore_index=True)
    failed = raw.orientation.eq("oblique") & raw.method.eq("random_forest") & raw.repetition.eq(0)
    raw.loc[failed, ["status", "test_mse", "signal_mse"]] = ["fit_error", np.nan, np.nan]
    tables = analyse(raw, _sentinel(raw))
    effects = tables["contrast_settings"]
    neural_sharp = _select(effects, contrast="sharp_minus_smooth", orientation="oblique", metric="test_mse",
                           method_a="neural_fixed", method_b="")
    assert neural_sharp.paired == 3
    assert neural_sharp.mean_difference == pytest.approx(0.15)
    rf_minus_nn = _select(effects, contrast="rotation_oblique_aligned", shape="smooth_transition", metric="signal_mse",
                          method_a="random_forest", method_b="neural_fixed")
    assert rf_minus_nn.paired == 3
    assert rf_minus_nn.mean_difference == pytest.approx(0.15)
    full_size = _select(effects, contrast="n2000_minus_n500", metric="test_mse", method_a="neural_fixed", method_b="")
    assert full_size.n == 2000
    assert full_size.mean_difference == pytest.approx(-0.30)
    assert len(tables["failures"]) == 2


def test_sensitivity_uses_the_original_network_seed_and_does_not_change_primary_ranks():
    raw = _setting()
    diagnostic = _sentinel(raw)
    tables = analyse(raw, diagnostic)
    pooled = _select(tables["sensitivity_summary"], contrast="full_minus_80_percent", metric="signal_mse",
                     family="all", stratum="overall")
    assert pooled.mean_difference == pytest.approx(-0.05)
    assert pooled.paired_block_repetitions == 4
    assert set(tables["rankings"].method) == set(METHODS)
    diagnostic["model_seed"] += np.uint64(1)
    with pytest.raises(ValueError, match="primary network's settings, repetitions, and seeds"):
        analyse(raw, diagnostic)


def test_spline_diagnostics_check_both_losses_and_keep_exact_seed_keys():
    aligned = _setting()
    partial = _setting(orientation="partial")
    row = partial.method.eq("smoothing_spline") & partial.repetition.eq(0)
    partial.loc[row, "signal_mse"] += 1e-6
    raw = pd.concat([aligned, partial], ignore_index=True)
    tables = analyse(raw, _sentinel(raw))
    equity = tables["spline_equivalence"]
    assert _select(equity, stratum="overall", orientation="partial", metric="test_mse").above_tolerance == 0
    assert _select(equity, stratum="overall", orientation="partial", metric="signal_mse").above_tolerance == 1
    assert tables["spline_equivalence_exceptions"].iloc[0].train_seed == aligned.iloc[0].train_seed


def test_rejects_inexact_data_seed_in_a_nested_size_and_noise_block():
    first = _setting()
    other = _setting(n=500, sigma=1.0)
    other.loc[other.repetition.eq(1), "test_seed"] += np.uint64(1)
    raw = pd.concat([first, other], ignore_index=True)
    with pytest.raises(ValueError, match="seeds vary inside a shared dimension repetition"):
        analyse(raw, _sentinel(first))
