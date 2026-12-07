"""Check rotation contrasts, paired support, and shared-block uncertainty."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from regstudy.oblique_analysis import METHODS, analyse


def _fixture(shape="kink", d=2, *, shifts=None, radial=False):
    shifts = {} if shifts is None else shifts
    orientations = ("aligned",) if radial else ("aligned", "oblique")
    rows = []
    for repetition in range(4):
        for orientation in orientations:
            for index, method in enumerate(METHODS):
                delta = shifts.get(method, np.zeros(4))[repetition] if orientation == "oblique" else 0
                rows.append({
                    "shape": shape, "orientation": orientation, "d": d, "n": 500, "sigma": 0.25,
                    "repetition": repetition, "method": method, "test_mse": 3 + 0.5 * repetition + 0.25 * index + delta,
                    "train_seed": 2**63 + 40 * d + repetition, "test_seed": 2**63 + 200 * d + repetition,
                    "model_seed": 2**63 + 100 * d + 4 * repetition + index, "status": "ok", "detail": "",
                    "tuning": json.dumps({"edf": 90, "basis_limit": 100}) if index == 0 else "{}",
                })
    return pd.DataFrame(rows)


def _select(table, **fields):
    for field, value in fields.items():
        table = table.loc[table[field].eq(value)]
    assert len(table) == 1
    return table.iloc[0]


def test_rotation_sensitivity_and_head_to_head_are_paired_with_correct_sign():
    forest = np.array([2.2, 1.8, 2.2, 1.8])
    neural = np.full(4, 0.1)
    tables = analyse(_fixture(shifts={"random_forest": forest, "neural_fixed": neural}))
    effects = tables["rotation_settings"]
    rf = _select(effects, method_a="random_forest", method_b="")
    difference = _select(effects, method_a="random_forest", method_b="neural_fixed")
    assert rf.mean_difference == pytest.approx(2)
    assert difference.mean_difference == pytest.approx(1.9)
    assert rf.ci_high == pytest.approx(2 + t.isf(0.025, 3) * forest.std(ddof=1) / 2)
    head = tables["head_to_head_settings"]
    assert _select(head, orientation="aligned", method_b="random_forest").supported_decision == "competitor"
    oblique = _select(head, orientation="oblique", method_b="random_forest")
    assert oblique.supported_decision == "neural"
    assert oblique.mean_difference == pytest.approx(-1.65)
    assert oblique.simultaneous_ci_high == pytest.approx(-1.65 + t.isf(0.05 / 6, 3) * forest.std(ddof=1) / 2)


def test_rotation_summary_combines_covariance_across_shapes_and_independence_across_dimensions():
    a = np.array([-1.0, 1.0, -1.0, 1.0])
    b = np.array([-0.4, 0.4, -0.4, 0.4])
    parts = [
        _fixture(shape=shape, d=d, shifts={"random_forest": shift + mean})
        for shape, d, shift, mean in [("kink", 2, a, 2), ("wave", 2, a, 4), ("kink", 3, b, 6), ("wave", 3, b, 8)]
    ]
    tables = analyse(pd.concat(parts, ignore_index=True))
    row = _select(tables["rotation_summary"], stratum="overall", method_a="random_forest", method_b="")
    variance = np.array([a.var(ddof=1), b.var(ddof=1)]) / 16
    degrees = variance.sum()**2 / ((variance**2 / 3).sum())
    assert row.settings == 4
    assert row.paired_block_repetitions == 8
    assert row.mean_difference == pytest.approx(5)
    assert row.mcse == pytest.approx(np.sqrt(variance.sum()))
    assert row.degrees_of_freedom == pytest.approx(degrees)


def test_failures_change_common_support_and_spline_diagnostics_check_its_own_pairs():
    raw = _fixture(shifts={"smoothing_spline": np.array([1e-5, 0., 0., 0.])})
    failed = raw.method.eq("random_forest") & raw.orientation.eq("aligned") & raw.repetition.eq(0)
    raw.loc[failed, ["status", "detail", "test_mse"]] = ["fit_error", "failed to fit", np.nan]
    tables = analyse(raw)
    assert tables["rotation_settings"].paired.eq(3).all()
    assert tables["head_to_head_settings"].query("orientation == 'aligned'").paired.eq(3).all()
    assert tables["head_to_head_settings"].query("orientation == 'oblique'").paired.eq(4).all()
    equiv = _select(tables["spline_equivalence"], stratum="overall")
    assert equiv.paired == 4
    assert equiv.above_tolerance == 1
    assert equiv.max_abs_mse_difference == pytest.approx(1e-5)
    assert tables["spline_equivalence_exceptions"].iloc[0].repetition == 0
    assert len(tables["failures"]) == 1


def test_rotation_excludes_control_and_head_to_head_provides_ridges_only_summary():
    control = _fixture("radial_quadratic", radial=True)
    raw = pd.concat([_fixture(), control], ignore_index=True)
    tables = analyse(raw)
    assert set(tables["rotation_settings"]["shape"]) == {"kink"}
    summary = tables["head_to_head_summary"]
    filters = {"orientation": "aligned", "method_b": "smoothing_spline"}
    assert _select(summary, stratum="overall", **filters).settings == 2
    assert _select(summary, stratum="ridge_overall", **filters).settings == 1
    assert _select(summary, stratum="shape", level="radial_quadratic", **filters).settings == 1
    assert analyse(control)["rotation_settings"].empty


def test_validates_exact_shared_draw_ids_and_model_seeds():
    raw = _fixture()
    region = raw.orientation.eq("oblique") & raw.repetition.eq(0)
    different_train = raw.copy()
    different_train.loc[region, "train_seed"] += np.uint64(1)
    with pytest.raises(ValueError, match="Training and test seeds vary"):
        analyse(different_train)
    raw.loc[region, "model_seed"] += np.uint64(1)
    with pytest.raises(ValueError, match="method's seed varies"):
        analyse(raw)
