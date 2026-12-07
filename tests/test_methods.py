import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.interpolate import make_smoothing_spline
from sklearn.ensemble import RandomForestRegressor

from regstudy.methods import (
    FOREST_SETTINGS,
    _knn_prepare,
    _local_prepare,
    bandwidth_grid,
    fit_methods,
    forest_step_predictor,
    knn_grid,
)
from regstudy.spline import _fit_lambda, _reinsch_parameters, _spline_curve


@pytest.mark.parametrize("name, degree", [("linear", 1), ("quadratic", 2), ("cubic", 3)])
def test_ols_recovers_noiseless_polynomial(name, degree):
    x = np.linspace(0.1, 0.9, 50)
    q = np.linspace(0, 1, 501)

    def truth(t):
        return np.polynomial.polynomial.polyval(t - 0.5, [2, -1.5, 3, -6][:degree + 1])

    fit = fit_methods(x, truth(x), cv_seed=10, forest_seed=20, method_names=[name])[name]
    assert_allclose(fit.predict(q), truth(q), rtol=0, atol=2e-14)


def test_isotonic_interpolates_noiseless_monotone_values_and_clips():
    x = np.linspace(0.1, 0.9, 41)
    y = np.floor(10 * x) + x
    fit = fit_methods(x, y, cv_seed=10, forest_seed=20, method_names=["isotonic"])["isotonic"]
    q = np.r_[0.0, x, 1.0]
    assert_array_equal(fit.predict(q), np.r_[y[0], y, y[-1]])


def test_forest_step_lookup_matches_sklearn():
    rng = np.random.default_rng(23)
    x = rng.uniform(size=111)
    y = np.sin(12 * x) + rng.normal(size=len(x))
    model = RandomForestRegressor(random_state=24, **FOREST_SETTINGS).fit(x[:, None], y)
    tree = model.estimators_[0].tree_
    thresholds = tree.threshold[tree.children_left >= 0]
    q = np.r_[0.0, x, thresholds, rng.uniform(size=1_000), 1.0]
    assert_allclose(forest_step_predictor(model)(q), model.predict(q[:, None]), atol=2e-15)


def test_knn_window_matches_direct_distance_search_including_ties():
    x = np.array([0.625, 0.125, 0.875, 0.375])
    y = np.array([-4.0, 2.0, 1.0, 8.0])
    q = np.linspace(0, 1, 33)
    order = np.argsort(x)
    distance_order = np.argsort(np.abs(q[:, None] - x[order]), axis=1, kind="stable")
    prediction = _knn_prepare(x, y)
    for k in range(1, len(x) + 1):
        assert_allclose(prediction(q, k), y[order][distance_order[:, :k]].mean(axis=1))


def test_local_linear_matches_direct_regression_with_adaptive_boundary_windows():
    rng = np.random.default_rng(82)
    x = rng.uniform(0.1, 0.9, size=100)
    y = np.sin(x * 2 * np.pi) + rng.normal(size=len(x))
    q = np.linspace(0, 1, 501)
    predict = _local_prepare(x, y, q)
    for bandwidth in (0.0025, 0.1, 2.0):
        direct = []
        for t in q:
            dx = x - t
            radius = max(bandwidth, np.partition(np.abs(dx), 5)[5])
            active = np.abs(dx) <= radius
            design = np.column_stack([np.ones(active.sum()), dx[active]])
            direct.append(np.linalg.lstsq(design, y[active], rcond=None)[0][0])
        assert_allclose(predict(bandwidth), direct, rtol=0, atol=1e-11)
    linear = _local_prepare(x, 2 - 3 * x, q)(0.0025)
    assert_allclose(linear, 2 - 3 * q, rtol=0, atol=2e-11)


def test_tuning_grids_span_the_preregistered_ranges():
    for n, largest in [(100, 80), (500, 400), (2_000, 1_600)]:
        k = knn_grid(n)
        h = bandwidth_grid(n)
        assert k[0] == 1 and k[-1] == largest
        assert h[0] == 0.5 / n and h[-1] == 2.0
        assert np.all(np.diff(k) > 0) and np.all(np.diff(h) > 0)
        assert_allclose(h[1:-1] / h[:-2], np.sqrt(2))


@pytest.mark.parametrize("lam", [1e-12, 1e-8, 1e-4, 1e-1])
def test_spline_matches_dense_hat_matrix_and_scipy(lam):
    rng = np.random.default_rng(21)
    x = np.sort(rng.uniform(size=36))
    y = np.sin(2 * np.pi * x) + rng.normal(size=len(x))
    h = np.diff(x)
    n = len(x)
    idx = np.arange(n - 2)
    q = np.zeros((n, n - 2))
    q[idx, idx] = 1 / h[:-1]
    q[idx + 2, idx] = 1 / h[1:]
    q[idx + 1, idx] = -(q[idx, idx] + q[idx + 2, idx])
    r = np.diag((h[:-1] + h[1:]) / 3)
    r += np.diag(h[1:-1] / 6, k=-1) + np.diag(h[1:-1] / 6, k=1)
    hat = np.eye(n) - lam * q @ np.linalg.solve(r + lam * (q.T @ q), q.T)

    score, trace, values, curvature = _fit_lambda(y, *_reinsch_parameters(h, y), lam)
    expected = hat @ y
    expected_score = np.mean((y - expected) ** 2) / (1 - np.trace(hat) / n) ** 2
    assert_allclose(values, expected, atol=1e-9)
    assert_allclose(trace, np.trace(hat), atol=1e-9)
    assert_allclose(score, expected_score, atol=1e-9)

    actual = _spline_curve(x, values, curvature)
    scipy_spline = make_smoothing_spline(x, y, lam=lam)
    ref_x = np.linspace(x[0], x[-1], 401)
    assert_allclose(actual(ref_x), scipy_spline(ref_x), rtol=0, atol=1e-8)
    assert_allclose(
        actual(np.array([0.0, 1.0])),
        scipy_spline(x[[0, -1]]) + scipy_spline.derivative()(x[[0, -1]]) * (np.array([0.0, 1.0]) - x[[0, -1]]),
        rtol=0, atol=1e-8,
    )


def test_all_classical_methods_predict_at_domain_edges_and_reproduce_tuning():
    rng = np.random.default_rng(190)
    x = rng.uniform(size=100)
    y = np.sin(2 * np.pi * x) + rng.normal(size=len(x))
    q = np.linspace(0, 1, 1_001)
    fits = fit_methods(x, y, cv_seed=119, forest_seed=200)
    repeated = fit_methods(x, y, cv_seed=119, forest_seed=200)
    for name, fit in fits.items():
        assert fit.status == "ok", (name, fit.detail)
        assert np.isfinite(fit.predict(q)).all()
        assert fit.tuning == repeated[name].tuning
        assert_array_equal(fit.predict(q), repeated[name].predict(q))


def test_spline_failure_does_not_discard_other_fits():
    x = np.array([0.2, 0.2, 0.8])
    fits = fit_methods(x, x, cv_seed=3, forest_seed=4, method_names=["linear", "smoothing_spline"])
    assert fits["linear"].status == "ok"
    assert fits["smoothing_spline"].status == "fit_error"
    assert "distinct x" in fits["smoothing_spline"].detail
