from itertools import combinations_with_replacement

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import cdist

from regstudy.multidim_spline import fit_thin_plate, prepare_thin_plate


def _reference_polynomial(x):
    x = 2 * x - 1
    powers = [np.ones(len(x)), *x.T]
    if x.shape[1] == 5:
        powers.extend(x[:, i] * x[:, j] for i, j in combinations_with_replacement(range(5), 2))
    return np.column_stack(powers)


def _reference_kernel(x, centres):
    r = cdist(x, centres)
    if x.shape[1] != 2:
        return -r
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r > 0, r**2 * np.log(r), 0.0)


def _reference_centres(x, k):
    distance = cdist(x, x, metric="sqeuclidean")
    indices = [int(np.argmin(np.linalg.norm(x - 0.5, axis=1)))]
    for _ in range(k - 1):
        indices.append(int(np.argmax(distance[:, indices].min(axis=1))))
    return x[indices]


@pytest.mark.parametrize(("d", "k"), [(2, 36), (3, 48), (5, 72)])
def test_thin_plate_matches_direct_penalized_hat_matrix(d, k):
    rng = np.random.default_rng(897 + d)
    x = rng.uniform(size=(90, d))
    y = np.cos(4.5 * x[:, 0] * x[:, 1]) + np.sin(5 * x[:, -1]) + rng.normal(0, 0.15, size=len(x))
    query = rng.uniform(size=(57, d))
    centres = _reference_centres(x, k)
    polynomial = _reference_polynomial(x)
    q = polynomial.shape[1]
    orthogonal, _ = np.linalg.qr(_reference_polynomial(centres), mode="complete")
    side = orthogonal[:, q:]
    radial = _reference_kernel(x, centres) @ side
    design = np.column_stack((polynomial, radial))
    penalty = np.zeros((k, k))
    penalty[q:, q:] = side.T @ _reference_kernel(centres, centres) @ side
    residual_radial = radial - polynomial @ np.linalg.lstsq(polynomial, radial, rcond=None)[0]
    root = np.linalg.cholesky(penalty[q:, q:])
    scale = np.linalg.svd(np.linalg.solve(root, residual_radial.T), compute_uv=False)[0] ** 2
    ratios = np.r_[0.0, 10 ** np.linspace(-12, 4, 33), np.inf]
    reference = []
    for ratio in ratios:
        if np.isinf(ratio):
            lin = np.linalg.pinv(polynomial)
            hat = polynomial @ lin
            coefficients = np.r_[lin @ y, np.zeros(k - q)]
        else:
            map_to_coefficients = np.linalg.solve(design.T @ design + (ratio * scale) * penalty, design.T)
            hat = design @ map_to_coefficients
            coefficients = map_to_coefficients @ y
        edf = np.trace(hat)
        score = np.mean((y - hat @ y) ** 2) / (1 - edf / len(y)) ** 2
        reference.append((score, edf, coefficients))
    best = len(reference) - 1 - np.argmin([row[0] for row in reference][::-1])
    score, edf, coefficients = reference[best]
    query_design = np.column_stack((_reference_polynomial(query), _reference_kernel(query, centres) @ side))

    prepared = prepare_thin_plate(x)
    fit = prepared.fit(y)
    assert_array_equal(prepared.centres, centres)
    assert fit.tuning["basis_limit"] == k
    assert fit.tuning["lambda_ratio"] == ratios[best]
    assert_allclose(fit.tuning["edf"], edf, atol=1e-9)
    assert_allclose(fit.tuning["gcv"], score, atol=1e-9)
    assert_allclose(fit.predict(query), query_design @ coefficients, rtol=0, atol=2e-9)


@pytest.mark.parametrize("d", [2, 3, 5])
def test_unpenalized_polynomial_null_space(d):
    rng = np.random.default_rng(189)
    x = rng.uniform(size=(100, d))
    query = rng.uniform(size=(120, d))
    q = len(_reference_polynomial(x)[0])
    weights = rng.normal(size=q)
    fit = fit_thin_plate(x, _reference_polynomial(x) @ weights)
    assert_allclose(fit.predict(query), _reference_polynomial(query) @ weights, rtol=0, atol=1e-11)
    assert q <= fit.tuning["edf"] <= fit.tuning["basis_limit"]


def test_prepared_queries_reuse_training_decomposition_without_affecting_fitting():
    rng = np.random.default_rng(817)
    x = rng.uniform(size=(110, 3))
    y_cases = [np.sin(10 * x[:, 0]), (x[:, 1] - x[:, 2]) ** 2]
    query = rng.uniform(size=(150, 3))
    first = prepare_thin_plate(x)
    cached = first.prepare_queries(query)
    second = prepare_thin_plate(x)
    for y in y_cases:
        fit = first.fit(y)
        direct = second.fit(y)
        assert fit.tuning == direct.tuning
        assert_array_equal(fit.predict(query), direct.predict(query))
        assert_allclose(fit.predict(cached), fit.predict(query), rtol=0, atol=2e-12)
        with pytest.raises(ValueError, match="different thin-plate design"):
            direct.predict(cached)


def test_degenerate_centres_are_rejected():
    x = np.ones((100, 2))
    with pytest.raises(ValueError, match="distinct inputs"):
        prepare_thin_plate(x)
