"""Check regime formulas, orientation geometry, and population moments."""

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.special import roots_jacobi

from regstudy.regime_signals import (
    DIMENSIONS,
    SHAPES,
    TRANSITION_SHAPES,
    get_signal,
    orientation_matrix,
    orientations_for,
    sample_latent,
)


def test_registered_orientations():
    for shape in TRANSITION_SHAPES:
        assert orientations_for(shape) == ("aligned", "partial", "oblique")
    for shape in ("quadrants", "two_ridges"):
        assert orientations_for(shape) == ("aligned", "oblique")
    assert orientations_for("radial_gaussian") == ("invariant",)
    with pytest.raises(ValueError, match="Unknown signal shape"):
        orientations_for("other")


@pytest.mark.parametrize("d", DIMENSIONS)
def test_orientation_angles_and_invertibility(d):
    axis = np.eye(d)[:, 0]
    full_angle = np.arccos(1 / np.sqrt(d))
    points = sample_latent(np.random.default_rng(34), 300, d)
    radial = get_signal("radial_gaussian", d)
    for orientation, angle in (("partial", full_angle / 2), ("oblique", full_angle)):
        matrix = orientation_matrix(d, orientation)
        expected = np.full(d, np.sin(angle) / np.sqrt(d - 1))
        expected[0] = np.cos(angle)
        np.testing.assert_allclose(matrix @ axis, expected, atol=1e-15, rtol=0)
        np.testing.assert_array_equal(matrix, matrix.T)
        np.testing.assert_allclose(matrix @ matrix, np.eye(d), atol=2e-15, rtol=0)
        np.testing.assert_allclose((points @ matrix) @ matrix, points, atol=2e-15, rtol=0)
        np.testing.assert_allclose(radial(points @ matrix), radial(points), atol=1e-14, rtol=0)
        assert not matrix.flags.writeable
        assert np.all(np.abs(points @ matrix) <= 1)
    for orientation in ("aligned", "invariant"):
        np.testing.assert_array_equal(orientation_matrix(d, orientation), np.eye(d))


@pytest.mark.parametrize("shape", TRANSITION_SHAPES)
@pytest.mark.parametrize("d", DIMENSIONS)
def test_transition_moments_by_angular_legendre_quadrature(shape, d):
    signal = get_signal(shape, d)
    nodes, weights = leggauss(96)
    split = (-np.pi / 2, np.arcsin(0.15), np.pi / 2)
    moments = np.zeros(3)
    for left, right in zip(split[:-1], split[1:], strict=True):
        half_width = (right - left) / 2
        angle = left + half_width * (nodes + 1)
        points = np.zeros((len(angle), d))
        points[:, 0] = np.sin(angle)
        values = signal(points)
        mass = half_width * weights * np.cos(angle) ** d
        moments += np.array([mass.sum(), mass @ values, mass @ values**2])
    np.testing.assert_allclose(moments[1:] / moments[0], [0, 1], atol=2e-11, rtol=0)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_two_ridges_moments_by_projected_disk_quadrature(d):
    nodes, weights = roots_jacobi(64, d / 2 - 1, 0)
    radius = np.sqrt((nodes + 1) / 2)
    angle = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    points = np.zeros((len(radius), len(angle), d))
    points[..., 0] = radius[:, None] * np.cos(angle)
    points[..., 1] = radius[:, None] * np.sin(angle)
    values = get_signal("two_ridges", d)(points)
    np.testing.assert_allclose(
        [np.average(values.mean(axis=1), weights=weights), np.average((values**2).mean(axis=1), weights=weights)],
        [0, 1], atol=2e-11, rtol=0,
    )


@pytest.mark.parametrize("d", DIMENSIONS)
def test_radial_gaussian_moments_by_jacobi_quadrature(d):
    nodes, weights = roots_jacobi(16, 0, d / 2 - 1)
    points = np.zeros((len(nodes), d))
    points[:, 0] = np.sqrt((nodes + 1) / 2)
    values = get_signal("radial_gaussian", d)(points)
    np.testing.assert_allclose(
        [np.average(values, weights=weights), np.average(values**2, weights=weights)],
        [0, 1], atol=2e-11, rtol=0,
    )


def test_exact_tie_conventions_and_raw_formulas():
    points = np.array([[0.15, 0.0], [-0.1, 0.3], [0.2, -0.3], [0.0, 0.0], [0.0, -0.1]])
    first, second = points.T
    expected = (
        np.tanh(2 * (first - 0.15)),
        np.tanh(12 * (first - 0.15)),
        [1, -1, 1, -1, -1],
        [1, -1, -1, 1, -1],
        np.log(np.cosh(4 * first)) + 0.6 * np.sin(np.pi * second),
        np.exp(-3 * np.sum(points**2, axis=1)),
    )
    for shape, raw in zip(SHAPES, expected, strict=True):
        signal = get_signal(shape, 2)
        np.testing.assert_allclose(signal(points) * signal.scale + signal.center, raw, atol=2e-15)
        assert signal(points[0]) == signal(points)[0]
