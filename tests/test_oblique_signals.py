"""Independent checks of the rotation and population signal scaling."""

import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.special import roots_jacobi

from regstudy.oblique_signals import DIMENSIONS, SHAPES, get_signal, householder, sample_latent


@pytest.mark.parametrize("d", DIMENSIONS)
def test_householder_preserves_geometry_and_spreads_both_projections(d):
    rotation = householder(d)
    np.testing.assert_array_equal(rotation, rotation.T)
    np.testing.assert_allclose(rotation[:, 0], np.full(d, 1 / np.sqrt(d)), atol=3e-16, rtol=0)
    np.testing.assert_allclose(rotation @ rotation, np.eye(d), atol=1e-15, rtol=0)
    assert np.all(rotation[:, :2] != 0)
    assert not rotation.flags.writeable

    latent = sample_latent(np.random.default_rng(237), 200, d)
    oblique = latent @ rotation
    np.testing.assert_allclose(oblique @ rotation, latent, atol=1e-15, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(oblique, axis=1), np.linalg.norm(latent, axis=1), atol=1e-15)
    radial = get_signal("radial_quadratic", d)
    np.testing.assert_allclose(radial(oblique), radial(latent), atol=1e-14)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_uniform_ball_sampler_radial_and_coordinate_moments(d):
    n = 60_000
    seed = 920
    latent = sample_latent(np.random.default_rng(seed), n, d)
    expected_rng = np.random.default_rng(seed)
    expected_rng.standard_normal((n, d))
    radial_uniform = expected_rng.random(n)
    lengths = np.linalg.norm(latent, axis=1)
    assert np.all(lengths <= 1.0)
    np.testing.assert_allclose(lengths**d, radial_uniform, atol=3e-15, rtol=0)
    np.testing.assert_allclose(latent.mean(axis=0), 0, atol=0.007, rtol=0)
    np.testing.assert_allclose(latent.T @ latent / n, np.eye(d) / (d + 2), atol=0.007, rtol=0)


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("shape", ("kink", "wave"))
def test_single_index_moments_by_angular_simpson_quadrature(shape, d):
    signal = get_signal(shape, d)
    split = [-np.pi / 2, np.arcsin(0.15), np.pi / 2] if shape == "kink" else [-np.pi / 2, np.pi / 2]
    moments = np.zeros(3)
    for left, right in zip(split[:-1], split[1:], strict=True):
        angle = np.linspace(left, right, 4097)
        points = np.zeros((len(angle), d))
        points[:, 0] = np.sin(angle)
        values = signal(points)
        mass = np.cos(angle) ** d
        moments += simpson(np.array([mass, mass * values, mass * values**2]), x=angle)
    np.testing.assert_allclose(moments[1:] / moments[0], [0, 1], atol=3e-11, rtol=0)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_ridge_sum_moments_by_two_dimensional_polar_quadrature(d):
    # The squared radius of the projection on the first two coordinates is
    # Beta(1, d/2); its angle is independent and uniform.
    nodes, weights = roots_jacobi(32, d / 2 - 1, 0)
    radius = np.sqrt((nodes + 1) / 2)
    angle = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    points = np.zeros((len(radius), len(angle), d))
    points[..., 0] = radius[:, None] * np.cos(angle)
    points[..., 1] = radius[:, None] * np.sin(angle)
    values = get_signal("ridge_sum", d)(points)
    mean = np.average(values.mean(axis=1), weights=weights)
    second = np.average((values**2).mean(axis=1), weights=weights)
    np.testing.assert_allclose([mean, second], [0, 1], atol=2e-10, rtol=0)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_radial_moments_by_jacobi_quadrature(d):
    nodes, weights = roots_jacobi(8, 0, d / 2 - 1)
    points = np.zeros((len(nodes), d))
    points[:, 0] = np.sqrt((nodes + 1) / 2)
    values = get_signal("radial_quadratic", d)(points)
    np.testing.assert_allclose(
        [np.average(values, weights=weights), np.average(values**2, weights=weights)],
        [0, 1], atol=1e-13, rtol=0,
    )


def test_raw_formulas_and_callable_shapes():
    points = np.array([[0.2, 0.1, 0.3], [-0.5, -0.4, 0.6]])
    expected = (
        np.abs(points[:, 0] - 0.15),
        np.sin(2 * np.pi * points[:, 0]),
        np.tanh(5 * points[:, 0]) + 0.7 * np.sin(2 * np.pi * points[:, 1]),
        (points**2).sum(axis=1),
    )
    for shape, raw in zip(SHAPES, expected, strict=True):
        signal = get_signal(shape, 3)
        np.testing.assert_allclose(signal(points) * signal.scale + signal.center, raw, atol=1e-15)
        assert signal(points[0]) == signal(points)[0]
        with pytest.raises(ValueError, match="3 coordinates"):
            signal(points[:, :2])
