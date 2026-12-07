import numpy as np
import pytest
from scipy.integrate import simpson

from regstudy.functions import FUNCTIONS


def test_registry_has_complete_metadata_and_valid_regions():
    assert len(FUNCTIONS) == 25
    assert len({item.name for item in FUNCTIONS.values()}) == 25
    assert {slug for slug, item in FUNCTIONS.items() if item.regions} == {
        "linear_to_rough", "two_roughness_regimes", "three_regime",
    }
    for slug, item in FUNCTIONS.items():
        assert item.slug == slug
        assert item.name and item.family and item.formula and item.description
        assert item.parameters or slug == "constant"
        if item.regions:
            labels, left, right = zip(*item.regions, strict=True)
            assert len(labels) == len(set(labels))
            assert left[0] == 0.0 and right[-1] == 1.0
            assert right[:-1] == left[1:]
            assert all(b > a for a, b in zip(left, right, strict=True))


def test_constant_is_exactly_zero():
    values = FUNCTIONS["constant"](np.linspace(0, 1, 101))
    np.testing.assert_array_equal(values, 0.0)


@pytest.mark.parametrize("slug", [slug for slug in FUNCTIONS if slug != "constant"])
def test_uniform_standardisation_with_independent_quadrature(slug):
    function = FUNCTIONS[slug]
    u = np.linspace(0.0, 1.0, 65_537)
    # Cosine spacing resolves the one-sided cusps and gives zero endpoint weights.
    position = 0.5 * (1 - np.cos(np.pi * u))
    derivative = 0.5 * np.pi * np.sin(np.pi * u)
    boundaries = (0.0, *function.breakpoints, 1.0)
    mean, second_moment = 0.0, 0.0
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        x = left + (right - left) * position
        jacobian = (right - left) * derivative
        values = function(x)
        assert np.isfinite(values).all()
        mean += simpson(jacobian * values, x=u)
        second_moment += simpson(jacobian * values**2, x=u)
    np.testing.assert_allclose([mean, second_moment - mean**2], [0, 1], atol=2e-9, rtol=0)


@pytest.mark.parametrize(
    ("slug", "boundary"),
    [("linear_to_rough", 0.5), ("two_roughness_regimes", 0.5),
     ("three_regime", 0.34), ("three_regime", 0.67)],
)
def test_mixture_regimes_join_continuously(slug, boundary):
    function = FUNCTIONS[slug]
    points = [np.nextafter(boundary, 0.0), boundary, np.nextafter(boundary, 1.0)]
    np.testing.assert_allclose(function(points), function(boundary), atol=2e-12, rtol=0)


def test_staircase_and_composite_intended_jump_locations_and_sizes():
    staircase = FUNCTIONS["staircase"]
    locations = np.array(staircase.parameters["locations"])
    np.testing.assert_allclose(
        staircase.raw(locations) - staircase.raw(np.nextafter(locations, 0.0)),
        [0.30, 0.65, 0.25, 0.80, 0.50],
    )
    composite = FUNCTIONS["three_regime"]
    steps = np.array([0.45, 0.56])
    np.testing.assert_allclose(composite.raw(steps) - composite.raw(np.nextafter(steps, 0.0)), [0.24, -0.12])
