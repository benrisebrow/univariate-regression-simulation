import itertools
import math

import numpy as np
import pytest
from scipy.integrate import simpson

from regstudy.functions import FUNCTIONS
from regstudy.multidim_signals import (
    DIMENSIONS,
    SHAPES,
    TWO_COORDINATE_LAYOUTS,
    TWO_COORDINATE_SHAPES,
    get_signal,
    region_masks,
)


@pytest.mark.parametrize("shape", SHAPES)
def test_exact_equality_under_padding(shape):
    x = np.random.default_rng(209).random((4096, 5))
    for layout, dimensions in (("fixed", DIMENSIONS), ("stable", DIMENSIONS), ("switching", (3, 5))):
        base = get_signal(shape, layout, dimensions[0])
        expected = base(x[:, :base.d])
        for d in dimensions[1:]:
            padded = get_signal(shape, layout, d)
            assert (padded.center, padded.scale) == (base.center, base.scale)
            np.testing.assert_array_equal(padded(x[:, :d]), expected)
    np.testing.assert_array_equal(get_signal(shape, "fixed", 5)(x), FUNCTIONS[shape](x[:, 1]))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("d", DIMENSIONS)
def test_two_region_coordinates_sign_and_taper(shape, d):
    x = np.tile([0.0, 0.27, 0.41, 0.19, 0.62], (5, 1))[:, :d]
    x[:, 0] = [0.25, 0.475, 0.5, 0.525, 0.78]
    taper = np.array([1.0, 0.5, 0.0, -0.5, -1.0])
    h = FUNCTIONS[shape]
    for layout in ("stable", "switching"):
        signal = get_signal(shape, layout, d)
        assert signal.routing_coordinate == 1
        assert signal.active_left == (2,)
        right = (2,) if layout == "stable" else (1,) if d == 2 else (3,)
        assert signal.active_right == right
        response = x[:, 1].copy()
        if layout == "switching":
            response[3:] = 2 * x[3:, 0] - 1 if d == 2 else x[3:, 2]
        np.testing.assert_allclose(signal(x) * signal.scale + signal.center, taper * h(response), atol=1e-14)


@pytest.mark.parametrize(("shape", "layout"), itertools.product(TWO_COORDINATE_SHAPES, TWO_COORDINATE_LAYOUTS))
def test_two_coordinate_layouts(shape, layout):
    x = np.array([[0.2, 0.12, 0.24, 0.53, 0.66], [0.7, 0.12, 0.24, 0.53, 0.66]])
    h = FUNCTIONS[shape]
    signal = get_signal(shape, layout, 5)
    assert signal.routing_coordinate == 1
    assert signal.active_left == (2, 3)
    assert signal.active_right == ((2, 3) if layout == "stable_two" else (4, 5))
    assert signal.center == 0.0
    assert signal.scale == math.sqrt(14 / 15)
    right = x[1, 1:3] if layout == "stable_two" else x[1, 3:5]
    expected = np.array([h(x[0, 1:3]).sum(), -h(right).sum()]) / math.sqrt(2)
    np.testing.assert_allclose(signal(x) * signal.scale, expected, atol=1e-14)


@pytest.mark.parametrize("shape", SHAPES)
def test_independent_routed_2d_population_standardisation(shape):
    signal = get_signal(shape, "switching", 2)
    t = np.linspace(0.0, 1.0, 65_537)
    positions = (1 - np.cos(np.pi * t)) / 2
    jacobian = np.pi * np.sin(np.pi * t) / 2
    # Left-side conditional moments use the original h's zero mean and unit variance.
    mean = -0.5 * signal.center / signal.scale
    second = (7 / 15 + 0.5 * signal.center**2) / signal.scale**2
    route_breaks = (0.5, 0.55, *(0.5 + point / 2 for point in FUNCTIONS[shape].breakpoints), 1.0)
    route_breaks = sorted(set(route_breaks))
    for left, right in zip(route_breaks[:-1], route_breaks[1:], strict=True):
        width = right - left
        x = np.column_stack((left + width * positions, np.zeros_like(t)))
        values = signal(x)
        mean += width * simpson(jacobian * values, x=t)
        second += width * simpson(jacobian * values**2, x=t)
    np.testing.assert_allclose([mean, second - mean**2], [0, 1], rtol=0, atol=2e-9)


def test_region_partition_includes_both_boundary_endpoints():
    routing = np.array([0.0, np.nextafter(0.45, 0), 0.45, 0.5, 0.55, np.nextafter(0.55, 1), 1.0])
    masks = region_masks(np.column_stack((routing, np.zeros_like(routing))))
    assert tuple(masks) == ("left_interior", "right_interior", "boundary")
    np.testing.assert_array_equal(np.sum(list(masks.values()), axis=0), 1)
    np.testing.assert_array_equal(masks["left_interior"], [1, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(masks["right_interior"], [0, 0, 0, 0, 0, 1, 1])


def test_routed_layouts_join_at_the_standardised_value_of_raw_zero():
    routes = [np.nextafter(0.5, 0.0), 0.5, np.nextafter(0.5, 1.0)]
    x = np.tile([0.0, 0.12, 0.24, 0.53, 0.66], (3, 1))
    x[:, 0] = routes
    settings = itertools.chain(
        itertools.product(SHAPES, ("stable", "switching"), DIMENSIONS),
        itertools.product(TWO_COORDINATE_SHAPES, TWO_COORDINATE_LAYOUTS, (5,)),
    )
    for shape, layout, d in settings:
        signal = get_signal(shape, layout, d)
        np.testing.assert_allclose(signal(x[:, :d]), -signal.center / signal.scale, atol=2e-14)


@pytest.mark.parametrize("shape,layout,d", [("linear", "stable_two", 5), ("sigmoid", "switching_two", 3)])
def test_two_coordinate_special_cases_only_at_approved_shapes_and_dimension(shape, layout, d):
    with pytest.raises(ValueError, match="Two-coordinate layouts"):
        get_signal(shape, layout, d)
