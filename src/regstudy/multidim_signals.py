"""Population-standardised signals for the multidimensional follow-up."""

from dataclasses import dataclass
from functools import cache
import math

import numpy as np
from scipy.integrate import quad

from .functions import FUNCTIONS


DIMENSIONS = (2, 3, 5)
SHAPES = ("linear", "sigmoid", "sine_high", "blocks", "cusp_sharp", "weierstrass_050")
TWO_COORDINATE_SHAPES = ("sigmoid", "weierstrass_050")
TWO_COORDINATE_LAYOUTS = ("stable_two", "switching_two")
LAYOUTS = ("fixed", "stable", "switching", *TWO_COORDINATE_LAYOUTS)
REGION_SHARES = {"left_interior": 0.45, "right_interior": 0.45, "boundary": 0.10}
TAPER_SECOND_MOMENT = 14 / 15


def region_masks(x):
    """Partition observations in any routed layout by their first coordinate."""
    routing = np.asarray(x)[..., 0]
    left = routing < 0.45
    right = routing > 0.55
    return {"left_interior": left, "right_interior": right, "boundary": ~(left | right)}


@dataclass(frozen=True)
class Signal:
    """A shape and layout with one-based response and routing coordinate metadata."""

    shape: str
    layout: str
    d: int
    center: float
    scale: float
    active_left: tuple[int, ...]
    active_right: tuple[int, ...]
    routing_coordinate: int | None

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 0 or x.shape[-1] != self.d:
            raise ValueError(f"Expected observations with {self.d} coordinates")
        h = FUNCTIONS[self.shape]
        if self.layout == "fixed":
            return h(x[..., 1])

        routing = x[..., 0]
        left = routing < 0.5
        taper = np.minimum(1.0, 20.0 * np.abs(routing - 0.5))

        if self.layout in TWO_COORDINATE_LAYOUTS:
            first, second = x[..., 1], x[..., 2]
            if self.layout == "switching_two":
                first = np.where(left, first, x[..., 3])
                second = np.where(left, second, x[..., 4])
            branch = (h(first) + h(second)) / math.sqrt(2)
        else:
            coordinate = x[..., 1]
            if self.layout == "switching":
                right_coordinate = 2 * routing - 1 if self.d == 2 else x[..., 2]
                coordinate = np.where(left, coordinate, right_coordinate)
            branch = h(coordinate)

        raw = np.where(left, taper, -taper) * branch
        return (raw - self.center) / self.scale


def _routed_2d_moments(shape):
    """Integrate the right-side contribution, whose response reuses routing X1."""
    h = FUNCTIONS[shape]

    def right_branch(u):
        return np.minimum(1.0, 10.0 * u) * h(u)

    breakpoints = tuple(sorted({0.1, *h.breakpoints}))
    if shape == "weierstrass_050":
        edges = np.union1d(np.linspace(0.0, 1.0, 16_385), breakpoints)
        half_widths = 0.5 * np.diff(edges)[:, None]
        nodes, weights = np.polynomial.legendre.leggauss(8)
        grid = edges[:-1, None] + half_widths * (nodes + 1)
        values = right_branch(grid)
        integration_weights = half_widths * weights
        first = float(np.sum(values * integration_weights))
        second = float(np.sum(values**2 * integration_weights))
    else:
        options = dict(points=breakpoints, epsabs=1e-12, epsrel=1e-12, limit=1000)
        first = quad(right_branch, 0.0, 1.0, **options)[0]
        second = quad(lambda u: right_branch(u)**2, 0.0, 1.0, **options)[0]
    center = -0.5 * first
    variance = 0.5 * (TAPER_SECOND_MOMENT + second) - center**2
    return center, math.sqrt(variance)


@cache
def get_signal(shape, layout, d):
    """Return the immutable signal and fixed constants for a protocol setting."""
    if shape not in SHAPES or layout not in LAYOUTS or d not in DIMENSIONS:
        raise ValueError(f"Unknown signal setting {(shape, layout, d)!r}")
    if layout in TWO_COORDINATE_LAYOUTS and (d != 5 or shape not in TWO_COORDINATE_SHAPES):
        raise ValueError("Two-coordinate layouts require d=5 and the sigmoid or Weierstrass shape")

    if layout == "fixed":
        return Signal(shape, layout, d, 0.0, 1.0, (2,), (2,), None)
    center, scale = 0.0, math.sqrt(TAPER_SECOND_MOMENT)
    if layout == "switching" and d == 2:
        center, scale = _routed_2d_moments(shape)
    active_left = (2, 3) if layout in TWO_COORDINATE_LAYOUTS else (2,)
    active_right = {
        "stable": (2,),
        "switching": (1,) if d == 2 else (3,),
        "stable_two": (2, 3),
        "switching_two": (4, 5),
    }[layout]
    return Signal(shape, layout, d, center, scale, active_left, active_right, 1)
