"""Data-generating signals and their uniformly standardised forms."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad


Region = tuple[str, float, float]
RawFunction = Callable[[NDArray[np.float64]], NDArray[np.float64]]

DJ_LOCATIONS = (0.10, 0.13, 0.15, 0.23, 0.25, 0.40, 0.44, 0.65, 0.76, 0.78, 0.81)
BLOCK_HEIGHTS = (4.0, -5.0, 3.0, -4.0, 5.0, -4.2, 2.1, 4.3, -3.1, 2.1, -4.2)
BUMP_HEIGHTS = (4.0, 5.0, 3.0, 4.0, 5.0, 4.2, 2.1, 4.3, 3.1, 5.1, 4.2)
BUMP_WIDTHS = (0.005, 0.005, 0.006, 0.01, 0.01, 0.03, 0.01, 0.01, 0.005, 0.008, 0.005)
STAIR_LOCATIONS = (0.12, 0.29, 0.46, 0.72, 0.89)
STAIR_HEIGHTS = (0.30, 0.65, 0.25, 0.80, 0.50)
STAIR_LEVELS = np.r_[0.0, np.cumsum(STAIR_HEIGHTS)]
WEIERSTRASS_MAX_J = 10
ROUGH_SCALE = 0.25
ROUGH_PHASE = 1 / 3


@dataclass(frozen=True)
class RegressionFunction:
    """A raw signal, its metadata and its fixed population moments."""

    slug: str
    name: str
    family: str
    raw: RawFunction
    formula: str
    parameters: dict[str, float | int | tuple[float, ...]]
    description: str
    continuous: bool
    monotone: bool
    regions: tuple[Region, ...]
    breakpoints: tuple[float, ...]
    center: float
    scale: float
    plot_points: int

    def __call__(self, x: ArrayLike) -> NDArray[np.float64]:
        values = self.raw(np.asarray(x, dtype=np.float64))
        return (values - self.center) / self.scale


def _gaussian(x, center, width):
    return np.exp(-0.5 * ((x - center) / width) ** 2)


def _staircase(x):
    return STAIR_LEVELS[np.searchsorted(STAIR_LOCATIONS, x, side="right")]


def _blocks(x):
    result = np.zeros_like(x)
    for location, height in zip(DJ_LOCATIONS, BLOCK_HEIGHTS, strict=True):
        result += 0.5 * height * (1 + np.sign(x - location))
    return result


def _bumps(x):
    result = np.zeros_like(x)
    for location, height, width in zip(DJ_LOCATIONS, BUMP_HEIGHTS, BUMP_WIDTHS, strict=True):
        result += height / (1 + np.abs((x - location) / width)) ** 4
    return result


def _doppler(x):
    return np.sqrt(x * (1 - x)) * np.sin(2 * np.pi * 1.05 / (x + 0.05))


def _heavisine(x):
    return 4 * np.sin(4 * np.pi * x) - np.sign(x - 0.30) - np.sign(0.72 - x)


def _weierstrass(x, alpha):
    result = np.zeros_like(x)
    for j in range(WEIERSTRASS_MAX_J + 1):
        frequency = 2**j
        result += frequency ** (-alpha) * np.cos(2 * np.pi * frequency * x)
    return result


def _anchored_weierstrass(u, alpha):
    return _weierstrass(u + ROUGH_PHASE, alpha) - _weierstrass(ROUGH_PHASE, alpha)


def _linear_to_rough(x):
    return np.where(
        x < 0.5,
        x,
        0.5 + ROUGH_SCALE * _anchored_weierstrass(2 * x - 1, 0.50),
    )


def _two_roughness_regimes(x):
    return ROUGH_SCALE * np.where(
        x < 0.5,
        _anchored_weierstrass(2 * x, 0.75),
        _anchored_weierstrass(2 * x - 1, 0.25),
    )


def _three_regime(x):
    return np.select(
        (x < 0.34, x < 0.45, x < 0.56, x < 0.67),
        (x, 0.34, 0.58, 0.46),
        default=0.46 + ROUGH_SCALE * _anchored_weierstrass((x - 0.67) / 0.33, 0.50),
    )


def _standardisation(raw, breakpoints, weierstrass):
    if weierstrass:
        edges = np.union1d(np.linspace(0, 1, 16_385), breakpoints)
        widths = np.diff(edges)
        nodes, weights = np.polynomial.legendre.leggauss(8)
        grid = edges[:-1, None] + 0.5 * widths[:, None] * (nodes + 1)
        integration_weights = 0.5 * widths[:, None] * weights
        values = raw(grid)
        mean = float(np.sum(values * integration_weights))
        variance = float(np.sum((values - mean) ** 2 * integration_weights))
    else:
        options = dict(points=breakpoints, epsabs=1e-12, epsrel=1e-12, limit=1000)
        mean = quad(raw, 0.0, 1.0, **options)[0]
        variance = quad(lambda x: (raw(x) - mean) ** 2, 0.0, 1.0, **options)[0]
    return mean, float(np.sqrt(variance))


def _function(
    slug,
    name,
    family,
    raw,
    formula,
    parameters,
    description,
    *,
    continuous=True,
    monotone=False,
    regions=(),
    breakpoints=(),
    weierstrass=False,
):
    center, scale = (0.0, 1.0) if slug == "constant" else _standardisation(raw, breakpoints, weierstrass)
    return RegressionFunction(
        slug=slug,
        name=name,
        family=family,
        raw=raw,
        formula=formula,
        parameters=parameters,
        description=description,
        continuous=continuous,
        monotone=monotone,
        regions=regions,
        breakpoints=breakpoints,
        center=center,
        scale=scale,
        plot_points=32_769 if weierstrass else 4_097,
    )


def _rough_signal(slug, alpha):
    return _function(
        slug,
        f"Weierstrass-type α = {alpha:.2f}",
        "Rough",
        lambda x: _weierstrass(x, alpha),
        f"W_{alpha:.2f}(x) = sum over j=0,…,10 of 2^(-{alpha:.2f}j) cos(2π·2^j·x)",
        {"alpha": alpha, "maximum_j": WEIERSTRASS_MAX_J},
        "Eleven cosine frequencies form a finite multiscale signal. Smaller α gives the high frequencies greater weight.",
        weierstrass=True,
    )


FUNCTIONS = {
    function.slug: function
    for function in (
        _function(
            "constant", "Constant", "Simple parametric", np.zeros_like,
            "g(x) = 0", {}, "A zero signal isolates the error from fitting pure noise.",
            monotone=True,
        ),
        _function(
            "linear", "Linear", "Simple parametric", lambda x: x,
            "g(x) = x", {"slope": 1}, "An increasing straight line tests recovery under correct linear specification.",
            monotone=True,
        ),
        _function(
            "quadratic", "Quadratic", "Simple parametric", lambda x: (x - 0.5) ** 2,
            "g(x) = (x − 0.5)^2", {"vertex": 0.5}, "A symmetric parabola tests recovery of a smooth turning point.",
        ),
        _function(
            "cubic", "Cubic", "Simple parametric", lambda x: (x - 0.2) * (x - 0.5) * (x - 0.8),
            "g(x) = (x − 0.2)(x − 0.5)(x − 0.8)", {"roots": (0.2, 0.5, 0.8)},
            "Three equally spaced roots give a smooth cubic with two interior turning points.",
        ),
        _function(
            "sigmoid", "Monotone sigmoid", "Smooth", lambda x: np.tanh(8 * (x - 0.5)),
            "g(x) = tanh(8(x − 0.5))", {"center": 0.5, "rate": 8},
            "A steep central transition connects two nearly flat tails.", monotone=True,
        ),
        _function(
            "sine_low", "Low-frequency sinusoid", "Smooth", lambda x: np.sin(2 * np.pi * x),
            "g(x) = sin(2πx)", {"cycles": 1}, "A single oscillation tests recovery of broad, smooth curvature.",
        ),
        _function(
            "sine_high", "High-frequency sinusoid", "Smooth", lambda x: np.sin(12 * np.pi * x),
            "g(x) = sin(12πx)", {"cycles": 6}, "Six oscillations require resolution of repeated peaks and troughs.",
        ),
        _function(
            "bump_interior", "Interior Gaussian bump", "Smooth", lambda x: _gaussian(x, 0.55, 0.03),
            "g(x) = exp(−(x − 0.55)^2 / (2·0.03^2))", {"center": 0.55, "width": 0.03},
            "A narrow peak is surrounded by a nearly flat interior background.",
        ),
        _function(
            "bump_boundary", "Boundary Gaussian bump", "Smooth", lambda x: _gaussian(x, 0.04, 0.03),
            "g(x) = exp(−(x − 0.04)^2 / (2·0.03^2))", {"center": 0.04, "width": 0.03},
            "A narrow peak near the left edge tests estimation with asymmetric support.",
        ),
        _function(
            "staircase", "Monotone staircase", "Discontinuous", _staircase,
            "g(x) = sum over j of h_j 1{x ≥ t_j}", {"locations": STAIR_LOCATIONS, "heights": STAIR_HEIGHTS},
            "Five upward jumps separate six unequally wide plateaus.",
            continuous=False, monotone=True, breakpoints=STAIR_LOCATIONS,
        ),
        _function(
            "blocks", "Donoho–Johnstone Blocks", "Discontinuous", _blocks,
            "g(x) = sum over j of h_j (1 + sign(x − t_j))/2",
            {"locations": DJ_LOCATIONS, "heights": BLOCK_HEIGHTS},
            "Eleven abrupt jumps in both directions test recovery of uneven plateaus.",
            continuous=False, breakpoints=DJ_LOCATIONS,
        ),
        _function(
            "kink", "Continuous kink", "Local irregularity", lambda x: np.abs(x - 0.45),
            "g(x) = |x − 0.45|", {"vertex": 0.45},
            "Two straight segments meet at an interior slope discontinuity.", breakpoints=(0.45,),
        ),
        _function(
            "cusp_sharp", "Sharp isolated cusp", "Local irregularity", lambda x: np.abs(x - 0.4) ** 0.3,
            "g(x) = |x − 0.4|^0.3", {"vertex": 0.4, "power": 0.3},
            "An isolated fractional-power cusp concentrates rapid variation near one point.", breakpoints=(0.4,),
        ),
        _function(
            "cusp_mild", "Milder isolated cusp", "Local irregularity", lambda x: np.abs(x - 0.4) ** 0.7,
            "g(x) = |x − 0.4|^0.7", {"vertex": 0.4, "power": 0.7},
            "A higher fractional power yields a milder cusp at the same interior location.", breakpoints=(0.4,),
        ),
        _function(
            "doppler", "Donoho–Johnstone Doppler", "Local irregularity", _doppler,
            "g(x) = sqrt(x(1 − x)) sin(2π·1.05 / (x + 0.05))", {"phase_factor": 1.05, "offset": 0.05},
            "Oscillations are most tightly packed near the left boundary, with a varying amplitude envelope.",
        ),
        _function(
            "heavisine", "Donoho–Johnstone HeaviSine", "Discontinuous", _heavisine,
            "g(x) = 4 sin(4πx) − sign(x − 0.30) − sign(0.72 − x)",
            {"amplitude": 4, "cycles": 2, "jumps": (0.30, 0.72)},
            "A smooth sinusoid is broken by two level shifts.", continuous=False, breakpoints=(0.30, 0.72),
        ),
        _function(
            "bumps", "Donoho–Johnstone Bumps", "Local irregularity", _bumps,
            "g(x) = sum over j of h_j (1 + |(x − t_j)/w_j|)^(-4)",
            {"locations": DJ_LOCATIONS, "heights": BUMP_HEIGHTS, "widths": BUMP_WIDTHS},
            "Eleven sharp peaks of different widths and heights are scattered across the interval.",
            breakpoints=DJ_LOCATIONS,
        ),
        _function(
            "nearly_monotone", "Nearly monotone", "Smooth", lambda x: x + 0.06 * np.sin(8 * np.pi * x),
            "g(x) = x + 0.06 sin(8πx)", {"slope": 1, "amplitude": 0.06, "cycles": 4},
            "An upward trend includes smooth local decreases.",
        ),
        _rough_signal("weierstrass_025", 0.25),
        _rough_signal("weierstrass_050", 0.50),
        _rough_signal("weierstrass_075", 0.75),
        _function(
            "linear_to_rough", "Linear to rough", "Heterogeneous", _linear_to_rough,
            "g(x) = x for x < 0.5; 0.5 + 0.25 V_0.50(2x − 1) otherwise",
            {"boundary": 0.5, "alpha": 0.50, "coefficient": ROUGH_SCALE, "phase": ROUGH_PHASE},
            "An increasing line joins continuously to a finite multiscale oscillation.",
            regions=(("linear", 0.0, 0.5), ("rough", 0.5, 1.0)), breakpoints=(0.5,), weierstrass=True,
        ),
        _function(
            "two_roughness_regimes", "Two roughness regimes", "Heterogeneous", _two_roughness_regimes,
            "g(x) = 0.25 V_0.75(2x) for x < 0.5; 0.25 V_0.25(2x − 1) otherwise",
            {"boundary": 0.5, "alpha_left": 0.75, "alpha_right": 0.25, "coefficient": ROUGH_SCALE, "phase": ROUGH_PHASE},
            "Two finite multiscale signals join continuously. The right half has stronger high-frequency components.",
            regions=(("lower_roughness", 0.0, 0.5), ("higher_roughness", 0.5, 1.0)),
            breakpoints=(0.5,), weierstrass=True,
        ),
        _function(
            "trend_plus_rough", "Smooth trend plus roughness", "Heterogeneous",
            lambda x: x + ROUGH_SCALE * _weierstrass(x, 0.50),
            "g(x) = x + 0.25 W_0.50(x)", {"slope": 1, "alpha": 0.50, "coefficient": ROUGH_SCALE},
            "A linear trend and finite multiscale variation are superimposed throughout the domain.",
            weierstrass=True,
        ),
        _function(
            "three_regime", "Three-regime composite", "Heterogeneous", _three_regime,
            "g(x) = x for x < 0.34; 0.34, 0.58 and 0.46 on [0.34, 0.45), [0.45, 0.56) and [0.56, 0.67); "
            "0.46 + 0.25 V_0.50((x − 0.67)/0.33) for x ≥ 0.67",
            {"boundaries": (0.34, 0.45, 0.56, 0.67), "plateaus": (0.34, 0.58, 0.46),
             "alpha": 0.50, "coefficient": ROUGH_SCALE, "phase": ROUGH_PHASE},
            "A line, a three-plateau step region and a finite multiscale oscillation each occupy about a third of the domain.",
            continuous=False,
            regions=(("linear", 0.0, 0.34), ("step", 0.34, 0.67), ("rough", 0.67, 1.0)),
            breakpoints=(0.34, 0.45, 0.56, 0.67), weierstrass=True,
        ),
    )
}
