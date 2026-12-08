"""Population-standardised response surfaces for the method-regimes study."""

from dataclasses import dataclass
from functools import cache
from math import acos, cos, sin, sqrt
from operator import index

import numpy as np
from scipy.integrate import quad

from .oblique_signals import _marginal_expectation, householder, sample_latent


DIMENSIONS = (2, 5)
TRANSITION_SHAPES = ("smooth_transition", "sharp_transition", "jump")
SHAPES = (*TRANSITION_SHAPES, "quadrants", "two_ridges", "radial_gaussian")

TRANSITION_LOCATION = 0.15
TRANSITION_RATES = {"smooth_transition": 2.0, "sharp_transition": 12.0}
RIDGE_LOG_COSH_RATE = 4.0
RIDGE_SINE_WEIGHT = 0.6
RADIAL_RATE = 3.0


def _dimension(d):
    dimension = index(d)
    if dimension not in DIMENSIONS:
        raise ValueError(f"Expected dimension 2 or 5, got {d!r}")
    return dimension


def orientations_for(shape):
    """Return the registered orientations for a response shape."""
    if shape in TRANSITION_SHAPES:
        return ("aligned", "partial", "oblique")
    if shape in ("quadrants", "two_ridges"):
        return ("aligned", "oblique")
    if shape == "radial_gaussian":
        return ("invariant",)
    raise ValueError(f"Unknown signal shape {shape!r}")


@cache
def orientation_matrix(d, orientation):
    """Return the fixed orthogonal transform for row-vector latent inputs."""
    d = _dimension(d)
    if orientation == "oblique":
        return householder(d)
    if orientation in ("aligned", "invariant"):
        matrix = np.eye(d)
    elif orientation == "partial":
        half_angle = 0.5 * acos(1.0 / sqrt(d))
        reflector = np.full(d, -sin(half_angle) / sqrt(d - 1))
        reflector[0] = 1.0 - cos(half_angle)
        matrix = np.eye(d) - 2.0 * np.outer(reflector, reflector) / (reflector @ reflector)
    else:
        raise ValueError(f"Unknown orientation {orientation!r}")
    matrix.setflags(write=False)
    return matrix


def _signed(t):
    return np.where(t >= 0.0, 1.0, -1.0)


def _transition(t, shape):
    shifted = t - TRANSITION_LOCATION
    if shape == "jump":
        return _signed(shifted)
    return np.tanh(TRANSITION_RATES[shape] * shifted)


def _log_cosh(t):
    return np.log(np.cosh(RIDGE_LOG_COSH_RATE * t))


def _ridge_sine(t):
    return RIDGE_SINE_WEIGHT * np.sin(np.pi * t)


def _radial_expectation(d, moment):
    exponent = d / 2.0

    def integrand(radius_squared):
        density = exponent * radius_squared ** (exponent - 1.0)
        return density * np.exp(-moment * RADIAL_RATE * radius_squared)

    return float(quad(integrand, 0.0, 1.0, epsabs=1e-12, epsrel=1e-12)[0])


@dataclass(frozen=True)
class Signal:
    """A fixed response surface evaluated on the untransformed latent inputs."""

    shape: str
    d: int
    center: float
    scale: float

    def __call__(self, latent):
        z = np.asarray(latent, dtype=np.float64)
        if z.ndim == 0 or z.shape[-1] != self.d:
            raise ValueError(f"Expected latent points with {self.d} coordinates")
        if self.shape in TRANSITION_SHAPES:
            raw = _transition(z[..., 0], self.shape)
        elif self.shape == "quadrants":
            raw = _signed(z[..., 0]) * _signed(z[..., 1])
        elif self.shape == "two_ridges":
            raw = _log_cosh(z[..., 0]) + _ridge_sine(z[..., 1])
        else:
            raw = np.exp(-RADIAL_RATE * np.sum(z**2, axis=-1))
        return (raw - self.center) / self.scale


@cache
def get_signal(shape, d):
    """Get the response with mean zero and variance one under the ball law."""
    d = _dimension(d)
    if shape in TRANSITION_SHAPES:
        center = _marginal_expectation(
            lambda t: _transition(t, shape), d,
            breakpoints=(TRANSITION_LOCATION,) if shape == "jump" else (),
        )
        second = 1.0 if shape == "jump" else _marginal_expectation(lambda t: _transition(t, shape)**2, d)
    elif shape == "quadrants":
        center, second = 0.0, 1.0
    elif shape == "two_ridges":
        center = _marginal_expectation(_log_cosh, d)
        # Reflection of z2 changes the sine sign, leaving the inner product
        # between the components and the sine mean exactly zero.
        second = _marginal_expectation(lambda t: _log_cosh(t)**2 + _ridge_sine(t)**2, d)
    elif shape == "radial_gaussian":
        center = _radial_expectation(d, 1)
        second = _radial_expectation(d, 2)
    else:
        raise ValueError(f"Unknown signal shape {shape!r}")
    return Signal(shape, d, center, sqrt(second - center**2))
