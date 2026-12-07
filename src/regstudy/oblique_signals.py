"""Population-standardised ridge signals and paired uniform-ball geometry."""

from dataclasses import dataclass
from functools import cache
from math import sqrt
from operator import index

import numpy as np
from scipy.integrate import quad
from scipy.special import beta


DIMENSIONS = (2, 3, 5)
RIDGE_SHAPES = ("kink", "wave", "ridge_sum")
SHAPES = (*RIDGE_SHAPES, "radial_quadratic")

KINK_LOCATION = 0.15
WAVE_RATE = 2.0 * np.pi
SIGMOID_RATE = 5.0
RIDGE_WAVE_WEIGHT = 0.7


def _dimension(d):
    dimension = index(d)
    if dimension not in DIMENSIONS:
        raise ValueError(f"Expected dimension 2, 3 or 5, got {d!r}")
    return dimension


@cache
def householder(d):
    """Return the symmetric orthogonal map sending e1 to the dense diagonal."""
    d = _dimension(d)
    reflector = np.full(d, -1.0 / sqrt(d))
    reflector[0] += 1.0
    matrix = np.eye(d) - 2.0 * np.outer(reflector, reflector) / (reflector @ reflector)
    matrix.setflags(write=False)
    return matrix


def sample_latent(rng, n, d):
    """Draw n uniform-ball points, with normals drawn before the radii."""
    d = _dimension(d)
    directions = rng.standard_normal((n, d))
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths == 0.0):
        raise FloatingPointError("A sampled normal direction has zero norm")
    radii = rng.random(n) ** (1.0 / d)
    return directions * (radii / lengths)[:, None]


def _kink(t):
    return np.abs(t - KINK_LOCATION)


def _wave(t):
    return np.sin(WAVE_RATE * t)


def _sigmoid(t):
    return np.tanh(SIGMOID_RATE * t)


@dataclass(frozen=True)
class Signal:
    """An immutable signal evaluated on latent, axis-aligned coordinates."""

    shape: str
    d: int
    center: float
    scale: float

    def __call__(self, latent):
        z = np.asarray(latent, dtype=np.float64)
        if z.ndim == 0 or z.shape[-1] != self.d:
            raise ValueError(f"Expected latent points with {self.d} coordinates")
        if self.shape == "kink":
            raw = _kink(z[..., 0])
        elif self.shape == "wave":
            raw = _wave(z[..., 0])
        elif self.shape == "ridge_sum":
            raw = _sigmoid(z[..., 0]) + RIDGE_WAVE_WEIGHT * _wave(z[..., 1])
        else:
            raw = np.sum(z**2, axis=-1)
        return (raw - self.center) / self.scale


def _marginal_expectation(function, d, *, breakpoints=()):
    exponent = (d - 1) / 2
    normalizer = beta(0.5, exponent + 1.0)

    def integrand(t):
        return function(t) * (1.0 - t * t) ** exponent / normalizer

    return float(quad(integrand, -1.0, 1.0, points=breakpoints, epsabs=1e-12, epsrel=1e-12)[0])


@cache
def get_signal(shape, d):
    """Get a signal with mean zero and variance one under the latent ball law."""
    d = _dimension(d)
    if shape not in SHAPES:
        raise ValueError(f"Unknown signal shape {shape!r}")

    center = 0.0
    if shape == "kink":
        center = _marginal_expectation(_kink, d, breakpoints=(KINK_LOCATION,))
        second = 1.0 / (d + 2) + KINK_LOCATION**2
    elif shape == "radial_quadratic":
        center = d / (d + 2)
        second = d / (d + 4)
    else:
        wave_second = _marginal_expectation(lambda t: _wave(t)**2, d)
        second = wave_second
        if shape == "ridge_sum":
            # Reflection of either coordinate switches the sign of its odd
            # component while preserving the ball law, so their covariance is zero.
            sigmoid_second = _marginal_expectation(lambda t: _sigmoid(t)**2, d)
            second = sigmoid_second + RIDGE_WAVE_WEIGHT**2 * wave_second
    return Signal(shape, d, center, sqrt(second - center**2))
