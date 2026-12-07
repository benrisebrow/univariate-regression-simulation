"""Natural cubic smoothing spline with exact effective degrees of freedom."""

import math

import numpy as np
from numba import njit
from scipy.interpolate import PPoly

from .types import Fit


SPLINE_LAMBDAS = 10.0 ** np.arange(-12.0, -0.5, 0.5)


@njit(cache=True)
def _insert_row(rdiag, rfirst, rsecond, j, x0, x1, x2):
    """Update a QR factor with a row supported on columns j through j + 2."""
    if x0 != 0.0:
        radius = math.hypot(rdiag[j], x0)
        c, s = rdiag[j] / radius, x0 / radius
        rdiag[j] = radius
        rfirst[j], x1 = c * rfirst[j] + s * x1, -s * rfirst[j] + c * x1
        rsecond[j], x2 = c * rsecond[j] + s * x2, -s * rsecond[j] + c * x2
    if x1 != 0.0:
        radius = math.hypot(rdiag[j + 1], x1)
        c, s = rdiag[j + 1] / radius, x1 / radius
        rdiag[j + 1] = radius
        rfirst[j + 1], x2 = c * rfirst[j + 1] + s * x2, -s * rfirst[j + 1] + c * x2
    if x2 != 0.0:
        rdiag[j + 2] = math.hypot(rdiag[j + 2], x2)


@njit(cache=True)
def _penalized_qr(q0, q1, q2, root_diag, root_off, lam):
    """Square-root factorization of the banded Reinsch system."""
    m = len(q0)
    rdiag = np.zeros(m)
    rfirst = np.zeros(m)
    rsecond = np.zeros(m)
    weight = math.sqrt(lam)
    _insert_row(rdiag, rfirst, rsecond, 0, weight * q0[0], 0.0, 0.0)
    next_q0 = q0[1] if m >= 2 else 0.0
    _insert_row(rdiag, rfirst, rsecond, 0, weight * q1[0], weight * next_q0, 0.0)
    for j in range(m):
        _insert_row(rdiag, rfirst, rsecond, j, root_diag[j], root_off[j], 0.0)
        x1 = q1[j + 1] if j + 1 < m else 0.0
        x2 = q0[j + 2] if j + 2 < m else 0.0
        _insert_row(rdiag, rfirst, rsecond, j, weight * q2[j], weight * x1, weight * x2)
    return rdiag, rfirst, rsecond


@njit(cache=True)
def _solve_from_qr(rdiag, rfirst, rsecond, rhs):
    m = len(rhs)
    solution = rhs.copy()
    for i in range(m):
        solution[i] /= rdiag[i]
        if i + 1 < m:
            solution[i + 1] -= rfirst[i] * solution[i]
        if i + 2 < m:
            solution[i + 2] -= rsecond[i] * solution[i]
    for i in range(m - 1, -1, -1):
        if i + 2 < m:
            solution[i] -= rsecond[i] * solution[i + 2]
        if i + 1 < m:
            solution[i] -= rfirst[i] * solution[i + 1]
        solution[i] /= rdiag[i]
    return solution


@njit(cache=True)
def _trace_of_inverse_product(rdiag, rfirst, rsecond, diag, off):
    # Selected-inverse recurrence for the diagonal and two upper bands.
    inverse_diag1 = inverse_diag2 = inverse_off1 = 0.0
    trace = 0.0
    for i in range(len(rdiag) - 1, -1, -1):
        a = rfirst[i] / rdiag[i]
        b = rsecond[i] / rdiag[i]
        inverse_off2 = -a * inverse_off1 - b * inverse_diag2
        inverse_off = -a * inverse_diag1 - b * inverse_off1
        inverse_diag = 1.0 / (rdiag[i] ** 2) - a * inverse_off - b * inverse_off2
        trace += inverse_diag * diag[i] + 2.0 * inverse_off * off[i]
        inverse_diag2, inverse_diag1, inverse_off1 = inverse_diag1, inverse_diag, inverse_off
    return trace


@njit(cache=True)
def _reinsch_parameters(h, y):
    # Q forms differences of slopes and R integrates the linear interpolant of
    # a spline's second derivatives, whose endpoint values are zero.
    q0 = 1.0 / h[:-1]
    q2 = 1.0 / h[1:]
    q1 = -(q0 + q2)
    scale = np.sqrt(q0**2 + q1**2 + q2**2)
    slopes = np.diff(y) / h
    rhs = np.diff(slopes) / scale
    diag = (h[:-1] + h[1:]) / 3.0
    off = h[1:-1] / 6.0
    root_diag = np.empty(len(diag))
    root_off = np.zeros(len(diag))
    previous = 0.0
    for i in range(len(diag)):
        root_diag[i] = math.sqrt(diag[i] - previous**2)
        if i < len(off):
            previous = off[i] / root_diag[i]
            root_off[i] = previous / scale[i + 1]
    scaled_off = np.zeros(len(diag))
    scaled_off[:-1] = off / (scale[:-1] * scale[1:])
    return (
        q0 / scale, q1 / scale, q2 / scale, root_diag / scale, root_off, rhs,
        diag / scale**2, scaled_off, scale,
    )


@njit(cache=True)
def _fit_lambda(y, q0, q1, q2, root_diag, root_off, rhs, diag, off, scale, lam):
    bands = _penalized_qr(q0, q1, q2, root_diag, root_off, lam)
    scaled_curvatures = _solve_from_qr(*bands, rhs)
    trace = 2.0 + _trace_of_inverse_product(*bands, diag, off)
    residual = np.zeros(len(y))
    for i in range(len(scaled_curvatures)):
        coefficient = lam * scaled_curvatures[i]
        residual[i] += q0[i] * coefficient
        residual[i + 1] += q1[i] * coefficient
        residual[i + 2] += q2[i] * coefficient
    score = len(y) * np.dot(residual, residual) / (len(y) - trace) ** 2
    return score, trace, y - residual, scaled_curvatures / scale


def _spline_curve(x, values, interior_curvature):
    h = np.diff(x)
    curvature = np.r_[0.0, interior_curvature, 0.0]
    slopes = np.diff(values) / h - h * (2 * curvature[:-1] + curvature[1:]) / 6
    coefs = np.stack([np.diff(curvature) / (6 * h), curvature[:-1] / 2, slopes, values[:-1]])
    poly = PPoly(coefs, x)
    left_slope = slopes[0]
    right_slope = slopes[-1] + h[-1] * curvature[-2] / 2

    def predict(query):
        return np.where(
            query < x[0], values[0] + (query - x[0]) * left_slope,
            np.where(query > x[-1], values[-1] + (query - x[-1]) * right_slope, poly(query)),
        )

    return predict


def fit_smoothing_spline(x, y):
    """Select lambda by exact GCV over the declared grid and linear limit."""
    order = np.argsort(x)
    x, y = x[order], y[order]
    h = np.diff(x)
    if len(x) < 3 or np.any(h <= 0):
        raise ValueError("Natural smoothing splines require at least three distinct x values")

    x_centered = x - x.mean()
    y_mean = y.mean()
    slope = np.dot(x_centered, y - y_mean) / np.dot(x_centered, x_centered)
    intercept = y_mean - slope * x.mean()
    linear_residual = y - (intercept + slope * x)
    score = len(y) * np.dot(linear_residual, linear_residual) / (len(y) - 2) ** 2
    best = None
    setup = _reinsch_parameters(h, y)
    for lam in SPLINE_LAMBDAS[::-1]:
        candidate = _fit_lambda(y, *setup, lam)
        if not np.isfinite(candidate[0]) or not 2.0 <= candidate[1] < len(y):
            raise FloatingPointError(f"Nonfinite or invalid GCV calculation for lambda {lam:g}")
        if candidate[0] < score:
            score, edf, values, curvature = candidate
            best = lam, edf, values, curvature
    if best is None:
        return Fit(lambda q: intercept + slope * q, tuning={
            "lambda": "linear_limit", "gcv": float(score), "effective_df": 2.0,
        })
    lam, edf, values, curvature = best
    return Fit(_spline_curve(x, values, curvature), tuning={
        "lambda": float(lam), "gcv": float(score), "effective_df": float(edf),
    })
