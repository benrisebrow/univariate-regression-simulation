"""Exact natural cubic smoothing spline with a square-root GCV solve."""

import math
import numpy as np
from numba import njit
from scipy.interpolate import BSpline
from scipy.sparse import diags

from .types import Fit


SPLINE_LAMBDAS = 10.0 ** np.arange(-12.0, -0.5, 0.5)


def _derivative_matrix(knots, degree, coefficients):
    divisor = knots[degree + 1: degree + coefficients] - knots[1:coefficients]
    slopes = degree / divisor
    return diags((-slopes, slopes), (0, 1), shape=(coefficients - 1, coefficients), format='csr')


def _pad_rows(csr):
    starts = csr.indices[csr.indptr[:-1]]
    padded = np.zeros((csr.shape[0], 4))
    starts_each_entry = np.repeat(starts, np.diff(csr.indptr))
    padded[np.repeat(np.arange(len(starts)), np.diff(csr.indptr)), csr.indices - starts_each_entry] = csr.data
    return starts, padded


def _build_basis(x):
    h = np.diff(x)
    # The span of this basis contains every cubic spline with the data knots.
    knots = np.r_[[x[0]] * 3, x, [x[-1]] * 3]
    design = BSpline.design_matrix(x, knots, 3)
    n_coefficients = design.shape[1]
    first = _derivative_matrix(knots, 3, n_coefficients)
    second = _derivative_matrix(knots[1:-1], 2, n_coefficients - 1)
    # The squared second derivative is quadratic on each interval. Two
    # Gauss points integrate it exactly, with sqrt(weights) in the design.
    half_width = h / 2
    mid = x[:-1] + half_width
    quadrature_x = np.column_stack((mid - half_width / math.sqrt(3), mid + half_width / math.sqrt(3))).ravel()
    design_quadrature = BSpline.design_matrix(quadrature_x, knots[2:-2], 1)
    penalty = (design_quadrature @ (second @ first)).multiply(np.repeat(np.sqrt(half_width), 2)[:, None]).tocsr()
    penalty.sort_indices()
    design_starts, design_rows = _pad_rows(design)
    penalty_starts, penalty_rows = _pad_rows(penalty)
    order = np.argsort(np.r_[design_starts, penalty_starts], kind='stable')
    return knots, design, design_starts, design_rows, penalty_starts, penalty_rows, order


@njit(cache=True)
def _stacked_qr(m, starts_b, rows_b, starts_d, rows_d, order, y, weight):
    upper = np.zeros((m, 4))
    rhs = np.zeros(m)
    n = len(y)
    row = np.empty(4)
    # Adding rows by their first column limits every Givens update to four
    # columns. Transform y together with the augmented design [B; sqrt(lam) D].
    for k in order:
        if k < n:
            start = starts_b[k]
            for j in range(4):
                row[j] = rows_b[k, j]
            value = y[k]
        else:
            start = starts_d[k - n]
            for j in range(4):
                row[j] = rows_d[k - n, j] * weight
            value = 0.0
        width = min(4, m - start)
        for offset in range(width):
            col = start + offset
            trailing = row[offset]
            if trailing == 0.0:
                continue
            diagonal = upper[col, 0]
            radius = math.hypot(diagonal, trailing)
            cosine, sine = diagonal / radius, trailing / radius
            upper[col, 0] = radius
            for j in range(offset + 1, width):
                prev = upper[col, j - offset]
                upper[col, j - offset] = cosine * prev + sine * row[j]
                row[j] = -sine * prev + cosine * row[j]
            new_rhs = cosine * rhs[col] + sine * value
            value = -sine * rhs[col] + cosine * value
            rhs[col] = new_rhs
    for i in range(m - 1, -1, -1):
        for j in range(1, min(4, m - i)):
            rhs[i] -= upper[i, j] * rhs[i + j]
        rhs[i] /= upper[i, 0]
    return upper, rhs


@njit(cache=True)
def _trace(upper, starts, rows):
    # Use the selected-inverse recurrence for the entries of (R.T @ R)^-1
    # needed to evaluate each local quadratic form in trace(B H^-1 B.T).
    m, width = upper.shape
    bands = np.zeros_like(upper)
    for i in range(m - 1, -1, -1):
        limit = min(width, m - i)
        diagonal = upper[i, 0]
        for k in range(limit - 1, -1, -1):
            value = 1 / diagonal**2 if k == 0 else 0.0
            for j in range(1, limit):
                value -= upper[i, j] / diagonal * bands[i + min(j, k), abs(j - k)]
            bands[i, k] = value
    trace = 0.0
    for i in range(len(starts)):
        start = starts[i]
        limit = min(4, m - start)
        for j in range(limit):
            trace += rows[i, j] ** 2 * bands[start + j, 0]
            for k in range(j + 1, limit):
                trace += 2 * rows[i, j] * rows[i, k] * bands[start + j, k - j]
    return trace


def _candidate_splines(x, y, lambdas):
    knots, design, starts_b, rows_b, starts_d, rows_d, order = _build_basis(x)
    for lam in lambdas:
        upper, coefficients = _stacked_qr(
            design.shape[1], starts_b, rows_b, starts_d, rows_d, order, y, math.sqrt(lam),
        )
        edf = _trace(upper, starts_b, rows_b)
        residual = y - design @ coefficients
        score = len(y) * np.dot(residual, residual) / (len(y) - edf) ** 2
        yield score, edf, BSpline(knots, coefficients, 3, extrapolate=False)


def _linear_endpoints(spline, left, right):
    edges = np.array([left, right])
    left_value, right_value = spline(edges)
    left_slope, right_slope = spline.derivative()(edges)

    def predict(query):
        return np.where(
            query < left, left_value + (query - left) * left_slope,
            np.where(query > right, right_value + (query - right) * right_slope, spline(query)),
        )

    return predict


def fit_smoothing_spline(x, y):
    """Minimize exact GCV on the declared grid and the linear limit."""
    order = np.argsort(x)
    x, y = x[order], y[order]
    if len(x) < 3 or np.any(np.diff(x) <= 0):
        raise ValueError("Natural smoothing splines require at least three distinct x values")

    x_mean, y_mean = x.mean(), y.mean()
    centered_x = x - x_mean
    slope = np.dot(centered_x, y - y_mean) / np.dot(centered_x, centered_x)
    intercept = y_mean - slope * x_mean
    residual = y - (intercept + slope * x)
    score = len(y) * np.dot(residual, residual) / (len(y) - 2) ** 2
    best = None
    previous_edf = 2.0
    lambdas = SPLINE_LAMBDAS[::-1]
    for lam, (gcv, edf, spline) in zip(lambdas, _candidate_splines(x, y, lambdas), strict=True):
        if not np.isfinite(gcv) or not previous_edf <= edf < len(y):
            raise FloatingPointError(f"Nonfinite or invalid GCV calculation for lambda {lam:g}")
        previous_edf = edf
        if gcv < score:
            score = gcv
            best = lam, edf, spline
    if best is None:
        return Fit(lambda q: intercept + slope * q, tuning={
            "lambda": "linear_limit", "gcv": float(score), "effective_df": 2.0,
        })
    lam, edf, spline = best
    return Fit(_linear_endpoints(spline, x[0], x[-1]), tuning={
        "lambda": float(lam), "gcv": float(score), "effective_df": float(edf),
    })
