"""Joint multivariate thin-plate regression splines with GCV smoothing."""

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import null_space, solve_triangular, svd
from scipy.spatial.distance import cdist
from scipy.special import xlogy

from .types import Fit


BASIS_SPECS = {2: (2, 36), 3: (2, 48), 5: (3, 72)}
GCV_RATIOS = np.r_[0.0, 10.0 ** np.arange(-12.0, 4.5, 0.5), np.inf]


@njit(cache=True)
def _centre_indices(x, count):
    """Greedy space-filling centres with stable ties in training-row order."""
    n, d = x.shape
    origin_distance = np.zeros(n)
    nearest_distance = np.full(n, np.inf)
    for i in range(n):
        for j in range(d):
            origin_distance[i] += (x[i, j] - 0.5) ** 2
    index = np.argmin(origin_distance)
    selected = np.empty(count, dtype=np.int64)
    for k in range(count):
        selected[k] = index
        for i in range(n):
            squared = 0.0
            for j in range(d):
                squared += (x[i, j] - x[index, j]) ** 2
            nearest_distance[i] = min(nearest_distance[i], squared)
        nearest_distance[index] = -1.0
        if k + 1 < count:
            index = np.argmax(nearest_distance)
            if nearest_distance[index] <= 0:
                raise ValueError("Too few distinct inputs for the thin-plate centre count")
    return selected


def _kernel(x, centres):
    squared = cdist(x, centres, metric="sqeuclidean")
    if x.shape[1] == 2:
        return 0.5 * xlogy(squared, squared)
    return -np.sqrt(squared, out=squared)


def _polynomials(x, order):
    z = 2.0 * x - 1.0
    columns = [np.ones(len(x)), *z.T]
    if order == 3:
        columns.extend(z[:, i] * z[:, j] for i in range(z.shape[1]) for j in range(i, z.shape[1]))
    return np.column_stack(columns)


def _radial_transform(centres, order):
    """Project into the side-constraint null space and whiten the penalty."""
    polynomials = _polynomials(centres, order)
    constraint_null = null_space(polynomials.T)
    if constraint_null.shape[1] != len(centres) - polynomials.shape[1]:
        raise ValueError("Thin-plate polynomial null space has deficient centre rank")
    kernel = _kernel(centres, centres)
    eigenvalues, eigenvectors = np.linalg.eigh(constraint_null.T @ kernel @ constraint_null)
    if np.any(eigenvalues <= 0):
        raise np.linalg.LinAlgError("Thin-plate radial penalty is not positive definite")
    return (constraint_null @ eigenvectors) / np.sqrt(eigenvalues)


@njit(cache=True)
def _predict(x, centres, radial, polynomial):
    n, d = x.shape
    result = np.empty(n)
    for i in range(n):
        value = polynomial[0]
        for j in range(d):
            value += polynomial[j + 1] * (2.0 * x[i, j] - 1.0)
        if d == 5:
            col = d + 1
            for j in range(d):
                for l in range(j, d):
                    value += polynomial[col] * (2.0 * x[i, j] - 1.0) * (2.0 * x[i, l] - 1.0)
                    col += 1
        for j in range(centres.shape[0]):
            squared = 0.0
            for l in range(d):
                squared += (x[i, l] - centres[j, l]) ** 2
            if d == 2:
                if squared > 0:
                    value += 0.5 * squared * math.log(squared) * radial[j]
            else:
                value -= math.sqrt(squared) * radial[j]
        result[i] = value
    return result


@dataclass(frozen=True)
class _QueryDesign:
    centres: np.ndarray
    polynomial: np.ndarray
    kernel: np.ndarray


@dataclass(frozen=True)
class _ThinPlateDesign:
    order: int
    centres: np.ndarray
    transform: np.ndarray
    q: np.ndarray
    r: np.ndarray
    design_poly: np.ndarray
    u: np.ndarray
    singular: np.ndarray
    vh: np.ndarray
    lambdas: np.ndarray
    shrinkage: np.ndarray
    edf: np.ndarray

    def _check_queries(self, query):
        query = np.ascontiguousarray(query, dtype=np.float64)
        if query.ndim != 2 or query.shape[1] != self.centres.shape[1]:
            raise ValueError("Thin-plate queries must have the fitted coordinate count")
        return query

    def prepare_queries(self, query):
        """Reuse evaluations at one prediction sample for multiple responses."""
        query = self._check_queries(query)
        return _QueryDesign(self.centres, _polynomials(query, self.order), _kernel(query, self.centres))

    def fit(self, y):
        """Select smoothing and coefficients from training responses only."""
        y = np.asarray(y, dtype=np.float64)
        n = self.q.shape[0]
        if y.shape != (n,) or not np.isfinite(y).all():
            raise ValueError("Thin-plate training responses must be finite and paired with the inputs")
        y_poly = self.q.T @ y
        y_perpendicular = y - self.q @ y_poly
        components = self.u.T @ y_perpendicular
        residual = y_perpendicular - self.u @ components
        rss = np.dot(residual, residual) + components**2 @ (1.0 - self.shrinkage) ** 2
        gcv = np.full(len(self.lambdas), np.inf)
        valid = self.edf < n
        gcv[valid] = n * rss[valid] / (n - self.edf[valid]) ** 2
        selected = len(gcv) - 1 - np.argmin(gcv[::-1])
        weight = components * self.shrinkage[:, selected] / self.singular
        radial_whitened = self.vh.T @ weight
        poly_coefficients = solve_triangular(
            self.r, y_poly - self.design_poly @ radial_whitened, check_finite=False,
        )
        radial = self.transform @ radial_whitened
        finite_penalty = np.isfinite(self.lambdas[selected])

        def predict(query):
            if isinstance(query, _QueryDesign):
                if query.centres is not self.centres:
                    raise ValueError("Prepared queries belong to a different thin-plate design")
                base = query.polynomial @ poly_coefficients
                return base + query.kernel @ radial if finite_penalty else base
            query = self._check_queries(query)
            centres = self.centres if finite_penalty else self.centres[:0]
            return _predict(query, centres, radial, poly_coefficients)

        return Fit(predict, tuning={
            "order": self.order,
            "basis_limit": len(self.centres),
            "edf": float(self.edf[selected]),
            "lambda": float(self.lambdas[selected]) if finite_penalty else "polynomial_limit",
            "lambda_ratio": float(GCV_RATIOS[selected]) if finite_penalty else "polynomial_limit",
            "gcv": float(gcv[selected]),
            "near_basis_limit": bool(self.edf[selected] >= 0.9 * len(self.centres)),
        })


def prepare_thin_plate(x):
    """Prepare a reusable thin-plate design, with no responses or test data."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] not in BASIS_SPECS or not np.isfinite(x).all():
        raise ValueError("Thin-plate regression requires finite inputs with 2, 3 or 5 coordinates")
    n, d = x.shape
    order, target = BASIS_SPECS[d]
    basis_limit = min(n, target)
    polynomial = _polynomials(x, order)
    null_dim = polynomial.shape[1]
    if basis_limit <= null_dim:
        raise ValueError("Too few training inputs for the thin-plate spline order")
    centres = x[_centre_indices(x, basis_limit)]
    transform = _radial_transform(centres, order)
    design = _kernel(x, centres) @ transform

    # Eliminate the unpenalized polynomials before the radial SVD. The
    # resulting orthogonal coordinates give exact RSS and EDF for every λ.
    q, r = np.linalg.qr(polynomial, mode="reduced")
    design_poly = q.T @ design
    design_perpendicular = design - q @ design_poly
    u, singular, vh = svd(design_perpendicular, full_matrices=False, check_finite=False)
    retained = singular > max(design.shape) * np.finfo(float).eps * singular[0]
    if not np.any(retained):
        raise np.linalg.LinAlgError("Thin-plate radial design has zero residual rank")
    singular = singular[retained]
    squared = singular**2
    lambdas = squared[0] * GCV_RATIOS
    shrinkage = squared[:, None] / (squared[:, None] + lambdas)
    edf = null_dim + shrinkage.sum(axis=0)
    return _ThinPlateDesign(order, centres, transform, q, r, design_poly, u[:, retained],
                            singular, vh[retained, :], lambdas, shrinkage, edf)


def fit_thin_plate(x, y):
    """Fit a constrained, low-rank thin-plate spline on all coordinates."""
    return prepare_thin_plate(x).fit(y)
