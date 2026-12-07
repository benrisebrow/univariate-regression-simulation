"""Training-only fits for the classical methods and diagnostic mean."""

from functools import partial

import numpy as np
from numba import njit
from sklearn.ensemble import RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold

from .spline import fit_smoothing_spline
from .types import Fit


FOREST_SETTINGS = {
    "n_estimators": 64,
    "criterion": "squared_error",
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 3,
    "min_weight_fraction_leaf": 0.0,
    "max_features": 1.0,
    "max_leaf_nodes": None,
    "min_impurity_decrease": 0.0,
    "bootstrap": True,
    "oob_score": False,
    "n_jobs": 1,
    "verbose": 0,
    "warm_start": False,
    "ccp_alpha": 0.0,
    "max_samples": None,
    "monotonic_cst": None,
}


def polynomial_fit(x, y, degree):
    design = np.polynomial.polynomial.polyvander(x - 0.5, degree)
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    return Fit(lambda q: np.polynomial.polynomial.polyval(q - 0.5, coefficients))


def mean_fit(x, y):
    average = y.mean()
    return Fit(lambda q: np.full_like(q, average, dtype=float))


def isotonic_fit(x, y):
    model = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x, y)
    return Fit(model.predict)


@njit(cache=True)
def _tree_steps(left, right, thresholds, values):
    # In-order traversal gives leaves and split cutpoints in increasing x.
    leaf_count = (len(left) + 1) // 2
    cutpoints = np.empty(leaf_count - 1)
    leaf_values = np.empty(leaf_count)
    stack = np.empty(len(left), dtype=np.int64)
    index = depth = node = 0
    while node != -1 or depth:
        while node != -1 and left[node] != -1:
            stack[depth] = node
            depth += 1
            node = left[node]
        leaf_values[index] = values[node]
        if not depth:
            break
        depth -= 1
        node = stack[depth]
        cutpoints[index] = thresholds[node]
        index += 1
        node = right[node]
    return cutpoints, leaf_values


def forest_step_predictor(model):
    """Represent the exact univariate forest as one sorted step function."""
    base = 0.0
    cutpoints = []
    jumps = []
    for estimator in model.estimators_:
        tree = estimator.tree_
        thresholds, values = _tree_steps(
            tree.children_left, tree.children_right, tree.threshold, tree.value[:, 0, 0]
        )
        base += values[0]
        cutpoints.append(thresholds)
        jumps.append(np.diff(values))
    cutpoints = np.concatenate(cutpoints)
    jumps = np.concatenate(jumps)
    order = np.argsort(cutpoints, kind="stable")
    cutpoints = cutpoints[order]
    levels = (base + np.r_[0.0, np.cumsum(jumps[order])]) / len(model.estimators_)

    def predict(query):
        # sklearn's trees compare the query after its conversion to float32.
        index = np.searchsorted(cutpoints, np.asarray(query, dtype=np.float32), side="left")
        return levels[index]

    return predict


def random_forest_fit(x, y, seed):
    model = RandomForestRegressor(random_state=seed, **FOREST_SETTINGS)
    model.fit(x.reshape(-1, 1), y)
    return Fit(forest_step_predictor(model))


def knn_grid(n):
    largest = n - (n + 4) // 5
    if largest < 1:
        raise ValueError("Each CV fold must have a nonempty training set")
    count = int(np.floor(np.log(largest) / np.log(1.35))) + 1
    return np.unique(np.r_[np.ceil(1.35 ** np.arange(count)).astype(int), largest])


def bandwidth_grid(n):
    count = int(np.ceil(2 * np.log2(4 * n)))
    bandwidths = (0.5 / n) * 2 ** (np.arange(count) / 2)
    return np.r_[bandwidths[bandwidths < 2.0], 2.0]


def _sort_xy(x, y):
    order = np.argsort(x, kind="stable")
    return x[order], y[order]


def _prefix(values):
    return np.r_[0.0, np.cumsum(values)]


def _knn_predict(x, y_prefix, query, k):
    # The k nearest points form a contiguous sorted window. Adjacent windows
    # exchange an endpoint at its midpoint with the incoming point.
    breaks = (x[:-k] + x[k:]) / 2
    start = np.searchsorted(breaks, query, side="left")
    return (y_prefix[start + k] - y_prefix[start]) / k


def _knn_prepare(x, y):
    x, y = _sort_xy(x, y)
    return partial(_knn_predict, x, _prefix(y))


@njit(cache=True)
def _nearest_window(x, q):
    """Find the sorted interval containing the six nearest points."""
    end = np.searchsorted(x, q)
    start = end
    n = len(x)
    for _ in range(min(6, n)):
        if end == n or (start and q - x[start - 1] <= x[end] - q):
            start -= 1
        else:
            end += 1
    # Include ties at the effective radius, even if across the query.
    radius = max(q - x[start], x[end - 1] - q)
    while start and q - x[start - 1] <= radius:
        start -= 1
    while end < n and x[end] - q <= radius:
        end += 1
    return start, end


@njit(cache=True)
def _local_windows(x, query):
    windows = np.empty((len(query), 2), dtype=np.int64)
    for i, q in enumerate(query):
        windows[i, 0], windows[i, 1] = _nearest_window(x, q)
    return windows


@njit(cache=True)
def _direct_local_prediction(x, y, start, end, query):
    # Shift by a point in the window before accumulating its local moments.
    origin = x[start]
    sx = sxx = sy = sxy = 0.0
    for i in range(start, end):
        dx = x[i] - origin
        sx += dx
        sxx += dx * dx
        sy += y[i]
        sxy += dx * y[i]
    mean_x = sx / (end - start)
    mean_y = sy / (end - start)
    variance = sxx - sx * mean_x
    slope = (sxy - sx * mean_y) / variance if variance else 0.0
    return mean_y + slope * (query - origin - mean_x)


@njit(cache=True)
def _local_predict(x, y, prefixes, query, windows, bandwidth):
    predictions = np.empty(len(query))
    for i, q in enumerate(query):
        start = min(windows[i, 0], np.searchsorted(x, q - bandwidth))
        end = max(windows[i, 1], np.searchsorted(x, q + bandwidth, side="right"))
        count = end - start
        if count <= 24:
            predictions[i] = _direct_local_prediction(x, y, start, end, q)
            continue
        sx = prefixes[0, end] - prefixes[0, start]
        sxx = prefixes[1, end] - prefixes[1, start]
        sy = prefixes[2, end] - prefixes[2, start]
        sxy = prefixes[3, end] - prefixes[3, start]
        mean_x = sx / count
        mean_y = sy / count
        variance = sxx - sx * mean_x
        covariance = sxy - sx * mean_y
        if variance <= 1e-12 * count:
            # Center the direct calculation when prefix subtraction could
            # lose the variation in an exceptionally narrow neighborhood.
            predictions[i] = _direct_local_prediction(x, y, start, end, q)
        else:
            predictions[i] = mean_y + (covariance / variance) * (q - mean_x)
    return predictions


def _local_prepare(x, y, query):
    x, y = _sort_xy(x, y)
    prefixes = np.stack([_prefix(v) for v in (x, x * x, y, x * y)])
    windows = _local_windows(x, query)
    return partial(_local_predict, x, y, prefixes, query, windows)


def _cv_fit(x, y, folds, method):
    is_knn = method == "knn"
    candidates = knn_grid(len(x)) if is_knn else bandwidth_grid(len(x))
    sse = np.zeros(len(candidates))
    for training, validation in folds:
        q = x[validation]
        if is_knn:
            predictor = partial(_knn_prepare(x[training], y[training]), q)
        else:
            predictor = _local_prepare(x[training], y[training], q)
        for i, candidate in enumerate(candidates):
            errors = predictor(candidate) - y[validation]
            sse[i] += np.dot(errors, errors)

    selected = int(np.argmin(sse))
    candidate = candidates[selected].item()
    if is_knn:
        predict = partial(_knn_prepare(x, y), k=candidate)
    else:
        predict = lambda query: _local_prepare(x, y, query)(candidate)
    return Fit(predict, tuning={
        "k" if is_knn else "bandwidth": candidate,
        "cv_mse": float(sse[selected] / len(x)),
        "grid_index": selected,
        "grid_size": len(candidates),
    })


METHOD_NAMES = (
    "linear", "quadratic", "cubic", "random_forest", "knn", "local_linear", "isotonic",
    "smoothing_spline", "mean",
)


def fit_methods(x, y, *, cv_seed, forest_seed, method_names=None):
    """Fit requested methods using only the shared training observations."""
    requested = METHOD_NAMES if method_names is None else tuple(method_names)
    folds = None
    if "knn" in requested or "local_linear" in requested:
        folds = list(KFold(n_splits=5, shuffle=True, random_state=cv_seed).split(x))
    fitters = {
        "linear": partial(polynomial_fit, degree=1),
        "quadratic": partial(polynomial_fit, degree=2),
        "cubic": partial(polynomial_fit, degree=3),
        "random_forest": partial(random_forest_fit, seed=forest_seed),
        "knn": partial(_cv_fit, folds=folds, method="knn"),
        "local_linear": partial(_cv_fit, folds=folds, method="local_linear"),
        "isotonic": isotonic_fit,
        "smoothing_spline": fit_smoothing_spline,
        "mean": mean_fit,
    }
    fits = {}
    for name in requested:
        try:
            fits[name] = fitters[name](x, y)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            fits[name] = Fit(None, status="fit_error", detail=f"{type(error).__name__}: {error}")
    return fits
