"""Original fixed random forest, with reusable test-coordinate ordering."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .methods import FOREST_SETTINGS
from .types import Fit


@dataclass(frozen=True)
class ForestQueries:
    """Spatially ordered test coordinates and the inverse permutation."""

    coordinates: np.ndarray
    restore: np.ndarray


def prepare_forest_queries(query):
    """Order cube points by Morton code, without altering their coordinates."""
    coordinates = np.asarray(query, dtype=np.float32, order="C")
    if coordinates.ndim != 2 or not 1 <= coordinates.shape[1] <= 5:
        raise ValueError("Forest queries must be a matrix with one to five columns")
    if not np.isfinite(coordinates).all():
        raise ValueError("Spatial ordering requires finite forest queries")

    # Nearby points tend to visit similar decision-tree paths. Interleaving
    # coordinate bits improves locality without changing any split decision.
    bits = 10
    cells = np.minimum(np.clip(coordinates, 0, 1) * (1 << bits), (1 << bits) - 1)
    cells = cells.astype(np.uint64)
    dimensions = coordinates.shape[1]
    keys = np.zeros(len(coordinates), dtype=np.uint64)
    for column in range(dimensions):
        for bit in range(bits):
            keys |= ((cells[:, column] >> bit) & 1) << (bit * dimensions + column)
    order = np.argsort(keys, kind="stable")
    restore = np.empty_like(order)
    restore[order] = np.arange(len(order))
    return ForestQueries(coordinates[order], restore)


def fit_multidim_forest(x, y, *, seed):
    """Fit the original sklearn specification on all training rows."""
    forest = RandomForestRegressor(random_state=seed, **FOREST_SETTINGS)
    forest.fit(x, y)

    def predict(query):
        if isinstance(query, ForestQueries):
            return forest.predict(query.coordinates)[query.restore]
        return forest.predict(query)

    return Fit(predict)
