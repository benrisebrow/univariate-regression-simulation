import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.ensemble import RandomForestRegressor

from regstudy.methods import FOREST_SETTINGS
from regstudy.multidim_forest import fit_multidim_forest, prepare_forest_queries


@pytest.mark.parametrize("dimension", [2, 3, 5])
def test_spatially_ordered_forest_matches_exact_sklearn_predictions(dimension):
    rng = np.random.default_rng(171)
    x = rng.uniform(size=(100, dimension))
    y = np.sin(12 * x[:, 0]) + x[:, -1] + rng.normal(size=len(x))
    seed = 178
    model = RandomForestRegressor(random_state=seed, **FOREST_SETTINGS).fit(x, y)
    fit = fit_multidim_forest(x.astype(np.float32), y, seed=seed)
    tree = model.estimators_[0].tree_
    interior = tree.children_left >= 0
    split_queries = rng.uniform(size=(interior.sum(), dimension))
    split_queries[np.arange(interior.sum()), tree.feature[interior]] = tree.threshold[interior]
    query = np.concatenate((rng.uniform(size=(1_000, dimension)), split_queries, x, x[:8]))
    prepared = prepare_forest_queries(query)

    assert_array_equal(prepared.coordinates[prepared.restore], query.astype(np.float32))
    assert_array_equal(fit.predict(query), model.predict(query))
    assert_array_equal(fit.predict(prepared), model.predict(query))
