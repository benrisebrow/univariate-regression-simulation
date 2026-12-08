import numpy as np
import numpy.testing as npt

from regstudy.multidim_neural import LONG_EPOCH, WIDE_WIDTH, _TRAINERS, _predict, prepare_neural
from regstudy.regime_neural import prepare_full_neural


def test_full_design_keeps_the_original_seed_and_consumes_every_row():
    seed = 107
    x = np.random.default_rng(95).uniform(size=(117, 5))
    original = prepare_neural(x, seed)
    full = prepare_full_neural(x, seed)
    permutation = np.random.default_rng(seed).permutation(len(x))
    npt.assert_array_equal(full.training_indices, permutation)
    npt.assert_array_equal(full.training_x, 2 * x[permutation] - 1)
    npt.assert_array_equal(full.initial, original.initial)
    npt.assert_array_equal(full.training_indices[: len(original.training_indices)], original.training_indices)
    npt.assert_array_equal(full.training_indices[len(original.training_indices) :], original.validation_indices)


def test_full_fit_matches_fixed_kernel_and_replays_exactly():
    rng = np.random.default_rng(78)
    x = rng.uniform(size=(75, 5))
    y = np.sin(x[:, 0]) + rng.normal(size=len(x)) / 4
    query = rng.uniform(size=(63, 5))
    seed = 19
    original = prepare_neural(x, seed)
    full = prepare_full_neural(x, seed)
    permutation = np.random.default_rng(seed).permutation(len(x))
    expected = _TRAINERS[5](2 * x[permutation] - 1, y[permutation], original.initial, LONG_EPOCH)
    fit = full.fit(y)
    replay = prepare_full_neural(x, seed).fit(y)
    prediction = fit.predict(query)
    npt.assert_array_equal(prediction, _predict(2 * query - 1, *expected))
    npt.assert_array_equal(prediction, replay.predict(query))
    assert fit.tuning == replay.tuning
    assert fit.tuning["training_count"] == len(x)
    assert fit.tuning["validation_count"] == 0
    assert "validation_mse" not in fit.tuning
    assert fit.tuning["hidden_units"] == WIDE_WIDTH == 128
    assert fit.tuning["epochs"] == LONG_EPOCH == 1600
    npt.assert_allclose(fit.tuning["training_mse"], np.mean((fit.predict(x) - y) ** 2))

    changed_y = y.copy()
    changed_y[original.validation_indices] += 4
    assert not np.array_equal(prediction, full.fit(changed_y).predict(query))
