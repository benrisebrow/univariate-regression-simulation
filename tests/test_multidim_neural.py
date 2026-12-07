import numpy as np
import numpy.testing as npt
import pytest

from regstudy.multidim_neural import (
    ADAM_EPSILON,
    BETA1,
    BETA2,
    LEARNING_RATE,
    LONG_EPOCH,
    WIDE_WIDTH,
    _initial_parameters,
    _predict,
    _TRAINERS,
    fit_multidim_neural,
    prepare_neural,
)


def _dense_adam(x, y, initial, epochs):
    parameters = initial.copy()
    output_bias = 0.0
    moment = np.zeros(parameters.size + 1)
    velocity = np.zeros(parameters.size + 1)
    for epoch in range(1, epochs + 1):
        preactivation = x @ parameters[:-2] + parameters[-2]
        activation = np.maximum(preactivation, 0)
        predictions = activation @ parameters[-1] + output_bias
        errors = 2 * (predictions - y) / len(x)
        deltas = (preactivation > 0) * (errors[:, None] * parameters[-1])
        gradient = np.r_[
            np.vstack((x.T @ deltas, deltas.sum(axis=0), errors @ activation)).ravel(), errors.sum(),
        ]
        moment = BETA1 * moment + (1 - BETA1) * gradient
        velocity = BETA2 * velocity + (1 - BETA2) * gradient**2
        step = LEARNING_RATE * (moment / (1 - BETA1**epoch)) / (
            np.sqrt(velocity / (1 - BETA2**epoch)) + ADAM_EPSILON
        )
        parameters -= step[:-1].reshape(parameters.shape)
        output_bias -= step[-1]
    return parameters, output_bias


def test_single_coordinate_initialization_matches_original_draws():
    seed = 80
    old_rng = np.random.default_rng(seed)
    new_rng = np.random.default_rng(seed)
    old_rng.permutation(100)
    new_rng.permutation(100)
    weights = old_rng.uniform(-np.sqrt(6.0), np.sqrt(6.0), WIDE_WIDTH)
    bias = -weights * old_rng.uniform(-1.0, 1.0, WIDE_WIDTH)
    bound = 1.0 / np.sqrt(WIDE_WIDTH)
    output = old_rng.uniform(-bound, bound, WIDE_WIDTH)
    npt.assert_array_equal(_initial_parameters(new_rng, 1), np.vstack((weights, bias, output)))


@pytest.mark.parametrize("dimension", [2, 3, 5])
def test_compiled_training_and_prediction_match_dense_reference(dimension):
    rng = np.random.default_rng(381)
    x = rng.uniform(-1, 1, size=(51, dimension))
    y = rng.normal(size=len(x))
    initial = _initial_parameters(rng, dimension)
    expected, expected_bias = _dense_adam(x, y, initial, 12)
    trained, bias = _TRAINERS[dimension](x, y, initial, 12)
    npt.assert_allclose(trained, expected, rtol=1e-12, atol=1e-13)
    npt.assert_allclose(bias, expected_bias, rtol=1e-12, atol=1e-13)
    z = rng.uniform(-1, 1, size=(58, dimension))
    expected_predictions = np.maximum(z @ trained[:-2] + trained[-2], 0) @ trained[-1] + bias
    npt.assert_allclose(_predict(z, trained, bias), expected_predictions, atol=1e-13)


def test_fixed_fit_reuses_initial_split_and_validation_does_not_train():
    rng = np.random.default_rng(406)
    x = rng.uniform(size=(101, 5))
    y = 2 * x[:, 1] - 1 + rng.normal(0, 0.1, size=len(x))
    prepared = prepare_neural(x, 83)
    order = np.random.default_rng(83).permutation(len(x))
    npt.assert_array_equal(prepared.training_indices, order[:80])
    npt.assert_array_equal(prepared.validation_indices, order[80:])
    initial = prepared.initial.copy()
    fit = prepared.fit(y)
    edited = y.copy()
    edited[order[80:]] += 5
    changed_validation = prepared.fit(edited)
    replay = fit_multidim_neural(x, y, seed=83)
    query = np.vstack((rng.uniform(size=(80, 5)), np.zeros((1, 5)), np.ones((1, 5))))
    fitted = fit.predict(query)
    assert np.isfinite(fitted).all()
    npt.assert_array_equal(fitted, changed_validation.predict(query))
    npt.assert_array_equal(fitted, replay.predict(query))
    npt.assert_array_equal(prepared.initial, initial)
    assert fit.tuning == replay.tuning
    assert fit.tuning["hidden_units"] == 128
    assert fit.tuning["epochs"] == LONG_EPOCH == 1600
    assert fit.tuning["training_count"] == 80
    assert fit.tuning["validation_count"] == 21
    assert fit.tuning["training_mse"] == changed_validation.tuning["training_mse"]
    assert fit.tuning["validation_mse"] != changed_validation.tuning["validation_mse"]
