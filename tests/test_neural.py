import numpy as np
import numpy.testing as npt

from regstudy.neural import (
    FIXED_EPOCH,
    MIN_IMPROVEMENT,
    PATIENCE,
    WIDTH,
    _checkpoint_epochs,
    _gradient,
    _predict,
    _residual_sums,
    _segments,
    _unpack,
    fit_neural,
    train_neural,
)


def test_scalar_relu_sufficient_statistics_match_dense_network():
    rng = np.random.default_rng(5)
    parameters = rng.normal(size=3 * WIDTH + 1)
    x = np.linspace(-1.0, 1.0, 121)
    y = rng.normal(size=x.size)
    hidden_weights, hidden_bias, output_weights, output_bias = _unpack(parameters)
    # A positive slope, a negative slope and a zero slope exercise kink handling.
    hidden_weights[:4] = [1.0, -1.0, 0.0, 0.0]
    hidden_bias[:4] = [0.0, 0.0, 0.0, 1.0]
    preactivation = x[:, None] * hidden_weights + hidden_bias
    hidden = np.maximum(preactivation, 0.0)
    dense_predictions = hidden @ output_weights + output_bias
    npt.assert_allclose(_predict(parameters, x), dense_predictions, atol=2e-14)

    mse, residual_sums, weighted_residual_sums = _residual_sums(
        x, y, *_segments(parameters)
    )
    residual = dense_predictions - y
    npt.assert_allclose(mse, np.mean(residual**2), rtol=1e-14)
    hidden_gradient = residual[:, None] * (preactivation > 0) * output_weights
    dense_gradient = np.concatenate(
        (
            x @ hidden_gradient,
            hidden_gradient.sum(axis=0),
            residual @ hidden,
            [residual.sum()],
        )
    ) * (2 / x.size)
    optimized_gradient = _gradient(x, parameters, residual_sums, weighted_residual_sums)
    npt.assert_allclose(optimized_gradient, dense_gradient, atol=2e-14)


def test_patience_restores_earliest_best_eligible_checkpoint():
    losses = np.full(FIXED_EPOCH, 1.0)
    losses[2:4] -= MIN_IMPROVEMENT / 2
    losses[-1] = 0.1
    assert _checkpoint_epochs(losses) == (3, PATIENCE + 1)

    losses[2:4] -= MIN_IMPROVEMENT
    assert _checkpoint_epochs(losses) == (3, PATIENCE + 3)
    decreasing = np.linspace(1.0, 0.1, FIXED_EPOCH)
    assert _checkpoint_epochs(decreasing) == (FIXED_EPOCH, None)


def test_shared_neural_trajectory_and_no_validation_training():
    rng = np.random.default_rng(12)
    x = rng.uniform(size=101)
    y = 2 * x + rng.normal(0, 0.1, size=x.size)
    trajectory = train_neural(x, y, neural_seed=49)
    training = trajectory.training_indices
    validation = trajectory.validation_indices
    assert training.size == 80
    assert validation.size == 21
    assert np.intersect1d(training, validation).size == 0
    npt.assert_array_equal(np.sort(np.r_[training, validation]), np.arange(x.size))

    changed_y = y.copy()
    changed_y[validation] += 20
    changed = train_neural(x, changed_y, neural_seed=49)
    npt.assert_array_equal(changed.parameters, trajectory.parameters)
    npt.assert_array_equal(changed.training_mse, trajectory.training_mse)
    assert not np.array_equal(changed.validation_mse, trajectory.validation_mse)

    repeated = train_neural(x, y, neural_seed=49)
    npt.assert_array_equal(repeated.parameters, trajectory.parameters)
    npt.assert_array_equal(repeated.training_mse, trajectory.training_mse)
    npt.assert_array_equal(repeated.validation_mse, trajectory.validation_mse)

    fits = fit_neural(x, y, neural_seed=49)
    grid = np.linspace(0.0, 1.0, 2001)
    for name, epoch in (
        ("neural_early", trajectory.early_epoch),
        ("neural_fixed", trajectory.fixed_epoch),
    ):
        fit = fits[name]
        assert fit.status == "ok"
        assert fit.tuning["early_epoch"] == trajectory.early_epoch
        assert fit.tuning["fixed_epoch"] == FIXED_EPOCH
        assert fit.tuning["patience_trigger_epoch"] == trajectory.patience_trigger_epoch
        prediction = fit.predict(grid)
        assert np.isfinite(prediction).all()
        assert prediction.shape == grid.shape
        npt.assert_array_equal(prediction, _predict(trajectory.parameters[epoch - 1], 2 * grid - 1))
        validation_mse = np.mean((fit.predict(x[validation]) - y[validation]) ** 2)
        npt.assert_allclose(validation_mse, trajectory.validation_mse[epoch - 1], rtol=1e-14)
