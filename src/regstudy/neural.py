"""One shared training trajectory for both neural stopping rules."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from regstudy.types import Fit


WIDTH = 24
FIXED_EPOCH = 160
PATIENCE = 20
MIN_IMPROVEMENT = 0.0001
LEARNING_RATE = 0.01
BETA1 = 0.9
BETA2 = 0.999
ADAM_EPSILON = 1e-8


@dataclass(frozen=True)
class NeuralTrajectory:
    """Checkpoint and loss at each epoch, starting after the first update."""

    parameters: np.ndarray
    training_mse: np.ndarray
    validation_mse: np.ndarray
    training_indices: np.ndarray
    validation_indices: np.ndarray
    early_epoch: int
    fixed_epoch: int
    patience_trigger_epoch: int | None


@njit(cache=True)
def _unpack(parameters):
    return (
        parameters[:WIDTH],
        parameters[WIDTH : 2 * WIDTH],
        parameters[2 * WIDTH : 3 * WIDTH],
        parameters[-1],
    )


@njit(cache=True)
def _segments(parameters):
    """Collect the affine pieces of a scalar-input one-layer ReLU network."""
    hidden_weights, hidden_bias, output_weights, output_bias = _unpack(parameters)
    knots = np.empty(WIDTH)
    slope_changes = np.empty(WIDTH)
    intercept_changes = np.empty(WIDTH)
    base_slope = 0.0
    base_intercept = output_bias
    for unit in range(WIDTH):
        weight = hidden_weights[unit]
        bias = hidden_bias[unit]
        output_weight = output_weights[unit]
        if weight == 0.0:
            knots[unit] = np.inf
            slope_changes[unit] = 0.0
            intercept_changes[unit] = 0.0
            base_intercept += output_weight * max(bias, 0.0)
        else:
            knots[unit] = -bias / weight
            slope_changes[unit] = output_weight * abs(weight)
            intercept_changes[unit] = output_weight * bias * np.sign(weight)
            if weight < 0.0:
                base_slope += output_weight * weight
                base_intercept += output_weight * bias
    order = np.argsort(knots)
    slopes = np.empty(WIDTH + 1)
    intercepts = np.empty(WIDTH + 1)
    slopes[0] = base_slope
    intercepts[0] = base_intercept
    for piece, unit in enumerate(order, 1):
        slopes[piece] = slopes[piece - 1] + slope_changes[unit]
        intercepts[piece] = intercepts[piece - 1] + intercept_changes[unit]
    return knots[order], slopes, intercepts


@njit(cache=True)
def _predict(parameters, x):
    knots, slopes, intercepts = _segments(parameters)
    result = np.empty(x.size)
    for index in range(x.size):
        piece = np.searchsorted(knots, x[index], side="right")
        result[index] = slopes[piece] * x[index] + intercepts[piece]
    return result


@njit(cache=True)
def _residual_sums(sorted_x, y, knots, slopes, intercepts):
    """Scan sorted x once and collect MSE and gradient sufficient statistics."""
    residual_sum = np.zeros(sorted_x.size + 1)
    weighted_residual_sum = np.zeros(sorted_x.size + 1)
    square_sum = 0.0
    piece = 0
    for index in range(sorted_x.size):
        x = sorted_x[index]
        while piece < knots.size and x >= knots[piece]:
            piece += 1
        residual = slopes[piece] * x + intercepts[piece] - y[index]
        square_sum += residual * residual
        residual_sum[index + 1] = residual_sum[index] + residual
        weighted_residual_sum[index + 1] = weighted_residual_sum[index] + residual * x
    return square_sum / sorted_x.size, residual_sum, weighted_residual_sum


@njit(cache=True)
def _mse(sorted_x, y, knots, slopes, intercepts):
    square_sum = 0.0
    piece = 0
    for index in range(sorted_x.size):
        x = sorted_x[index]
        while piece < knots.size and x >= knots[piece]:
            piece += 1
        residual = slopes[piece] * x + intercepts[piece] - y[index]
        square_sum += residual * residual
    return square_sum / sorted_x.size


@njit(cache=True)
def _active_bounds(sorted_x, weight, bias):
    """Locate the positive-activation interval, with zero ReLU derivative at 0."""
    lo = 0
    hi = sorted_x.size
    if weight == 0.0:
        return (0, hi) if bias > 0.0 else (0, 0)
    while lo < hi:
        midpoint = (lo + hi) // 2
        active = weight * sorted_x[midpoint] + bias > 0.0
        if active == (weight < 0.0):
            lo = midpoint + 1
        else:
            hi = midpoint
    return (lo, sorted_x.size) if weight > 0.0 else (0, lo)


@njit(cache=True)
def _gradient(sorted_x, parameters, residual_sum, weighted_residual_sum):
    hidden_weights, hidden_bias, output_weights, _ = _unpack(parameters)
    gradient = np.empty(parameters.size)
    factor = 2.0 / sorted_x.size
    for unit in range(WIDTH):
        weight = hidden_weights[unit]
        bias = hidden_bias[unit]
        lo, hi = _active_bounds(sorted_x, weight, bias)
        residual = residual_sum[hi] - residual_sum[lo]
        weighted_residual = weighted_residual_sum[hi] - weighted_residual_sum[lo]
        gradient[unit] = factor * output_weights[unit] * weighted_residual
        gradient[WIDTH + unit] = factor * output_weights[unit] * residual
        gradient[2 * WIDTH + unit] = factor * (weight * weighted_residual + bias * residual)
    gradient[-1] = factor * residual_sum[-1]
    return gradient


@njit(cache=True)
def _train(train_x, train_y, validation_x, validation_y, initial):
    parameters = initial.copy()
    history = np.empty((FIXED_EPOCH, parameters.size))
    training_mse = np.empty(FIXED_EPOCH)
    validation_mse = np.empty(FIXED_EPOCH)
    first_moment = np.zeros(parameters.size)
    second_moment = np.zeros(parameters.size)
    beta1_power = 1.0
    beta2_power = 1.0
    knots, slopes, intercepts = _segments(parameters)
    _, residual_sum, weighted_residual_sum = _residual_sums(
        train_x, train_y, knots, slopes, intercepts
    )
    for epoch in range(FIXED_EPOCH):
        gradient = _gradient(train_x, parameters, residual_sum, weighted_residual_sum)
        beta1_power *= BETA1
        beta2_power *= BETA2
        for index in range(parameters.size):
            first_moment[index] = BETA1 * first_moment[index] + (1.0 - BETA1) * gradient[index]
            second_moment[index] = (
                BETA2 * second_moment[index] + (1.0 - BETA2) * gradient[index] ** 2
            )
            corrected_mean = first_moment[index] / (1.0 - beta1_power)
            corrected_variance = second_moment[index] / (1.0 - beta2_power)
            parameters[index] -= (
                LEARNING_RATE * corrected_mean / (np.sqrt(corrected_variance) + ADAM_EPSILON)
            )
        knots, slopes, intercepts = _segments(parameters)
        loss, residual_sum, weighted_residual_sum = _residual_sums(
            train_x, train_y, knots, slopes, intercepts
        )
        training_mse[epoch] = loss
        validation_mse[epoch] = _mse(validation_x, validation_y, knots, slopes, intercepts)
        history[epoch] = parameters
    return history, training_mse, validation_mse


def _checkpoint_epochs(validation_mse):
    """Return one-based checkpoint and trigger epochs for the patience rule."""
    anchor = validation_mse[0]
    stale = 0
    trigger = None
    for epoch, loss in enumerate(validation_mse[1:], start=2):
        if anchor - loss > MIN_IMPROVEMENT:
            anchor = loss
            stale = 0
        else:
            stale += 1
        if stale == PATIENCE:
            trigger = epoch
            break
    eligible = validation_mse[:trigger] if trigger is not None else validation_mse
    return int(np.argmin(eligible)) + 1, trigger


def train_neural(x, y, *, neural_seed):
    """Train both estimators using a shared trajectory and an 80/20 split."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rng = np.random.default_rng(neural_seed)
    permutation = rng.permutation(x.size)
    training_size = 4 * x.size // 5
    training = permutation[:training_size]
    validation = permutation[training_size:]
    training = training[np.argsort(x[training], kind="stable")]
    validation = validation[np.argsort(x[validation], kind="stable")]
    hidden_weights = rng.uniform(-np.sqrt(6.0), np.sqrt(6.0), WIDTH)
    hidden_bias = -hidden_weights * rng.uniform(-1.0, 1.0, WIDTH)
    output_width = 1.0 / np.sqrt(WIDTH)
    output_weights = rng.uniform(-output_width, output_width, WIDTH)
    initial = np.concatenate((hidden_weights, hidden_bias, output_weights, [0.0]))
    parameters, training_mse, validation_mse = _train(
        2.0 * x[training] - 1.0,
        y[training],
        2.0 * x[validation] - 1.0,
        y[validation],
        initial,
    )
    if not (
        np.isfinite(parameters).all()
        and np.isfinite(training_mse).all()
        and np.isfinite(validation_mse).all()
    ):
        raise FloatingPointError("neural trajectory contains nonfinite weights or losses")
    early_epoch, trigger_epoch = _checkpoint_epochs(validation_mse)
    return NeuralTrajectory(
        parameters=parameters,
        training_mse=training_mse,
        validation_mse=validation_mse,
        training_indices=training,
        validation_indices=validation,
        early_epoch=early_epoch,
        fixed_epoch=FIXED_EPOCH,
        patience_trigger_epoch=trigger_epoch,
    )


def fit_neural(x, y, *, neural_seed):
    """Fit both network estimators with the same model and training randomness."""
    trajectory = train_neural(x, y, neural_seed=neural_seed)
    tuning = {
        "early_epoch": trajectory.early_epoch,
        "fixed_epoch": trajectory.fixed_epoch,
        "patience_trigger_epoch": trajectory.patience_trigger_epoch,
        "early_validation_mse": float(trajectory.validation_mse[trajectory.early_epoch - 1]),
        "fixed_validation_mse": float(trajectory.validation_mse[trajectory.fixed_epoch - 1]),
        "early_training_mse": float(trajectory.training_mse[trajectory.early_epoch - 1]),
        "fixed_training_mse": float(trajectory.training_mse[trajectory.fixed_epoch - 1]),
    }

    def checkpoint_fit(epoch):
        parameters = trajectory.parameters[epoch - 1].copy()

        def predict(x):
            x = np.asarray(x, dtype=np.float64)
            flat = 2.0 * x.ravel() - 1.0
            return _predict(parameters, flat).reshape(x.shape)

        return Fit(predict=predict, tuning=tuning.copy(), status="ok", detail="")

    return {
        "neural_early": checkpoint_fit(trajectory.early_epoch),
        "neural_fixed": checkpoint_fit(trajectory.fixed_epoch),
    }
