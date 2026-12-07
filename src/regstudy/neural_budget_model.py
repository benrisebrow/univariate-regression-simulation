"""Shared neural trajectories for the width and training-budget follow-up."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from .neural import (
    ADAM_EPSILON,
    BETA1,
    BETA2,
    FIXED_EPOCH as SHORT_EPOCH,
    LEARNING_RATE,
    MIN_IMPROVEMENT,
    WIDTH as NARROW_WIDTH,
    _active_bounds,
    _mse,
    _residual_sums,
)
from .types import Fit


WIDE_WIDTH = 128
LONG_EPOCH = 1600
PATIENCE = 160
CHECKPOINT_EPOCHS = (SHORT_EPOCH, 400, 800, LONG_EPOCH)
METHOD_SPECS = {
    "neural_early": (WIDE_WIDTH, LONG_EPOCH),
    "neural_fixed": (WIDE_WIDTH, LONG_EPOCH),
    "wide_short": (WIDE_WIDTH, SHORT_EPOCH),
    "narrow_long": (NARROW_WIDTH, LONG_EPOCH),
}


@dataclass(frozen=True)
class BudgetTrajectory:
    width: int
    parameters: np.ndarray
    training_mse: np.ndarray
    validation_mse: np.ndarray
    training_indices: np.ndarray
    validation_indices: np.ndarray


@njit(cache=True)
def _segments(parameters, width):
    """Convert the current network to affine pieces on the real line."""
    knots = np.empty(width)
    slope_changes = np.empty(width)
    intercept_changes = np.empty(width)
    base_slope = 0.0
    base_intercept = parameters[-1]
    for unit in range(width):
        weight = parameters[unit]
        bias = parameters[width + unit]
        output_weight = parameters[2 * width + unit]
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
    slopes = np.empty(width + 1)
    intercepts = np.empty(width + 1)
    slopes[0] = base_slope
    intercepts[0] = base_intercept
    for piece, unit in enumerate(order, 1):
        slopes[piece] = slopes[piece - 1] + slope_changes[unit]
        intercepts[piece] = intercepts[piece - 1] + intercept_changes[unit]
    return knots[order], slopes, intercepts


@njit(cache=True)
def _predict_segments(x, knots, slopes, intercepts):
    result = np.empty(x.size)
    for index in range(x.size):
        piece = np.searchsorted(knots, x[index], side="right")
        result[index] = slopes[piece] * x[index] + intercepts[piece]
    return result


@njit(cache=True)
def _gradient(sorted_x, parameters, width, residual_sum, weighted_residual_sum):
    gradient = np.empty(parameters.size)
    factor = 2.0 / sorted_x.size
    for unit in range(width):
        weight = parameters[unit]
        bias = parameters[width + unit]
        output_weight = parameters[2 * width + unit]
        lo, hi = _active_bounds(sorted_x, weight, bias)
        residual = residual_sum[hi] - residual_sum[lo]
        weighted_residual = weighted_residual_sum[hi] - weighted_residual_sum[lo]
        gradient[unit] = factor * output_weight * weighted_residual
        gradient[width + unit] = factor * output_weight * residual
        gradient[2 * width + unit] = factor * (weight * weighted_residual + bias * residual)
    gradient[-1] = factor * residual_sum[-1]
    return gradient


@njit(cache=True)
def _train(train_x, train_y, validation_x, validation_y, initial, width, epochs):
    parameters = initial.copy()
    history = np.empty((epochs, parameters.size))
    training_mse = np.empty(epochs)
    validation_mse = np.empty(epochs)
    first_moment = np.zeros(parameters.size)
    second_moment = np.zeros(parameters.size)
    beta1_power = 1.0
    beta2_power = 1.0
    knots, slopes, intercepts = _segments(parameters, width)
    _, residual_sum, weighted_residual_sum = _residual_sums(
        train_x, train_y, knots, slopes, intercepts
    )
    for epoch in range(epochs):
        gradient = _gradient(train_x, parameters, width, residual_sum, weighted_residual_sum)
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
        knots, slopes, intercepts = _segments(parameters, width)
        loss, residual_sum, weighted_residual_sum = _residual_sums(
            train_x, train_y, knots, slopes, intercepts
        )
        training_mse[epoch] = loss
        validation_mse[epoch] = _mse(validation_x, validation_y, knots, slopes, intercepts)
        history[epoch] = parameters
    return history, training_mse, validation_mse


def _checkpoint_epochs(validation_mse):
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


def train_budget_trajectory(x, y, *, neural_seed, width, epochs):
    """Record one deterministic trajectory from the original split and draw policy."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rng = np.random.default_rng(neural_seed)
    permutation = rng.permutation(x.size)
    training_size = 4 * x.size // 5
    training = permutation[:training_size]
    validation = permutation[training_size:]
    training = training[np.argsort(x[training], kind="stable")]
    validation = validation[np.argsort(x[validation], kind="stable")]
    hidden_weights = rng.uniform(-np.sqrt(6.0), np.sqrt(6.0), width)
    hidden_bias = -hidden_weights * rng.uniform(-1.0, 1.0, width)
    output_width = 1.0 / np.sqrt(width)
    output_weights = rng.uniform(-output_width, output_width, width)
    initial = np.concatenate((hidden_weights, hidden_bias, output_weights, [0.0]))
    parameters, training_mse, validation_mse = _train(
        2.0 * x[training] - 1.0,
        y[training],
        2.0 * x[validation] - 1.0,
        y[validation],
        initial,
        width,
        epochs,
    )
    if not (
        np.isfinite(parameters).all()
        and np.isfinite(training_mse).all()
        and np.isfinite(validation_mse).all()
    ):
        raise FloatingPointError("neural trajectory contains nonfinite weights or losses")
    return BudgetTrajectory(
        width=width,
        parameters=parameters,
        training_mse=training_mse,
        validation_mse=validation_mse,
        training_indices=training,
        validation_indices=validation,
    )


def _checkpoint_fit(trajectory, epoch, tuning):
    knots, slopes, intercepts = _segments(trajectory.parameters[epoch - 1], trajectory.width)

    def predict(x):
        x = np.asarray(x, dtype=np.float64)
        flat = 2.0 * x.ravel() - 1.0
        return _predict_segments(flat, knots, slopes, intercepts).reshape(x.shape)

    return Fit(predict=predict, tuning=tuning)


def fit_budget_neural(x, y, *, neural_seed, method_names=None):
    """Fit the requested checkpoints, training at most once for each width."""
    methods = tuple(METHOD_SPECS) if method_names is None else tuple(method_names)
    by_width = {}
    for method in methods:
        width, _ = METHOD_SPECS[method]
        by_width.setdefault(width, []).append(method)

    fits = {}
    for width, group in by_width.items():
        horizon = max(METHOD_SPECS[method][1] for method in group)
        try:
            trajectory = train_budget_trajectory(x, y, neural_seed=neural_seed, width=width, epochs=horizon)
        except (ValueError, ArithmeticError, RuntimeError) as error:
            fits.update({method: Fit(None, status="fit_error", detail=f"{type(error).__name__}: {error}")
                         for method in group})
            continue
        recorded = [epoch for epoch in CHECKPOINT_EPOCHS if epoch <= horizon]
        checkpoints = {
            "width": width,
            "checkpoint_training_mse": {str(e): float(trajectory.training_mse[e - 1]) for e in recorded},
            "checkpoint_validation_mse": {str(e): float(trajectory.validation_mse[e - 1]) for e in recorded},
        }
        stopping = {}
        if "neural_early" in group or "neural_fixed" in group:
            early_epoch, trigger = _checkpoint_epochs(trajectory.validation_mse)
            stopping = {
                "early_epoch": early_epoch,
                "fixed_epoch": LONG_EPOCH,
                "patience_trigger_epoch": trigger,
                "early_training_mse": float(trajectory.training_mse[early_epoch - 1]),
                "fixed_training_mse": float(trajectory.training_mse[LONG_EPOCH - 1]),
                "early_validation_mse": float(trajectory.validation_mse[early_epoch - 1]),
                "fixed_validation_mse": float(trajectory.validation_mse[LONG_EPOCH - 1]),
            }
        for method in group:
            epoch = stopping["early_epoch"] if method == "neural_early" else METHOD_SPECS[method][1]
            tuning = {
                **checkpoints,
                "epoch": epoch,
                "training_mse": float(trajectory.training_mse[epoch - 1]),
                "validation_mse": float(trajectory.validation_mse[epoch - 1]),
            }
            if method in ("neural_early", "neural_fixed"):
                tuning.update(stopping)
            fits[method] = _checkpoint_fit(trajectory, epoch, tuning)
    return {method: fits[method] for method in methods}
