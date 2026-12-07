"""Fixed one-hidden-layer regression network on a multidimensional cube."""

from dataclasses import dataclass

import numpy as np
from numba import literally, njit

from .neural import ADAM_EPSILON, BETA1, BETA2, LEARNING_RATE
from .neural_budget_model import LONG_EPOCH, WIDE_WIDTH
from .types import Fit


_VECTORIZED_ARITHMETIC = {"reassoc", "contract", "nsz"}


@njit(inline="always")
def _coordinates(x, i, dimension):
    x0 = x[i, 0]
    x1 = x[i, 1]
    x2 = x[i, 2] if dimension >= 3 else 0.0
    x3 = x[i, 3] if dimension >= 5 else 0.0
    x4 = x[i, 4] if dimension >= 5 else 0.0
    return x0, x1, x2, x3, x4


@njit(inline="always")
def _relu(parameters, unit, x0, x1, x2, x3, x4, dimension):
    value = parameters[dimension, unit] + x0 * parameters[0, unit]
    value += x1 * parameters[1, unit]
    if dimension >= 3:
        value += x2 * parameters[2, unit]
    if dimension >= 5:
        value += x3 * parameters[3, unit]
        value += x4 * parameters[4, unit]
    return max(value, 0.0)


@njit(cache=True, fastmath=_VECTORIZED_ARITHMETIC)
def _train(x, y, initial, dimension, epochs):
    """Fuse the forward and gradient passes, keeping their working arrays in cache."""
    dimension = literally(dimension)
    parameters = initial.copy()
    gradient = np.empty_like(parameters)
    first_moment = np.zeros_like(parameters)
    second_moment = np.zeros_like(parameters)
    activation = np.empty(WIDE_WIDTH)
    factor = 2.0 / len(x)
    output_bias = 0.0
    bias_first_moment = 0.0
    bias_second_moment = 0.0
    beta1_power = 1.0
    beta2_power = 1.0
    for _ in range(epochs):
        gradient.fill(0.0)
        bias_gradient = 0.0
        # Contiguous hidden units let each short loop vectorize. Gradients are
        # summed across the entire training sample before the one Adam update.
        for i in range(len(x)):
            x0, x1, x2, x3, x4 = _coordinates(x, i, dimension)
            prediction = 0.0
            for unit in range(WIDE_WIDTH):
                value = _relu(parameters, unit, x0, x1, x2, x3, x4, dimension)
                activation[unit] = value
                prediction += value * parameters[dimension + 1, unit]
            residual = factor * (prediction + output_bias - y[i])
            bias_gradient += residual
            for unit in range(WIDE_WIDTH):
                value = activation[unit]
                gradient[dimension + 1, unit] += residual * value
                # At a ReLU kink, take the zero derivative as in the original.
                delta = residual * parameters[dimension + 1, unit] if value > 0.0 else 0.0
                gradient[dimension, unit] += delta
                gradient[0, unit] += delta * x0
                gradient[1, unit] += delta * x1
                if dimension >= 3:
                    gradient[2, unit] += delta * x2
                if dimension >= 5:
                    gradient[3, unit] += delta * x3
                    gradient[4, unit] += delta * x4

        beta1_power *= BETA1
        beta2_power *= BETA2
        bias_first_moment = BETA1 * bias_first_moment + (1.0 - BETA1) * bias_gradient
        bias_second_moment = BETA2 * bias_second_moment + (1.0 - BETA2) * bias_gradient**2
        bias_mean = bias_first_moment / (1.0 - beta1_power)
        bias_variance = bias_second_moment / (1.0 - beta2_power)
        output_bias -= LEARNING_RATE * bias_mean / (np.sqrt(bias_variance) + ADAM_EPSILON)
        for row in range(dimension + 2):
            for unit in range(WIDE_WIDTH):
                change = gradient[row, unit]
                mean = BETA1 * first_moment[row, unit] + (1.0 - BETA1) * change
                variance = BETA2 * second_moment[row, unit] + (1.0 - BETA2) * change**2
                first_moment[row, unit] = mean
                second_moment[row, unit] = variance
                corrected_mean = mean / (1.0 - beta1_power)
                corrected_variance = variance / (1.0 - beta2_power)
                parameters[row, unit] -= (
                    LEARNING_RATE * corrected_mean / (np.sqrt(corrected_variance) + ADAM_EPSILON)
                )
    return parameters, output_bias


# These wrappers bind dimensions at compile time. Dimension checks disappear
# from the inner loops and Python never needs to dispatch a Numba literal.
@njit(cache=True)
def _train_d2(x, y, initial, epochs):
    return _train(x, y, initial, 2, epochs)


@njit(cache=True)
def _train_d3(x, y, initial, epochs):
    return _train(x, y, initial, 3, epochs)


@njit(cache=True)
def _train_d5(x, y, initial, epochs):
    return _train(x, y, initial, 5, epochs)


_TRAINERS = {2: _train_d2, 3: _train_d3, 5: _train_d5}


@njit(cache=True, fastmath=_VECTORIZED_ARITHMETIC)
def _predict(x, parameters, output_bias):
    dimension = x.shape[1]
    result = np.empty(len(x))
    for i in range(len(x)):
        x0, x1, x2, x3, x4 = _coordinates(x, i, dimension)
        prediction = 0.0
        for unit in range(WIDE_WIDTH):
            value = _relu(parameters, unit, x0, x1, x2, x3, x4, dimension)
            prediction += value * parameters[dimension + 1, unit]
        result[i] = prediction + output_bias
    return result


@dataclass(frozen=True)
class NeuralDesign:
    training_indices: np.ndarray
    validation_indices: np.ndarray
    training_x: np.ndarray
    validation_x: np.ndarray
    initial: np.ndarray

    def fit(self, y):
        """Fit one response vector using this reusable split and initialization."""
        y = np.asarray(y, dtype=np.float64)
        training_y = y[self.training_indices]
        validation_y = y[self.validation_indices]
        dimension = self.training_x.shape[1]
        parameters, output_bias = _TRAINERS[dimension](self.training_x, training_y, self.initial, LONG_EPOCH)
        if not (np.isfinite(parameters).all() and np.isfinite(output_bias)):
            raise FloatingPointError("neural fit produced nonfinite parameters")
        training_mse = _loss(self.training_x, training_y, parameters, output_bias)
        validation_mse = _loss(self.validation_x, validation_y, parameters, output_bias)

        def predict(x):
            query = _scale(x)
            if query.ndim != 2 or query.shape[1] != dimension:
                raise ValueError(f"Neural predictor expects {dimension} input coordinates")
            return _predict(query, parameters, output_bias)

        return Fit(predict=predict, tuning={
            "hidden_units": WIDE_WIDTH,
            "epochs": LONG_EPOCH,
            "training_count": len(self.training_indices),
            "validation_count": len(self.validation_indices),
            "training_mse": training_mse,
            "validation_mse": validation_mse,
        })


def _loss(x, y, parameters, output_bias):
    residual = _predict(x, parameters, output_bias) - y
    loss = float(np.mean(residual**2))
    if not np.isfinite(loss):
        raise FloatingPointError("neural fit produced nonfinite loss")
    return loss


def _scale(x):
    return np.ascontiguousarray(2.0 * np.asarray(x, dtype=np.float64) - 1.0)


def _initial_parameters(rng, dimension):
    bound = np.sqrt(6.0 / dimension)
    weight = rng.uniform(-bound, bound, size=(WIDE_WIDTH, dimension))
    anchors = rng.uniform(-1.0, 1.0, size=(WIDE_WIDTH, dimension))
    bias = -np.sum(weight * anchors, axis=1)
    output_bound = 1.0 / np.sqrt(WIDE_WIDTH)
    output_weight = rng.uniform(-output_bound, output_bound, size=WIDE_WIDTH)
    return np.vstack((weight.T, bias, output_weight))


def prepare_neural(x, seed):
    """Prepare the scaled inputs and repeatable 80/20 split for matched responses."""
    x = _scale(x)
    if x.ndim != 2 or x.shape[1] not in _TRAINERS or len(x) < 2:
        raise ValueError("Neural regression needs at least two rows with 2, 3, or 5 coordinates")
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(x))
    count = 4 * len(x) // 5
    training = permutation[:count]
    validation = permutation[count:]
    return NeuralDesign(
        training_indices=training,
        validation_indices=validation,
        training_x=x[training],
        validation_x=x[validation],
        initial=_initial_parameters(rng, x.shape[1]),
    )


def fit_multidim_neural(x, y, *, seed):
    return prepare_neural(x, seed).fit(y)
