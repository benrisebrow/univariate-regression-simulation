"""Full-sample diagnostic for the fixed multidimensional neural estimator."""

from dataclasses import dataclass

import numpy as np

from .multidim_neural import LONG_EPOCH, WIDE_WIDTH, _TRAINERS, _loss, _predict, _scale, prepare_neural
from .types import Fit


@dataclass(frozen=True)
class FullNeuralDesign:
    training_indices: np.ndarray
    training_x: np.ndarray
    initial: np.ndarray

    def fit(self, y):
        y = np.asarray(y, dtype=np.float64)
        if y.shape != (len(self.training_indices),):
            raise ValueError("Neural response must have one value per training row")
        training_y = y[self.training_indices]
        dimension = self.training_x.shape[1]
        trainer = _TRAINERS[dimension]
        parameters, output_bias = trainer(self.training_x, training_y, self.initial, LONG_EPOCH)
        if not (np.isfinite(parameters).all() and np.isfinite(output_bias)):
            raise FloatingPointError("neural fit produced nonfinite parameters")

        def predict(x):
            query = _scale(x)
            if query.ndim != 2 or query.shape[1] != dimension:
                raise ValueError(f"Neural predictor expects {dimension} input coordinates")
            return _predict(query, parameters, output_bias)

        return Fit(predict=predict, tuning={
            "hidden_units": WIDE_WIDTH,
            "epochs": LONG_EPOCH,
            "training_count": len(self.training_indices),
            "validation_count": 0,
            "training_mse": _loss(self.training_x, training_y, parameters, output_bias),
        })


def prepare_full_neural(x, seed):
    """Reuse the original permutation and initial state, then fit all rows."""
    split = prepare_neural(x, seed)
    return FullNeuralDesign(
        training_indices=np.concatenate((split.training_indices, split.validation_indices)),
        training_x=np.concatenate((split.training_x, split.validation_x)),
        initial=split.initial,
    )
