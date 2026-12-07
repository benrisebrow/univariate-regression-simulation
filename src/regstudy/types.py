"""Shared estimator interface and reporting labels."""

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

METHOD_LABELS = {
    "linear": "Linear",
    "quadratic": "Quadratic",
    "cubic": "Cubic",
    "random_forest": "Random forest",
    "knn": "k-nearest neighbours",
    "local_linear": "Local linear",
    "isotonic": "Isotonic",
    "smoothing_spline": "Smoothing spline",
    "neural_early": "Neural, early",
    "neural_fixed": "Neural, fixed",
    "mean": "Training mean",
}
PRIMARY_METHODS = tuple(METHOD_LABELS)[:-1]
NEURAL_METHODS = ("neural_early", "neural_fixed")
METHODS = tuple(METHOD_LABELS)


@dataclass(frozen=True)
class Fit:
    """A fitted predictor and its training-only metadata."""

    predict: Callable[[np.ndarray], np.ndarray] | None
    tuning: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    detail: str = ""
