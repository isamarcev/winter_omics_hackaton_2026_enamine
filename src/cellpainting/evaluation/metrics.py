"""Metric registry.

The organizers' metric is the one thing guaranteed to be unknown until the
briefing. Adding it must not require touching a workflow, so metrics live in a
registry: write a function, decorate it, name it in the YAML.

    @register_metric("their_score")
    def their_score(prediction: Prediction) -> float:
        ...
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

from cellpainting.exceptions import EvaluationError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Prediction:
    """Everything a classification metric may look at.

    Attributes:
        truth: observed labels.
        predicted: predicted labels, aligned with ``truth``.
        probabilities: class probabilities, when the model provides them.
        classes: class order matching the probability columns.
    """

    truth: pd.Series
    predicted: np.ndarray
    probabilities: np.ndarray | None = None
    classes: list[str] | None = None


MetricFunction = Callable[[Prediction], Any]
METRICS: dict[str, MetricFunction] = {}


def register_metric(name: str) -> Callable[[MetricFunction], MetricFunction]:
    """Register a metric under a name usable from YAML."""

    def decorator(function: MetricFunction) -> MetricFunction:
        if name in METRICS:
            raise EvaluationError(f"Metric {name!r} is already registered")
        METRICS[name] = function
        return function

    return decorator


def compute_metrics(prediction: Prediction, names: list[str]) -> dict[str, Any]:
    """Evaluate the named metrics against a prediction.

    Raises:
        EvaluationError: a name is not in the registry.
    """
    unknown = [name for name in names if name not in METRICS]
    if unknown:
        raise EvaluationError(f"Unknown metrics {unknown}. Registered: {sorted(METRICS)}")
    return {name: METRICS[name](prediction) for name in names}


@register_metric("macro_f1")
def macro_f1(prediction: Prediction) -> float:
    """Unweighted mean F1 over classes; the default model-selection metric."""
    return float(f1_score(prediction.truth, prediction.predicted, average="macro"))


@register_metric("accuracy")
def accuracy(prediction: Prediction) -> float:
    """Share of correct predictions. Misleading on imbalanced labels."""
    return float(accuracy_score(prediction.truth, prediction.predicted))


@register_metric("balanced_accuracy")
def balanced_accuracy(prediction: Prediction) -> float:
    """Mean recall over classes."""
    return float(balanced_accuracy_score(prediction.truth, prediction.predicted))


@register_metric("average_precision")
def average_precision(prediction: Prediction) -> dict[str, float]:
    """One-vs-rest average precision per class; needs probabilities."""
    if prediction.probabilities is None or prediction.classes is None:
        raise EvaluationError("average_precision needs a model that predicts probabilities")
    return {
        label: float(
            average_precision_score(prediction.truth == label, prediction.probabilities[:, index])
        )
        for index, label in enumerate(prediction.classes)
    }


@register_metric("confusion")
def confusion(prediction: Prediction) -> list[list[int]]:
    """Confusion matrix in the model's class order."""
    labels = prediction.classes or sorted(set(prediction.truth))
    return confusion_matrix(prediction.truth, prediction.predicted, labels=labels).tolist()


@register_metric("support")
def support(prediction: Prediction) -> dict[str, int]:
    """Observed rows per class in the evaluated partition."""
    return {str(key): int(value) for key, value in prediction.truth.value_counts().items()}


@register_metric("classes")
def classes(prediction: Prediction) -> list[str]:
    """The class order used by the confusion matrix and the probabilities."""
    return list(prediction.classes or sorted(set(prediction.truth)))
