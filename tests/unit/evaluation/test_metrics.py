"""The metric registry."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cellpainting.evaluation.metrics import METRICS, Prediction, compute_metrics, register_metric
from cellpainting.exceptions import EvaluationError


def prediction() -> Prediction:
    return Prediction(truth=pd.Series(["a", "b", "a"]), predicted=np.array(["a", "b", "b"]))


def test_registered_metrics_are_computed_by_name():
    scores = compute_metrics(prediction(), ["macro_f1", "accuracy", "support"])
    assert scores["accuracy"] == pytest.approx(2 / 3)
    assert scores["support"] == {"a": 2, "b": 1}


def test_unknown_metric_lists_what_is_registered():
    with pytest.raises(EvaluationError, match="Unknown metrics"):
        compute_metrics(prediction(), ["their_secret_score"])


def test_a_new_metric_needs_one_function():
    @register_metric("always_one")
    def always_one(_: Prediction) -> float:
        return 1.0

    try:
        assert compute_metrics(prediction(), ["always_one"]) == {"always_one": 1.0}
    finally:
        METRICS.pop("always_one")


def test_average_precision_requires_probabilities():
    with pytest.raises(EvaluationError, match="probabilities"):
        compute_metrics(prediction(), ["average_precision"])
