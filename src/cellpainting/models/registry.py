"""Model registry.

Adding a candidate model is one function and one decorator; listing it in
``classification.models`` puts it in the comparison. Nothing else changes.

    @register_model("gradient_boosting")
    def gradient_boosting(seed: int) -> ClassifierMixin:
        return HistGradientBoostingClassifier(random_state=seed)
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from cellpainting.exceptions import ConfigError

logger = logging.getLogger(__name__)

ModelBuilder = Callable[[int], Any]
MODELS: dict[str, ModelBuilder] = {}

FOREST_TREES = 64
LOGISTIC_ITERATIONS = 500
DEFAULT_NEIGHBORS = 5


def register_model(name: str) -> Callable[[ModelBuilder], ModelBuilder]:
    """Register a model builder under a name usable from YAML."""

    def decorator(builder: ModelBuilder) -> ModelBuilder:
        if name in MODELS:
            raise ConfigError(f"Model {name!r} is already registered")
        MODELS[name] = builder
        return builder

    return decorator


def build_models(
    names: list[str], seed: int, parameters: dict[str, dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Instantiate the named models, applying per-model overrides from the config.

    Raises:
        ConfigError: an unknown model name, or an override for a model that is
            not part of this run.
    """
    unknown = [name for name in names if name not in MODELS]
    if unknown:
        raise ConfigError(f"Unknown models {unknown}. Registered: {sorted(MODELS)}")
    models = {name: MODELS[name](seed) for name in names}
    for name, overrides in (parameters or {}).items():
        if name not in models:
            raise ConfigError(
                f"Parameters given for {name!r}, which is not in classification.models"
            )
        models[name].set_params(**overrides)
    return models


@register_model("dummy")
def dummy(seed: int) -> Any:
    """Predicts the most frequent class. The floor every other model must beat."""
    return DummyClassifier(strategy="most_frequent")


@register_model("logistic")
def logistic(seed: int) -> Any:
    """Linear baseline, usually the one to beat on well-level profiles."""
    return LogisticRegression(max_iter=LOGISTIC_ITERATIONS, class_weight="balanced")


@register_model("knn")
def knn(seed: int) -> Any:
    """Nearest neighbours; close in spirit to replicate retrieval."""
    return KNeighborsClassifier(n_neighbors=DEFAULT_NEIGHBORS)


@register_model("forest")
def forest(seed: int) -> Any:
    """Random forest; tolerates correlated morphology features."""
    return RandomForestClassifier(
        n_estimators=FOREST_TREES, random_state=seed, class_weight="balanced"
    )
