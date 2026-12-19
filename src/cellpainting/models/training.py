"""Supervised training on a group-disjoint split.

Order matters here and is the whole point of the module:

1. split by group, before anything is fitted;
2. fit preprocessing on the training rows only;
3. select a model on validation;
4. touch the test partition exactly once, at the end.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd

from cellpainting.config import ClassificationConfig, PreprocessingConfig
from cellpainting.contracts import ProfileTable
from cellpainting.evaluation.metrics import Prediction, compute_metrics
from cellpainting.evaluation.splits import assign_splits, load_split_file, split_verification
from cellpainting.exceptions import EvaluationError, WorkflowError
from cellpainting.models.registry import build_models
from cellpainting.preprocessing.pipeline import FittedPreprocessor, Preprocessor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingResult:
    """Everything a classification run needs to write out."""

    preprocessor: FittedPreprocessor
    model: Any
    model_name: str
    metrics: dict[str, Any]
    predictions: pd.DataFrame
    splits: pd.DataFrame
    verification: dict[str, object]


def train(
    table: ProfileTable,
    config: ClassificationConfig,
    preprocessing: PreprocessingConfig,
    seed: int = 42,
) -> TrainingResult:
    """Train candidate models, select on validation and report on the holdout.

    Args:
        table: well-level profiles with labels.
        config: target, grouping, candidate models and metrics.
        preprocessing: feature selection and normalization settings.
        seed: random seed for the split and the models.

    Raises:
        WorkflowError: the target is not declared in the schema, or the group
            column is a feature.
    """
    _check_columns(table, config)
    labelled = table.subset(table.frame[config.target].notna())
    split = _assign(labelled, config, seed)

    training = labelled.subset(split == "train")
    preprocessor = Preprocessor(preprocessing).fit(
        _fit_rows(table, training, config, preprocessing)
    )

    features = preprocessor.apply(training)
    models = build_models(config.models, seed, config.model_parameters)
    validation = labelled.subset(split == "validation")
    validation_scores = _select_model(models, features, training, validation, preprocessor, config)

    model_name = max(validation_scores, key=lambda name: validation_scores[name])
    model = models[model_name]
    logger.info("selected model %s on validation %s", model_name, config.selection_metric)

    test = labelled.subset(split == "test")
    prediction = _predict(model, preprocessor, test, config.target)
    metrics = {
        f"validation_{config.selection_metric}": validation_scores,
        "selected_model": model_name,
        **compute_metrics(prediction, config.metrics),
    }
    splits = labelled.frame[["sample_id", config.group]].assign(split=split.to_numpy())
    return TrainingResult(
        preprocessor=preprocessor,
        model=model,
        model_name=model_name,
        metrics=metrics,
        predictions=test.frame[["sample_id", config.target]].assign(
            prediction=prediction.predicted
        ),
        splits=splits,
        verification=split_verification(labelled.frame, split, config.group),
    )


def _check_columns(table: ProfileTable, config: ClassificationConfig) -> None:
    """The target must be a declared target and the group must be metadata."""
    if config.target not in table.targets:
        raise WorkflowError(f"Target {config.target!r} is not in schema.targets {table.targets}")
    if config.group in table.features:
        raise WorkflowError(f"Group column {config.group!r} must be metadata, not a feature")
    if config.group not in table.frame:
        raise WorkflowError(f"Group column {config.group!r} is missing from the input")


def _assign(labelled: ProfileTable, config: ClassificationConfig, seed: int) -> pd.Series:
    """Use the organizers' split when supplied, otherwise build one."""
    if config.split_file:
        return load_split_file(
            config.split_file,
            labelled.frame.sample_id,
            labelled.frame[config.group],
            labelled.frame[config.target],
        )
    return assign_splits(
        labelled.frame,
        config.target,
        config.group,
        seed,
        config.test_folds,
        config.validation_folds,
    )


def _fit_rows(
    table: ProfileTable,
    training: ProfileTable,
    config: ClassificationConfig,
    preprocessing: PreprocessingConfig,
) -> ProfileTable:
    """Rows the preprocessor may see: training rows, plus controls when needed.

    ``control_mad`` normalizes against the controls of each plate, so the
    controls of the training plates have to be available. They carry no label
    and no group, so they cannot leak an answer.
    """
    if preprocessing.normalization.strategy != "control_mad":
        return training
    frame = table.frame
    control_rows = (
        frame.control_type.eq(preprocessing.normalization.negative_control)
        & frame[config.target].isna()
        & frame[config.group].isna()
        & frame.plate_id.isin(training.frame.plate_id)
    )
    combined = pd.concat([training.frame, frame[control_rows]], ignore_index=True)
    logger.info(
        "added %d training-plate controls to the preprocessing fit", int(control_rows.sum())
    )
    return ProfileTable(combined, table.features, table.level, table.targets)


def _select_model(
    models: dict[str, Any],
    features: pd.DataFrame,
    training: ProfileTable,
    validation: ProfileTable,
    preprocessor: FittedPreprocessor,
    config: ClassificationConfig,
) -> dict[str, float]:
    """Fit every candidate on training rows and score it on validation."""
    validation_features = preprocessor.apply(validation)
    scores: dict[str, float] = {}
    for name, model in models.items():
        model.fit(features, training.frame[config.target])
        prediction = Prediction(
            truth=validation.frame[config.target], predicted=model.predict(validation_features)
        )
        score = compute_metrics(prediction, [config.selection_metric])[config.selection_metric]
        if not isinstance(score, (int, float)):
            raise EvaluationError(
                f"Metric {config.selection_metric!r} returns {type(score).__name__}; "
                "model selection needs a single number"
            )
        scores[name] = float(score)
    return scores


def _predict(
    model: Any, preprocessor: FittedPreprocessor, table: ProfileTable, target: str
) -> Prediction:
    """Predict on a held-out table, keeping probabilities when available."""
    features = preprocessor.apply(table)
    probabilities = model.predict_proba(features) if hasattr(model, "predict_proba") else None
    classes = model.classes_.tolist() if hasattr(model, "classes_") else None
    return Prediction(
        truth=table.frame[target],
        predicted=model.predict(features),
        probabilities=probabilities,
        classes=classes,
    )
