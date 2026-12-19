"""Inference workflow.

Replays a saved bundle on a new table. The preprocessing travels with the
model, so the new data is normalized exactly as the training data was.
"""

from __future__ import annotations

import logging

import joblib

from cellpainting.exceptions import WorkflowError
from cellpainting.preprocessing.pipeline import FittedPreprocessor
from cellpainting.workflows.base import WorkflowContext, WorkflowResult, register_workflow

logger = logging.getLogger(__name__)


@register_workflow("predict")
def run(context: WorkflowContext) -> WorkflowResult:
    """Predict labels for every row of the input table."""
    if not context.model_path:
        raise WorkflowError("predict requires --model pointing at a saved bundle")
    preprocessor, model = _load_bundle(context.model_path)
    features = preprocessor.apply(context.table)
    predictions = context.table.frame[["sample_id"]].assign(prediction=model.predict(features))
    context.run.table("predictions.csv", predictions)
    logger.info("predicted %d rows", len(predictions))
    return WorkflowResult(
        metrics={"rows": len(predictions), "model": type(model).__name__},
        processed=features,
        preprocessor=preprocessor,
        notes="Inference with a saved bundle. No evaluation is possible without labels.",
        sidecars={"model": context.model_path},
    )


def _load_bundle(path: str) -> tuple[FittedPreprocessor, object]:
    """Load a ``(preprocessor, model)`` pair written by a classification run.

    Only load bundles this team produced: joblib unpickles arbitrary objects.
    """
    bundle = joblib.load(path)
    if not (isinstance(bundle, tuple) and len(bundle) == 2):
        raise WorkflowError(f"{path} does not contain a (preprocessor, model) bundle")
    preprocessor, model = bundle
    if not isinstance(preprocessor, FittedPreprocessor):
        raise WorkflowError(f"{path} has no fitted preprocessor")
    return preprocessor, model
