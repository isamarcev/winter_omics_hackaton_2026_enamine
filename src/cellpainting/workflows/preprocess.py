"""Preprocessing-only workflow.

Fits selection and normalization against the configured reference and writes
the processed profiles. This is the workflow to run first on data nobody has
seen before: it produces QC, figures and a feature list without committing to
a task.
"""

from __future__ import annotations

import logging

from cellpainting.preprocessing.pipeline import Preprocessor, reference_rows
from cellpainting.workflows.base import WorkflowContext, WorkflowResult, register_workflow

logger = logging.getLogger(__name__)


@register_workflow("preprocess")
def run(context: WorkflowContext) -> WorkflowResult:
    """Fit preprocessing and export the processed table."""
    preprocessor = fit_preprocessor(context)
    return WorkflowResult(
        metrics={"preprocessing": preprocessor.summary()},
        processed=preprocessor.apply(context.table),
        preprocessor=preprocessor,
        notes=(
            "Exploratory preprocessing. Reference scope: "
            f"{context.config.preprocessing.normalization.scope}."
        ),
        sidecars={"transform_file": context.config.preprocessing.transform_file},
    )


def fit_preprocessor(context: WorkflowContext):
    """Reuse a saved preprocessor when configured, otherwise fit a new one.

    Shared with the retrieval workflow: reusing the transform from an earlier
    run is how you compare two datasets on the same footing.
    """
    from cellpainting.preprocessing.pipeline import FittedPreprocessor

    settings = context.config.preprocessing
    if settings.transform_file:
        logger.info("reusing preprocessor %s", settings.transform_file)
        return FittedPreprocessor.load(settings.transform_file)
    return Preprocessor(settings).fit(reference_rows(context.table, settings))
