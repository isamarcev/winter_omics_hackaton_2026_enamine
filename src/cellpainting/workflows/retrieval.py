"""Replicate retrieval workflow.

Asks one question: does another well of the same condition rank at the top?
A high score means the assay and the preprocessing preserve a reproducible
signal. It does not mean anything about mechanism.
"""

from __future__ import annotations

import logging

from cellpainting.evaluation.retrieval import retrieve
from cellpainting.exceptions import WorkflowError
from cellpainting.preprocessing.pipeline import treatment_rows
from cellpainting.workflows.base import WorkflowContext, WorkflowResult, register_workflow
from cellpainting.workflows.preprocess import fit_preprocessor

logger = logging.getLogger(__name__)


@register_workflow("retrieval")
def run(context: WorkflowContext) -> WorkflowResult:
    """Rank replicates under every configured policy."""
    if context.table.level != "well":
        raise WorkflowError("Replicate retrieval needs well-level profiles")
    config = context.config
    preprocessor = fit_preprocessor(context)

    treated = treatment_rows(context.table, config.preprocessing)
    treated_features = preprocessor.apply(treated)
    metrics: dict[str, object] = {}
    for policy in config.retrieval.policies:
        result = retrieve(treated_features, treated.frame, config.retrieval, policy)
        metrics[policy] = result.metrics
        context.run.table(f"{policy}-neighbors", result.neighbors)

    return WorkflowResult(
        metrics=metrics,
        processed=preprocessor.apply(context.table),
        preprocessor=preprocessor,
        notes=(
            f"Reference scope: {config.preprocessing.normalization.scope}. "
            "Condition matches describe replicate recovery, not mechanism."
        ),
        sidecars={"transform_file": config.preprocessing.transform_file},
    )
