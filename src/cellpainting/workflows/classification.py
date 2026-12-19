"""Supervised classification workflow.

Trains candidate models on a group-disjoint split and reports on a holdout that
is touched exactly once. The model bundle it saves can be replayed by the
``predict`` task.
"""

from __future__ import annotations

import logging

from cellpainting.models.training import train
from cellpainting.workflows.base import WorkflowContext, WorkflowResult, register_workflow

logger = logging.getLogger(__name__)


@register_workflow("classification")
def run(context: WorkflowContext) -> WorkflowResult:
    """Train, select and evaluate a classifier, saving every artifact."""
    config = context.config
    result = train(context.table, config.classification, config.preprocessing, config.seed)

    context.run.model("model", (result.preprocessor, result.model))
    context.run.table("predictions.csv", result.predictions)
    context.run.table("splits.csv", result.splits)
    context.run.json("split-verification", result.verification)

    return WorkflowResult(
        metrics=result.metrics,
        processed=result.preprocessor.apply(context.table),
        preprocessor=result.preprocessor,
        notes=(
            f"Group-disjoint split on {config.classification.group}, model selected on "
            f"validation {config.classification.selection_metric}, holdout scored once."
        ),
        sidecars={"split_file": config.classification.split_file},
    )
