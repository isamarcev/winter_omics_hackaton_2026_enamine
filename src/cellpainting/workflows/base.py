"""The contract every workflow implements."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from cellpainting.config import Config
from cellpainting.contracts import ProfileTable
from cellpainting.exceptions import WorkflowError
from cellpainting.preprocessing.pipeline import FittedPreprocessor
from cellpainting.reporting.artifacts import RunDir


@dataclass(frozen=True)
class WorkflowContext:
    """Everything a workflow is given.

    Attributes:
        config: the validated configuration for this run.
        raw: the table as loaded, before aggregation.
        table: profiles at well level, ready to model.
        run: the directory this run writes to.
        model_path: a previously saved bundle, for inference runs.
    """

    config: Config
    raw: ProfileTable
    table: ProfileTable
    run: RunDir
    model_path: str | None = None


@dataclass(frozen=True)
class WorkflowResult:
    """What a workflow hands back to the runner.

    Attributes:
        metrics: numbers written to ``metrics.json`` and the report.
        processed: normalized features aligned with ``context.table``.
        preprocessor: the fitted preprocessing, saved for reuse.
        notes: one or two sentences for the report, in plain words.
        sidecars: auxiliary files this run depended on, hashed for provenance.
        figures: task-specific figures the workflow already wrote; the report
            embeds them before the standard QC set and needs to know nothing
            about what they show.
    """

    metrics: dict[str, Any]
    processed: pd.DataFrame
    preprocessor: FittedPreprocessor
    notes: str = ""
    sidecars: dict[str, str | None] = field(default_factory=dict)
    figures: list[Path] = field(default_factory=list)


WorkflowFunction = Callable[[WorkflowContext], WorkflowResult]
WORKFLOWS: dict[str, WorkflowFunction] = {}


def register_workflow(name: str) -> Callable[[WorkflowFunction], WorkflowFunction]:
    """Register a workflow under the name used in ``task:``."""

    def decorator(function: WorkflowFunction) -> WorkflowFunction:
        if name in WORKFLOWS:
            raise WorkflowError(f"Workflow {name!r} is already registered")
        WORKFLOWS[name] = function
        return function

    return decorator


def get_workflow(name: str) -> WorkflowFunction:
    """Look up a workflow, listing the alternatives when the name is wrong."""
    if name not in WORKFLOWS:
        raise WorkflowError(f"Unknown task {name!r}. Available: {sorted(WORKFLOWS)}")
    return WORKFLOWS[name]
