"""Workflows: one module per task, registered by name.

A new task after the briefing is a new module here plus one decorator. No
existing workflow has to change, and neither does the CLI.
"""

from cellpainting.workflows import (  # noqa: F401
    classification,
    compare,
    moa,
    moa_reference,
    predict,
    preprocess,
    retrieval,
    warmup,
)
from cellpainting.workflows.base import WORKFLOWS, WorkflowContext, WorkflowResult

__all__ = ["WORKFLOWS", "WorkflowContext", "WorkflowResult"]
