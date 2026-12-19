"""The human-readable summary written next to every run."""

from __future__ import annotations

import json
from typing import Any

from cellpainting.config import Config
from cellpainting.contracts import QCReport

CAVEAT = (
    "PCA and UMAP are exploratory. A morphological difference is not evidence of a "
    "mechanism, a target or an effect in a patient."
)


def build_report(
    config: Config,
    qc: QCReport,
    metrics: dict[str, Any],
    preprocessing_summary: dict[str, Any],
    notes: str,
) -> str:
    """Compose ``report.md``: what ran, on what, and what came out."""
    lines = [
        f"# {config.source} — {config.task}",
        "",
        f"Input: `{config.input}`  ",
        f"Rows: {qc.summary['rows']}, features in: {qc.summary['features']}, "
        f"features kept: {preprocessing_summary.get('kept', 'n/a')}  ",
        f"Flagged rows: {len(qc.flagged_rows)}, all-missing rows: {len(qc.failed_rows)}",
        "",
        "## What this run did",
        "",
        notes or "No notes.",
        "",
        CAVEAT,
        "",
        "## Metrics",
        "",
        "```json",
        json.dumps(metrics, indent=2, default=str),
        "```",
        "",
        "## Where to look next",
        "",
        "- `config.json` — the resolved configuration, including every default",
        "- `qc.json` and `feature-stats.csv` — data quality before any fitting",
        "- `selection.json` — which features survived and why the others did not",
        "- `provenance.json` — input hash, package versions, runtime",
        "",
    ]
    return "\n".join(lines)
