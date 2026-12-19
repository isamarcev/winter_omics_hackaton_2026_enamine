"""The human-readable summary written next to every run."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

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
    artifacts: Mapping[str, Sequence[str]] | None = None,
) -> str:
    """Compose ``report.md``: what ran, on what, and what came out.

    Args:
        config: the resolved configuration of this run.
        qc: the quality report produced before fitting.
        metrics: whatever the workflow returned, of any shape.
        preprocessing_summary: the fitted preprocessor's summary.
        notes: the workflow's plain-language note.
        artifacts: files of this run per subfolder, relative to the run
            directory; linked from the report when given.
    """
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
        "- `report.html` — this run as one page, figures embedded",
        "- `tables/` — every result table as CSV",
        "- `figures/` — every figure as PNG",
        "- `meta/config.json` — the resolved configuration, including every default",
        "- `meta/qc.json` and `tables/feature-stats.csv` — data quality before any fitting",
        "- `meta/selection.json` — which features survived and why the others did not",
        "- `meta/provenance.json` — input hash, package versions, runtime",
        "",
        *_file_list(artifacts or {}),
    ]
    return "\n".join(lines)


def _file_list(artifacts: Mapping[str, Sequence[str]]) -> list[str]:
    """One Markdown section per subfolder, every file a relative link."""
    lines: list[str] = []
    for folder, files in artifacts.items():
        if not files:
            continue
        lines += [f"## Files: {folder}/", ""]
        lines += [f"- [{path.split('/')[-1]}]({quote(path)})" for path in files]
        lines.append("")
    return lines
