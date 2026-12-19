"""Comparison page across every run in a directory.

Reads only the artifacts each run already writes, so it works for tasks that
did not exist when this module was written: scalar metrics are discovered by
walking whatever ``metrics.json`` contains.
"""

from __future__ import annotations

import html
import json
import logging
from pathlib import Path
from typing import Any

from cellpainting.reporting.html import _number, page

logger = logging.getLogger(__name__)

MAX_COLUMNS = 16


def build_index(runs_root: str | Path) -> str:
    """Render one table with every run and its scalar metrics.

    Args:
        runs_root: the directory that holds run directories.

    Returns:
        A standalone HTML document; runs are listed newest first.
    """
    rows = [_read_run(path) for path in sorted(Path(runs_root).glob("*/metrics.json"))]
    rows = [row for row in rows if row]
    rows.reverse()
    body = _grouped_tables(rows) if rows else "<p>Жодного запуску ще немає.</p>"
    return page(
        "Запуски",
        f"<h1>Запуски</h1><p class='sub'>{len(rows)} шт. · найновіші зверху · "
        "порівнювати можна лише запуски з однаковим входом і конфігом</p>" + body,
    )


def _read_run(metrics_path: Path) -> dict[str, Any] | None:
    """Collect one run's identity and its scalar metrics."""
    directory = metrics_path.parent
    try:
        metrics = json.loads(metrics_path.read_text())
        config = json.loads((directory / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        logger.warning("skipping unreadable run %s", directory)
        return None
    row = {
        "run": directory.name,
        "task": config.get("task", ""),
        "source": config.get("source", ""),
        "report": "report.html" if (directory / "report.html").is_file() else None,
        "metrics": _flatten(metrics),
    }
    return row


def _flatten(value: Any, prefix: str = "") -> dict[str, float | int | str]:
    """Every scalar leaf of a metrics tree, keyed by its dotted path."""
    flat: dict[str, float | int | str] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            flat |= _flatten(item, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, (int, float, str)) and not isinstance(value, bool):
        flat[prefix] = value
    return flat


def _grouped_tables(rows: list[dict[str, Any]]) -> str:
    """One table per task: runs of different tasks share almost no metrics."""
    tasks: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        tasks.setdefault(row["task"] or "—", []).append(row)
    return "".join(
        f"<h2>{html.escape(task)}</h2>{_table(group, _columns(group))}"
        for task, group in tasks.items()
    )


def _columns(rows: list[dict[str, Any]]) -> list[str]:
    """Metric columns shared by the most runs, capped so the table stays readable."""
    counts: dict[str, int] = {}
    for row in rows:
        for key in row["metrics"]:
            counts[key] = counts.get(key, 0) + 1
    ordered = sorted(counts, key=lambda key: (-counts[key], key))
    return ordered[:MAX_COLUMNS]


def _table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    """The comparison table itself."""
    head = "".join(f"<th class='n'>{html.escape(column)}</th>" for column in columns)
    body = []
    for row in rows:
        name = html.escape(row["run"])
        link = (
            f"<a href='{html.escape(row['run'])}/report.html'>{name}</a>" if row["report"] else name
        )
        cells = "".join(
            f"<td class='n'>{_number(row['metrics'].get(column))}</td>"
            if column in row["metrics"]
            else "<td class='n'>—</td>"
            for column in columns
        )
        body.append(f"<tr><td>{link}</td><td>{html.escape(row['source'])}</td>{cells}</tr>")
    return (
        f"<table><thead><tr><th>Запуск</th><th>Дані</th>{head}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table>"
    )


def write_index(runs_root: str | Path) -> Path:
    """Write ``index.html`` into the runs directory and return its path."""
    root = Path(runs_root)
    if not root.is_dir():
        root.mkdir(parents=True, exist_ok=True)
    destination = root / "index.html"
    destination.write_text(build_index(root))
    logger.info("wrote %s", destination)
    return destination
