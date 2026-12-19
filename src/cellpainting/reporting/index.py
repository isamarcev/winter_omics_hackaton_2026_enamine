"""Comparison page across every run in a directory.

Reads only the artifacts each run already writes, so it works for tasks that
did not exist when this module was written: scalar metrics are discovered by
walking whatever ``meta/metrics.json`` contains. Runs are found by the layout
``<source>/<task>/<timestamp>/`` that ``RunDir`` creates.
"""

from __future__ import annotations

import html
import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import quote

from cellpainting.reporting.artifacts import LATEST_LINK, META_DIR
from cellpainting.reporting.html import _number, page

logger = logging.getLogger(__name__)

MAX_COLUMNS = 16
#: Directories starting with one of these are not runs: ``_archive``, dot-folders.
IGNORED_PREFIXES = ("_", ".")


def build_index(runs_root: str | Path) -> str:
    """Render one table with every run and its scalar metrics.

    Args:
        runs_root: the directory that holds run directories.

    Returns:
        A standalone HTML document; runs are grouped by data source, then by
        task, and listed newest first.
    """
    root = Path(runs_root)
    rows = [_read_run(directory, root) for directory in _run_directories(root)]
    rows = [row for row in rows if row]
    body = _grouped_tables(rows, root) if rows else "<p>Жодного запуску ще немає.</p>"
    return page(
        "Запуски",
        f"<h1>Запуски</h1><p class='sub'>{len(rows)} шт. · найновіші зверху · "
        "порівнювати можна лише запуски з однаковим входом і конфігом</p>" + body,
    )


def _visible_directories(parent: Path) -> list[Path]:
    """Real subdirectories, without the archive, dot-folders and ``latest`` links."""
    if not parent.is_dir():
        return []
    return sorted(
        child
        for child in parent.iterdir()
        if child.is_dir() and not child.is_symlink() and not child.name.startswith(IGNORED_PREFIXES)
    )


def _run_directories(root: Path) -> list[Path]:
    """Every run under ``root``: sources and tasks by name, runs newest first."""
    found: list[Path] = []
    for source in _visible_directories(root):
        for task in _visible_directories(source):
            runs = [run for run in _visible_directories(task) if (run / META_DIR).is_dir()]
            found += reversed(runs)
    return found


def _read_run(directory: Path, root: Path) -> dict[str, Any] | None:
    """Collect one run's identity and its scalar metrics."""
    try:
        metrics = json.loads((directory / META_DIR / "metrics.json").read_text())
    except (OSError, json.JSONDecodeError):
        logger.warning("skipping unreadable run %s", directory)
        return None
    # why: the directories, not config.json, say where a run lives and what links work
    source, task, name = directory.relative_to(root).parts
    return {
        "run": name,
        "task": task,
        "source": source,
        "report": (directory / "report.html").is_file(),
        "metrics": _flatten(metrics),
    }


def _flatten(value: Any, prefix: str = "") -> dict[str, float | int | str]:
    """Every scalar leaf of a metrics tree, keyed by its dotted path."""
    flat: dict[str, float | int | str] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            flat |= _flatten(item, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, (int, float, str)) and not isinstance(value, bool):
        flat[prefix] = value
    return flat


def _grouped_tables(rows: list[dict[str, Any]], root: Path) -> str:
    """One section per data source, one table per task inside it.

    Runs of different tasks share almost no metrics, and runs on different
    data must never be read as comparable.
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["source"], row["task"]), []).append(row)
    parts, current = [], None
    for (source, task), group in groups.items():
        if source != current:
            parts.append(f"<h2>{html.escape(source)}</h2>")
            current = source
        parts.append(
            f"<h3>{html.escape(task)}{_latest_link(root, source, task)}</h3>"
            f"{_table(group, _columns(group))}"
        )
    return "".join(parts)


def _latest_link(root: Path, source: str, task: str) -> str:
    """A link to the newest finished run of this source and task, when one is marked."""
    if not (root / source / task / LATEST_LINK / "report.html").is_file():
        return ""
    href = quote(f"{source}/{task}/{LATEST_LINK}/report.html")
    return f" · <a href='{html.escape(href)}'>останній звіт</a>"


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
        href = html.escape(quote(f"{row['source']}/{row['task']}/{row['run']}/report.html"))
        link = f"<a href='{href}'>{name}</a>" if row["report"] else name
        cells = "".join(
            f"<td class='n'>{_number(row['metrics'].get(column))}</td>"
            if column in row["metrics"]
            else "<td class='n'>—</td>"
            for column in columns
        )
        body.append(f"<tr><td>{link}</td>{cells}</tr>")
    return (
        f"<table><thead><tr><th>Запуск</th>{head}</tr></thead>"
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
