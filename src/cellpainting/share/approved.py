"""The approved snapshot as the dashboard sees it: what it holds and whether it is current.

Approving happens only in a terminal (``make submission``). The dashboard
reads the snapshot's manifest, compares each part's run with the task's
current ``latest`` and says so when a newer, unapproved run exists.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from cellpainting.reporting.artifacts import FIGURES_DIR, LATEST_LINK, TABLES_DIR
from cellpainting.share.discovery import direction_of
from cellpainting.submission.snapshot import (
    MANIFEST_NAME,
    README_NAME,
    WARMUP_TABLE_NAME,
    read_manifest,
)

SUBMISSION_PREFIX = "/submission/"
APPROVED_PATH = "/approved"
APPROVED_TITLE = "Затверджений варіант"
STALE_NOTE = "є новіший запуск, не затверджений"
NO_SNAPSHOT = (
    "<p class='note'>Затвердженого варіанту ще немає. Його створює власник у терміналі: "
    "<code>make submission</code> — копія поточних результатів, яку наступні запуски не змінюють."
    "</p>"
)


@dataclass(frozen=True)
class ApprovedPart:
    """One task's share of the approved snapshot.

    Attributes:
        folder: its folder inside the snapshot.
        title: what people see.
        source: data source of the approved run.
        task: workflow name.
        run: name of the approved run.
        latest: name of the task's current ``latest`` run, if there is one.
        has_figures: whether the snapshot holds figures for it.
    """

    folder: str
    title: str
    source: str
    task: str
    run: str
    latest: str | None
    has_figures: bool

    @property
    def is_stale(self) -> bool:
        """Whether the task has been re-run since this part was approved."""
        return self.latest is not None and self.latest != self.run

    @property
    def direction(self) -> str:
        """Slug of the direction this part belongs to."""
        return direction_of(self.task).slug


@dataclass(frozen=True)
class Approved:
    """The approved snapshot.

    Attributes:
        approved_at: when it was built.
        approved_by: who built it, if they said.
        commit: short hash of the code it was built from.
        uncommitted_changes: whether the working tree was dirty then.
        parts: its tasks, in manifest order.
    """

    approved_at: str
    approved_by: str | None
    commit: str | None
    uncommitted_changes: bool
    parts: tuple[ApprovedPart, ...]

    def of_direction(self, slug: str) -> list[ApprovedPart]:
        """The parts that belong to one direction."""
        return [part for part in self.parts if part.direction == slug]

    def run_keys(self) -> set[tuple[str, str, str]]:
        """``(source, task, run)`` of every approved run."""
        return {(part.source, part.task, part.run) for part in self.parts}


def _latest_name(runs_root: Path, source: str, task: str) -> str | None:
    """Name of the run a task's ``latest`` link points at."""
    link = runs_root / source / task / LATEST_LINK
    return link.resolve().name if link.is_dir() else None


def _part(folder: str, entry: Any, runs_root: Path, root: Path) -> ApprovedPart | None:
    """One manifest entry as a part; None when the entry is not usable."""
    if not isinstance(entry, dict) or not all(
        isinstance(entry.get(name), str) for name in ("source", "task", "run")
    ):
        return None
    return ApprovedPart(
        folder=folder,
        title=str(entry.get("title") or folder),
        source=entry["source"],
        task=entry["task"],
        run=entry["run"],
        latest=_latest_name(runs_root, entry["source"], entry["task"]),
        has_figures=(root / folder / FIGURES_DIR).is_dir(),
    )


def read_approved(submission_root: str | Path, runs_root: str | Path) -> Approved | None:
    """Read the approved snapshot and compare it with the current runs.

    Args:
        submission_root: the submission folder.
        runs_root: the runs directory its parts were copied from.

    Returns:
        The snapshot, or None when there is none (or its manifest is unreadable).
    """
    root = Path(submission_root)
    manifest = read_manifest(root)
    if manifest is None:
        return None
    parts = [
        _part(str(folder), entry, Path(runs_root), root)
        for folder, entry in manifest["parts"].items()
    ]
    by = manifest.get("approved_by")
    commit = manifest.get("commit")
    return Approved(
        approved_at=str(manifest.get("approved_at") or ""),
        approved_by=by if isinstance(by, str) and by else None,
        commit=commit if isinstance(commit, str) and commit else None,
        uncommitted_changes=bool(manifest.get("uncommitted_changes")),
        parts=tuple(part for part in parts if part),
    )


def _part_row(part: ApprovedPart) -> str:
    """One part in the approved block: its run, whether it is current, and its files."""
    base = html.escape(quote(f"{SUBMISSION_PREFIX}{part.folder}/"))
    state = (
        f"<span class='badge warn'>{STALE_NOTE}</span> "
        f"<span class='muted'>(latest: {html.escape(part.latest or '')})</span>"
        if part.is_stale
        else "<span class='badge ok'>актуальний</span>"
    )
    links = [f"<a href='{base}{TABLES_DIR}/'>таблиці</a>"]
    if part.has_figures:
        links.append(f"<a href='{base}{FIGURES_DIR}/'>рисунки</a>")
    links.append(f"<a href='{base}metrics.json'>метрики</a>")
    return (
        f"<tr><td>{html.escape(part.title)}</td><td>{html.escape(part.source)}</td>"
        f"<td><code>{html.escape(part.run)}</code></td><td>{state}</td>"
        f"<td>{' · '.join(links)}</td></tr>"
    )


def approved_block(approved: Approved | None) -> str:
    """The approved snapshot in a few lines: when, by whom, from which runs, where the files are."""
    if approved is None:
        return NO_SNAPSHOT
    who = f" · {html.escape(approved.approved_by)}" if approved.approved_by else ""
    dirty = " (були незакомічені зміни)" if approved.uncommitted_changes else ""
    when = html.escape(approved.approved_at[:16].replace("T", " "))
    return (
        f"<p>Затверджено: <b>{when}</b>{who} · коміт <code>"
        f"{html.escape(approved.commit or '—')}</code>{dirty}. "
        f"<a href='{SUBMISSION_PREFIX}{README_NAME}'>README подачі</a> · "
        f"<a href='{SUBMISSION_PREFIX}{WARMUP_TABLE_NAME}'>таблиця warm-up (13 умов)</a> · "
        f"<a href='{SUBMISSION_PREFIX}'>усі файли</a> · "
        f"<a href='{SUBMISSION_PREFIX}{MANIFEST_NAME}'>маніфест</a></p>"
        "<div class='scroll'><table data-noanchor><thead><tr><th>Частина</th><th>Дані</th>"
        "<th>Затверджений запуск</th><th>Стан</th><th>Файли</th></tr></thead>"
        f"<tbody>{''.join(_part_row(part) for part in approved.parts)}</tbody></table></div>"
    )


def direction_note(approved: Approved | None, slug: str) -> str:
    """A badge for a direction: approved and current, or re-run since approval."""
    parts = approved.of_direction(slug) if approved else []
    if not parts:
        return ""
    if any(part.is_stale for part in parts):
        return f"<span class='badge warn'>{STALE_NOTE}</span>"
    return "<span class='badge ok'>затверджено</span>"
