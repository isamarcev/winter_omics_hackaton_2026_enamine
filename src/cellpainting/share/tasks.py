"""Work items assigned to people, and the progress visitors record on them.

What the tasks are is written by the owner in ``runs/_share/tasks.json`` and
is only ever read here. What people do with them in the browser — a status,
a ticked step — goes to the append-only ``runs/_share/tasks.jsonl``, the same
way comments do, so editing the task list never loses anyone's progress.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cellpainting.share.auth import SHARE_DIR
from cellpainting.share.comments import (
    DEFAULT_AUTHOR,
    MAX_AUTHOR_LENGTH,
    clean_text,
    now_stamp,
    read_events,
)

logger = logging.getLogger(__name__)

TASKS_FILE = "tasks.json"
TASK_EVENTS_FILE = "tasks.jsonl"
STATUS_TODO = "todo"
STATUS_DONE = "done"
#: Status of a task and the label people see.
TASK_STATUSES = {STATUS_TODO: "заплановано", "in_progress": "у роботі", STATUS_DONE: "виконано"}
EVENT_STATUS = "status"
EVENT_STEP = "step"
UNASSIGNED = "Без виконавця"

MAX_TASKS = 200
MAX_TITLE_LENGTH = 300
MAX_LABEL_LENGTH = 120
MAX_SECTION_LENGTH = 6000
MAX_RESULT_LENGTH = 4000
MAX_ITEMS_PER_TASK = 50


class TaskError(ValueError):
    """A task request that cannot be stored; the message is safe to show."""


@dataclass
class Task:
    """One work item with its current progress.

    Attributes:
        id: stable slug from ``tasks.json``.
        title: one line on what to do.
        assignee: who it is for; tasks are grouped by this.
        role: the assignee's role, if given.
        direction: slug of the direction it belongs to, or None.
        priority: lower is more important; None sorts last.
        sections: labelled plain-text paragraphs.
        steps: sub-steps that can be ticked one by one.
        links: label and dashboard path of things to open.
        status: one of :data:`TASK_STATUSES`.
        steps_done: one flag per step.
        updated_by: who changed the task last, if anyone did.
        updated_at: when that happened.
        result: what came out of the task, as written by whoever changed its status last
            with a note; empty when nobody wrote one.
        result_by: who wrote the result.
        result_at: when that happened.
    """

    id: str
    title: str
    assignee: str = UNASSIGNED
    role: str = ""
    direction: str | None = None
    priority: int | None = None
    sections: list[tuple[str, str]] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    links: list[tuple[str, str]] = field(default_factory=list)
    status: str = STATUS_TODO
    steps_done: list[bool] = field(default_factory=list)
    updated_by: str = ""
    updated_at: str = ""
    result: str = ""
    result_by: str = ""
    result_at: str = ""

    @property
    def is_open(self) -> bool:
        """Whether the task still needs work."""
        return self.status != STATUS_DONE


def tasks_path(runs_root: str | Path) -> Path:
    """Where the owner writes the task list."""
    return Path(runs_root) / SHARE_DIR / TASKS_FILE


def task_events_path(runs_root: str | Path) -> Path:
    """Where progress events are appended."""
    return Path(runs_root) / SHARE_DIR / TASK_EVENTS_FILE


def _text(value: Any, limit: int) -> str:
    """A trimmed string cut to its cap; anything that is not a string becomes empty."""
    return value.strip()[:limit] if isinstance(value, str) else ""


def _pairs(items: Any, first: str, second: str, limit: int) -> list[tuple[str, str]]:
    """Read a list of two-field objects, dropping entries of any other shape."""
    pairs = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and _text(item.get(second), limit):
            pairs.append((_text(item.get(first), MAX_LABEL_LENGTH), _text(item.get(second), limit)))
    return pairs[:MAX_ITEMS_PER_TASK]


def _is_local_path(href: str) -> bool:
    """Whether a link stays on this dashboard: an absolute path, not another site or scheme."""
    return href.startswith("/") and not href.startswith(("//", "/\\"))


def _task_from_entry(entry: Any) -> Task | None:
    """Build a task from one entry of ``tasks.json``; None when it has no id or title."""
    if not isinstance(entry, dict):
        return None
    task_id, title = (
        _text(entry.get("id"), MAX_LABEL_LENGTH),
        _text(entry.get("title"), MAX_TITLE_LENGTH),
    )
    if not task_id or not title:
        return None
    priority = entry.get("priority")
    steps = [_text(step, MAX_TITLE_LENGTH) for step in entry.get("steps") or [] if _text(step, 1)]
    links = _pairs(entry.get("links"), "label", "href", MAX_TITLE_LENGTH)
    return Task(
        id=task_id,
        title=title,
        assignee=_text(entry.get("assignee"), MAX_LABEL_LENGTH) or UNASSIGNED,
        role=_text(entry.get("role"), MAX_LABEL_LENGTH),
        direction=_text(entry.get("direction"), MAX_LABEL_LENGTH) or None,
        priority=priority if isinstance(priority, int) and not isinstance(priority, bool) else None,
        sections=_pairs(entry.get("sections"), "label", "text", MAX_SECTION_LENGTH),
        steps=steps[:MAX_ITEMS_PER_TASK],
        links=[(label, href) for label, href in links if _is_local_path(href)],
        steps_done=[False] * len(steps[:MAX_ITEMS_PER_TASK]),
    )


def load_task_list(runs_root: str | Path) -> tuple[list[Task], str | None]:
    """Read ``tasks.json`` without any progress applied.

    Args:
        runs_root: the runs directory.

    Returns:
        ``(tasks, problem)``. A missing file is simply no tasks; a file that
        cannot be understood gives no tasks and a message to show instead of
        an error page. Entries without ``id`` or ``title`` and repeated ids
        are skipped.
    """
    path = tasks_path(runs_root)
    if not path.is_file():
        return [], None
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        logger.warning("unreadable %s: %s", path, error)
        return [], f"Файл {TASKS_FILE} не читається як JSON: {error}"
    entries = content.get("tasks") if isinstance(content, dict) else None
    if not isinstance(entries, list):
        return [], f'У {TASKS_FILE} очікується об’єкт із ключем "tasks" — списком завдань.'
    tasks: dict[str, Task] = {}
    for entry in entries[:MAX_TASKS]:
        task = _task_from_entry(entry)
        if task and task.id not in tasks:
            tasks[task.id] = task
    return list(tasks.values()), None


def fold_task_events(tasks: list[Task], events: list[dict[str, Any]]) -> list[Task]:
    """Apply progress events to the task list, oldest first.

    Events for a task or a step that is not in the list (any more) are ignored,
    so the owner can rename, drop or shorten tasks freely.
    """
    by_id = {task.id: task for task in tasks}
    for event in events:
        task = by_id.get(event.get("task"))
        if task is None:
            continue
        name, step = event.get("event"), event.get("step")
        if name == EVENT_STATUS and event.get("status") in TASK_STATUSES:
            task.status = event["status"]
            note = event.get("note")
            if isinstance(note, str) and note.strip():
                # why: a later status change without a note keeps the last written result
                task.result = note.strip()
                task.result_by = str(event.get("author", ""))
                task.result_at = str(event.get("at", ""))
        elif name == EVENT_STEP and isinstance(step, int) and 0 <= step < len(task.steps):
            task.steps_done[step] = bool(event.get("checked"))
        else:
            continue
        task.updated_by, task.updated_at = str(event.get("author", "")), str(event.get("at", ""))
    return tasks


def read_tasks(runs_root: str | Path) -> tuple[list[Task], str | None]:
    """Every task in its current state, and the problem with the task file, if any."""
    tasks, problem = load_task_list(runs_root)
    return fold_task_events(tasks, read_events(task_events_path(runs_root))), problem


def sort_key(task: Task) -> tuple[bool, int]:
    """Order by priority; tasks without one keep their file order at the end."""
    return (task.priority is None, task.priority or 0)


def group_by_assignee(tasks: list[Task]) -> dict[str, list[Task]]:
    """Tasks per assignee in order of first appearance, most important first."""
    groups: dict[str, list[Task]] = {}
    for task in tasks:
        groups.setdefault(task.assignee, []).append(task)
    return {assignee: sorted(group, key=sort_key) for assignee, group in groups.items()}


def format_tasks(tasks: list[Task], problem: str | None = None) -> str:
    """Render tasks with their status as plain text, for the terminal."""
    if problem:
        return f"{problem}\n"
    if not tasks:
        return "Завдань немає.\n"
    lines: list[str] = []
    for assignee, group in group_by_assignee(tasks).items():
        done = sum(1 for task in group if not task.is_open)
        lines.append(f"\n{assignee}  ({done} із {len(group)} виконано)")
        for task in group:
            steps = f"  кроки {sum(task.steps_done)}/{len(task.steps)}" if task.steps else ""
            who = f"  ← {task.updated_by} {task.updated_at[:16]}" if task.updated_at else ""
            lines.append(f"  [{TASK_STATUSES[task.status]}] {task.title}  ({task.id}){steps}{who}")
            lines += [
                f"      [{'x' if checked else ' '}] {step}"
                for step, checked in zip(task.steps, task.steps_done, strict=True)
            ]
    return "\n".join(lines) + "\n"


class TaskStore:
    """Appends progress events, one writer at a time.

    Args:
        runs_root: the runs directory the tasks belong to.
    """

    def __init__(self, runs_root: str | Path) -> None:
        self.runs_root = Path(runs_root)
        self.path = task_events_path(runs_root)
        self._lock = threading.Lock()

    def _task(self, task_id: str) -> Task:
        """The task an event is about; unknown ids are refused, not stored."""
        tasks, _ = load_task_list(self.runs_root)
        found = next((task for task in tasks if task.id == task_id), None)
        if found is None:
            raise TaskError("Такого завдання немає")
        return found

    def set_status(self, task_id: str, status: Any, author: Any = "", note: Any = "") -> None:
        """Record a new status of a task, optionally with what came out of it.

        Args:
            task_id: the task.
            status: one of :data:`TASK_STATUSES`.
            author: who changes it.
            note: the result in the person's own words; shown on the task card.

        Raises:
            TaskError: the task or the status is unknown.
            CommentError: the note is not a string or is too long.
        """
        if status not in TASK_STATUSES:
            raise TaskError("status: очікується todo, in_progress або done")
        self._task(task_id)
        event = {"event": EVENT_STATUS, "task": task_id, "status": status}
        text = clean_text("" if note is None else note, MAX_RESULT_LENGTH, "note", False)
        if text:
            event["note"] = text
        self._append(event, author)

    def set_step(self, task_id: str, step: Any, checked: Any, author: Any = "") -> None:
        """Record that a step was ticked or unticked.

        Raises:
            TaskError: the task is unknown or it has no such step.
        """
        task = self._task(task_id)
        if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step < len(task.steps):
            raise TaskError("step: такого кроку немає")
        event = {"event": EVENT_STEP, "task": task_id, "step": step, "checked": bool(checked)}
        self._append(event, author)

    def _append(self, event: dict[str, Any], author: Any) -> None:
        """Write one event as one line, signed and dated."""
        name = clean_text(
            author if isinstance(author, str) else "", MAX_AUTHOR_LENGTH, "author", False
        )
        event = {**event, "author": name or DEFAULT_AUTHOR, "at": now_stamp()}
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
