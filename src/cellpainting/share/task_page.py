"""The "Завдання" page: who does what, how far it is, and where to ask about it."""

from __future__ import annotations

import html
import re

from cellpainting.share.comments import Comment
from cellpainting.share.listing import direction_titles, filter_links
from cellpainting.share.pages import count_open, shell
from cellpainting.share.tasks import TASK_STATUSES, TASKS_FILE, Task, group_by_assignee

TASKS_PATH = "/tasks"
CODE_SPAN = re.compile(r"`([^`\n]+)`")
FILTER_LABELS = {"assignee": "Виконавець", "direction": "Напрям", "status": "Статус"}
STATUS_BADGES = {"todo": "", "in_progress": "warn", "done": "ok"}


def render_text(text: str) -> str:
    """Plain text as HTML: escaped, with `backticked` spans shown as code.

    Line breaks survive through the ``pre-wrap`` style of the container; no
    markup from the text itself ever reaches the page.
    """
    return CODE_SPAN.sub(r"<code>\1</code>", html.escape(text))


def _status_controls(task: Task) -> str:
    """Three buttons, the current status disabled."""
    buttons = "".join(
        f"<button type='button' data-task-id='{html.escape(task.id)}' "
        f"data-task-status='{status}'{' disabled' if status == task.status else ''}>"
        f"{html.escape(label)}</button> "
        for status, label in TASK_STATUSES.items()
    )
    when = task.updated_at[:16].replace("T", " ")
    changed = f"останню зміну зробив(ла) {task.updated_by} · {when}" if task.updated_at else ""
    note = f"<span class='muted'>{html.escape(changed)}</span>"
    return f"<p class='task-status'>Статус: {buttons}{note}</p>"


def _steps(task: Task) -> str:
    """The checkable sub-steps of a task."""
    if not task.steps:
        return ""
    items = "".join(
        f"<li><label><input type='checkbox' data-task-id='{html.escape(task.id)}' "
        f"data-task-step='{index}'{' checked' if checked else ''}> {render_text(step)}</label></li>"
        for index, (step, checked) in enumerate(zip(task.steps, task.steps_done, strict=True))
    )
    return f"<div class='label'>Кроки</div><ul class='steps'>{items}</ul>"


def _result(task: Task) -> str:
    """What came out of the task, and the field to write or replace it at any status."""
    key = html.escape(task.id)
    shown = ""
    if task.result:
        who = f"{task.result_by} · {task.result_at[:16].replace('T', ' ')}"
        shown = (
            f"<div class='text'>{render_text(task.result)}"
            f"<br><span class='muted'>{html.escape(who)}</span></div>"
        )
    return (
        f"<div class='label'>Результат</div>{shown}"
        f"<textarea data-task-result='{key}' rows='3' style='width:100%;margin-top:.4rem' "
        f"placeholder='Що вийшло або де це знайти'>{html.escape(task.result)}</textarea>"
        f"<p><button type='button' data-task-result-save='{key}' "
        f"data-task-current='{task.status}'>Зберегти результат</button></p>"
    )


def _task_card(task: Task, titles: dict[str, str]) -> str:
    """One expandable task; its id is also the key comments attach to."""
    sections = "".join(
        f"<div class='label'>{html.escape(label)}</div><div class='text'>{render_text(text)}</div>"
        for label, text in task.sections
    )
    links = " · ".join(
        f"<a href='{html.escape(href)}'>{html.escape(label or href)}</a>"
        for label, href in task.links
    )
    progress = f" · кроки {sum(task.steps_done)}/{len(task.steps)}" if task.steps else ""
    direction = titles.get(task.direction or "", "")
    badge = f" <span class='badge'>{html.escape(direction)}</span>" if direction else ""
    key = html.escape(task.id)
    return (
        f"<details class='task{'' if task.is_open else ' resolved'}' data-ckey='{key}' "
        f"data-task-card='{key}'><summary data-cslot>"
        f"<span class='badge {STATUS_BADGES[task.status]}'>{TASK_STATUSES[task.status]}</span> "
        f"<b>{html.escape(task.title)}</b>{badge}<span class='muted'>{progress}</span></summary>"
        f"{sections}{_steps(task)}{_result(task)}"
        f"{f"<div class='label'>Що відкрити</div><p>{links}</p>" if links else ''}"
        f"{_status_controls(task)}</details>"
    )


def _matches(task: Task, current: dict[str, str]) -> bool:
    """Whether a task passes the chosen filters."""
    return (
        (not current["assignee"] or task.assignee == current["assignee"])
        and (not current["direction"] or task.direction == current["direction"])
        and (not current["status"] or task.status == current["status"])
    )


def _filters(options: dict[str, dict[str, str]], current: dict[str, str]) -> str:
    """One row of links per filter."""
    rows = "<br>".join(
        f"{label}: {filter_links(name, options[name], current, TASKS_PATH)}"
        for name, label in FILTER_LABELS.items()
    )
    return f"<p class='sub'>{rows}</p>"


def tasks_page(
    tasks: list[Task],
    problem: str | None,
    threads: list[Comment],
    query: dict[str, str],
) -> str:
    """Tasks grouped by assignee, most important first, with filters and progress.

    Args:
        tasks: every task in its current state.
        problem: what is wrong with the task file, if anything.
        threads: all comment threads, for the navigation count.
        query: request parameters: ``assignee``, ``direction``, ``status``.
    """
    titles = direction_titles()
    groups = group_by_assignee(tasks)
    options = {
        "assignee": {name: name for name in groups},
        "direction": {
            slug: titles[slug] for slug in titles if any(t.direction == slug for t in tasks)
        },
        "status": TASK_STATUSES,
    }
    current = {name: query.get(name, "") for name in options}
    current = {name: value if value in options[name] else "" for name, value in current.items()}
    parts = ["<h1>Завдання</h1>"]
    if problem:
        parts.append(f"<p class='note'>{html.escape(problem)}</p>")
    elif not tasks:
        parts.append(
            f"<p>Завдань ще немає. Власник додає їх у <code>runs/_share/{TASKS_FILE}</code>.</p>"
        )
    else:
        parts.append(_filters(options, current))
    for assignee, group in groups.items():
        shown = [task for task in group if _matches(task, current)]
        if not shown:
            continue
        done = sum(1 for task in group if not task.is_open)
        role = next((f" · {html.escape(task.role)}" for task in group if task.role), "")
        parts.append(
            f"<h2 data-noanchor data-ckey='assignee:{html.escape(assignee)}'>"
            f"{html.escape(assignee)}{role} "
            f"<span class='muted'>— виконано {done} із {len(group)}</span></h2>"
            + "".join(_task_card(task, titles) for task in shown)
        )
    return shell("Завдання", "".join(parts), count_open(threads))
