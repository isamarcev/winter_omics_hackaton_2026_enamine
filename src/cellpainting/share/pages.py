"""The dashboard's own pages: shell, login, home and one page per direction.

Everything that comes from disk or from a commenter goes through
``html.escape`` here; the pages carry no external assets.
"""

from __future__ import annotations

import html
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Any
from urllib.parse import quote

from cellpainting.reporting.branding import favicon, masthead
from cellpainting.reporting.html import _number, stylesheet
from cellpainting.share.approved import (
    APPROVED_PATH,
    APPROVED_TITLE,
    Approved,
    approved_block,
    direction_note,
)
from cellpainting.share.comments import STATUS_OPEN, Comment
from cellpainting.share.discovery import (
    BIOLOGISTS_REPORT,
    DIRECTIONS,
    FILES_PREFIX,
    OTHER,
    REPORT_NAME,
    Direction,
    Run,
    direction_slug_of_page,
    headline_runs,
    headlines,
    runs_of,
)
from cellpainting.share.tasks import Task

SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 86400

SHELL_STYLE = """
.nav { display: flex; flex-wrap: wrap; gap: .3rem 1.1rem; margin: -1.2rem 0 1.8rem;
       font-size: .9rem; }
.nav a { text-decoration: none; }
.nav a:hover { text-decoration: underline; }
.dirs { display: grid; grid-template-columns: repeat(auto-fit, minmax(17rem, 1fr)); gap: 1rem; }
.dir { border: 1px solid var(--line); border-radius: .7rem; padding: 1.1rem 1.2rem; }
.dir-title { font-size: 1.15rem; font-weight: 660; letter-spacing: -.01em; }
.dir-title a { color: var(--ink); text-decoration: none; }
.dir .cards { grid-template-columns: repeat(auto-fit, minmax(7.5rem, 1fr)); margin: .7rem 0; }
.dir .card b { font-size: 1.15rem; overflow-wrap: anywhere; }
.muted { color: var(--muted); font-size: .86rem; }
.badge { display: inline-block; padding: 0 .5rem; border-radius: 999px; font-size: .72rem;
         background: var(--panel); border: 1px solid var(--line); color: var(--muted); }
.badge.ok { background: #d1fae5; color: #064e3b; border-color: transparent; }
.badge.bad { background: #fee2e2; color: #7f1d1d; border-color: transparent; }
.badge.warn { background: #fde68a; color: #422006; border-color: transparent; }
.scroll { overflow-x: auto; }
.thread { border: 1px solid var(--line); border-radius: .6rem; padding: .8rem 1rem;
          margin: 0 0 .8rem; }
.thread.resolved { opacity: .65; }
.thread .text { white-space: pre-wrap; overflow-wrap: anywhere; margin: .2rem 0 .5rem; }
.thread .history { font-size: .85rem; margin: 0 0 .5rem; }
.thread .history summary { cursor: pointer; color: var(--muted); }
.thread .reply { margin-left: 1rem; padding-left: .7rem; border-left: 2px solid var(--line); }
.task { border: 1px solid var(--line); border-radius: .6rem; padding: .7rem 1rem;
        margin: 0 0 .7rem; }
.task.resolved > summary { opacity: .6; }
.task > summary { cursor: pointer; color: var(--ink); font-size: .95rem; }
.task .label { font-size: .74rem; font-weight: 620; text-transform: uppercase;
               letter-spacing: .06em; color: var(--muted); margin: .9rem 0 .15rem; }
.task .text { white-space: pre-wrap; overflow-wrap: anywhere; }
.task .steps { list-style: none; padding: 0; margin: .2rem 0; }
.task .steps li { margin: .25rem 0; }
.task .steps input { margin-right: .4rem; }
.task-status { margin: 1rem 0 .2rem; }
.task button:disabled { background: var(--ink); color: var(--panel); cursor: default; }
code { font-size: .88em; padding: .05em .3em; border-radius: .25rem; background: var(--panel); }
.thread button, .task button, .login button { font: inherit; font-size: .84rem; cursor: pointer;
  padding: .3rem .8rem; border-radius: .4rem; border: 1px solid var(--line);
  background: var(--panel); color: var(--ink); }
.login { max-width: 22rem; }
.login input { font: inherit; width: 100%; padding: .5rem .6rem; margin: .2rem 0 .9rem;
  border-radius: .4rem; border: 1px solid var(--line); background: transparent;
  color: var(--ink); }
.login .error { color: #b91c1c; min-height: 1.4em; font-size: .88rem; }
@media (max-width: 40rem) { body { padding: 1.4rem 1rem 5rem; } }
"""

LOGIN_SCRIPT = r"""
(function () {
  var form = document.getElementById('login');
  var error = document.getElementById('login-error');
  try { form.elements.name.value = localStorage.getItem('share.name') || ''; } catch (e) {}
  form.addEventListener('submit', function (event) {
    event.preventDefault();
    error.textContent = '';
    fetch('/login', {
      method: 'POST', credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password: form.elements.password.value })
    }).then(function (response) {
      return response.json().then(function (data) {
        if (!response.ok) throw new Error(data.error || 'Помилка входу');
        try { localStorage.setItem('share.name', form.elements.name.value.trim()); } catch (e) {}
        var next = new URLSearchParams(location.search).get('next') || '/';
        if (!/^\/(?![\/\\])/.test(next)) next = '/';
        location.href = next;
      });
    }).catch(function (problem) { error.textContent = problem.message; });
  });
})();
"""


def shell(title: str, body: str, open_comments: int | None = None) -> str:
    """Wrap a page body in the dashboard frame.

    Args:
        title: document title.
        body: rendered, already escaped page content.
        open_comments: number shown next to the comments link; None hides the
            navigation altogether (the login page).
    """
    return (
        "<!doctype html>\n<html lang='uk'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<meta name='robots' content='noindex, nofollow'>"
        f"<title>{html.escape(title)}</title>"
        f"<link rel='icon' href='{favicon()}'>"
        f"<style>{stylesheet()}{SHELL_STYLE}</style></head><body>"
        f"<div data-nocomment>{masthead()}<div class='rule'></div>"
        f"{'' if open_comments is None else _navigation(open_comments)}</div>"
        f"{body}"
        "<footer class='footer' data-nocomment>Лише перегляд · результати на даних організаторів, "
        "не поширюйте посилання й пароль поза командою</footer>"
        "</body></html>\n"
    )


def _navigation(open_comments: int) -> str:
    """Links present on every page behind the login."""
    links = [("/", "Головна")]
    links += [(f"/d/{direction.slug}", direction.title) for direction in DIRECTIONS]
    links += [
        (f"{FILES_PREFIX}{BIOLOGISTS_REPORT}", "Звіт для біологів"),
        (APPROVED_PATH, APPROVED_TITLE),
        ("/tasks", "Завдання"),
        ("/comments", f"Всі коментарі ({open_comments})"),
    ]
    items = "".join(f"<a href='{href}'>{html.escape(text)}</a>" for href, text in links)
    return f"<nav class='nav'>{items}</nav>"


def login_page() -> str:
    """The only page served without a cookie."""
    body = (
        "<h1>Вхід</h1><p class='sub'>Результати команди на даних організаторів. "
        "Пароль дасть власник посилання; браузер запам’ятає його на 30 днів.</p>"
        "<form id='login' class='login'>"
        "<label>Ваше ім’я (для коментарів)<input name='name' autocomplete='name'></label>"
        "<label>Пароль<input name='password' type='password' required "
        "autocomplete='current-password'></label>"
        "<button type='submit'>Увійти</button><p id='login-error' class='error'></p></form>"
        f"<script>{LOGIN_SCRIPT}</script>"
    )
    return shell("Вхід", body)


def message_page(title: str, text: str, open_comments: int | None = None) -> str:
    """A short page for "not found" and similar answers."""
    body = (
        f"<h1>{html.escape(title)}</h1><p>{html.escape(text)}</p><p><a href='/'>На головну</a></p>"
    )
    return shell(title, body, open_comments)


def count_open(threads: Iterable[Comment], direction_slug: str | None = None) -> int:
    """Open threads, optionally only those on pages of one direction."""
    return sum(
        1
        for thread in threads
        if thread.status == STATUS_OPEN
        and (direction_slug is None or direction_slug_of_page(thread.page) == direction_slug)
    )


def humanize_age(seconds: float) -> str:
    """How long ago something happened, in words."""
    if seconds < SECONDS_PER_MINUTE:
        return "щойно"
    if seconds < SECONDS_PER_HOUR:
        return f"{int(seconds // SECONDS_PER_MINUTE)} хв тому"
    if seconds < SECONDS_PER_DAY:
        return f"{int(seconds // SECONDS_PER_HOUR)} год тому"
    return f"{int(seconds // SECONDS_PER_DAY)} дн тому"


def _tiles(run: Run) -> str:
    """Headline numbers of a run as tiles; nothing when no known key is present."""
    tiles = "".join(
        f"<div class='card'><b>{_number(value)}</b><span>{html.escape(label)}</span></div>"
        for label, value in headlines(run)
    )
    return f"<div class='cards'>{tiles}</div>" if tiles else ""


def _report_link(run: Run, text: str = "звіт") -> str:
    """A link to the run's report, or a dash when it has none."""
    if not run.has_report:
        return "—"
    return f"<a href='{html.escape(quote(run.url + REPORT_NAME))}'>{html.escape(text)}</a>"


def _headline_block(run: Run) -> str:
    """One task's newest run on a direction card."""
    synthetic = " <span class='badge warn'>синтетичні дані</span>" if run.is_synthetic else ""
    return (
        f"<p class='muted'><b>{html.escape(run.task)}</b> · {html.escape(run.source)} · "
        f"{html.escape(run.started)}{synthetic} · {_report_link(run, 'відкрити звіт')}</p>"
        f"{_tiles(run)}"
    )


def _direction_card(
    direction: Direction,
    runs: list[Run],
    threads: list[Comment],
    tasks: Sequence[Task],
    approved: Approved | None = None,
) -> str:
    """One direction on the home page."""
    own = runs_of(runs, direction)
    blocks = "".join(_headline_block(run) for run in headline_runs(own))
    slug = html.escape(direction.slug)
    open_tasks = sum(1 for task in tasks if task.is_open and task.direction == direction.slug)
    return (
        f"<section class='dir' data-ckey='card:{slug}'>"
        f"<div class='dir-title' data-cslot><a href='/d/{slug}'>{html.escape(direction.title)}"
        f"</a></div><p class='muted'>{html.escape(direction.blurb)} "
        f"{direction_note(approved, direction.slug)}</p>"
        f"{blocks or "<p class='muted'>Запусків ще немає.</p>"}"
        f"<p class='muted'><a href='/d/{slug}'>Усі запуски: {len(own)}</a> · "
        f"відкритих коментарів: {count_open(threads, direction.slug)} · "
        f"<a href='/tasks?direction={slug}'>відкритих завдань: {open_tasks}</a></p></section>"
    )


def _checks_block(checks: dict[str, Any] | None, now: datetime) -> str:
    """Last lint and test status, with its age; never runs anything."""
    if not checks:
        return "<p class='muted'>Перевірки ще не запускались (<code>make checks</code>).</p>"
    tests = checks.get("tests") or {}
    lint_ok = bool((checks.get("lint") or {}).get("ok"))
    counts = ", ".join(
        f"{name}: {int(tests.get(name) or 0)}" for name in ("passed", "failed", "skipped", "error")
    )
    try:
        age = humanize_age((now - datetime.fromisoformat(str(checks.get("at")))).total_seconds())
    except (TypeError, ValueError):
        age = "час невідомий"
    dirty = " + незакомічені зміни" if checks.get("uncommitted_changes") else ""
    return (
        f"<p><span class='badge {'ok' if lint_ok else 'bad'}'>lint: "
        f"{'ок' if lint_ok else 'помилки'}</span> "
        f"<span class='badge {'ok' if tests.get('ok') else 'bad'}'>тести: "
        f"{'ок' if tests.get('ok') else 'не пройшли'}</span> "
        f"<span class='muted'>{html.escape(counts)} · {html.escape(age)} · коміт "
        f"{html.escape(str(checks.get('commit') or '—'))}{dirty}</span></p>"
    )


def home_page(
    runs: list[Run],
    threads: list[Comment],
    checks: dict[str, Any] | None,
    has_summary: bool,
    now: datetime | None = None,
    tasks: Sequence[Task] = (),
    approved: Approved | None = None,
) -> str:
    """The landing page: the approved snapshot, three directions, the report and the checks.

    Args:
        runs: every discovered run, real data first.
        threads: every comment thread.
        checks: last stored lint/test summary, if any.
        has_summary: whether the biologists' summary report exists.
        now: current time, for the age of the checks.
        tasks: work items in their current state, for the open counts on the cards.
        approved: the approved snapshot, or None when there is none yet.
    """
    directions = list(DIRECTIONS) + ([OTHER] if runs_of(runs, OTHER) else [])
    cards = "".join(
        _direction_card(direction, runs, threads, tasks, approved) for direction in directions
    )
    summary = (
        f"<p class='note'><a href='{FILES_PREFIX}{BIOLOGISTS_REPORT}'>Зведений звіт для біологів"
        "</a> — що зроблено по кожному завданню, на що звернути увагу і де в нас питання.</p>"
        if has_summary
        else ""
    )
    body = (
        "<h1>Cell Painting: наша робота</h1>"
        "<p class='sub'>Три напрями, їхні запуски і звіти. Біля заголовків, таблиць і рисунків є "
        "кнопка 💬 — залиште питання, зауваження чи уточнення просто на елементі.</p>"
        f"<h2>{APPROVED_TITLE}</h2>{approved_block(approved)}"
        f"<h2>Напрями</h2>{summary}<div class='dirs'>{cards}</div>"
        f"<h2>Перевірки</h2>{_checks_block(checks, now or datetime.now().astimezone())}"
        f"<p class='muted'><a href='{FILES_PREFIX}index.html'>Таблиця всіх запусків із метриками"
        "</a></p>"
    )
    return shell("Cell Painting: наша робота", body, count_open(threads))


def _run_row(run: Run, approved_runs: set[tuple[str, str, str]]) -> str:
    """One run on a direction page."""
    base = html.escape(quote(run.url))
    sections = " · ".join(f"<a href='{base}{name}/'>{name}</a>" for name in run.sections)
    latest = " <span class='badge ok'>latest</span>" if run.is_latest else ""
    if (run.source, run.task, run.name) in approved_runs:
        latest += " <span class='badge ok'>затверджено</span>"
    numbers = ", ".join(
        f"{html.escape(label)}: {_number(value)}" for label, value in headlines(run)
    )
    key = html.escape(f"run:{run.source}/{run.task}/{run.name}")
    return (
        f"<tr data-ckey='{key}'><td data-cslot><a href='{base}'>{html.escape(run.started)}</a>"
        f"{latest}</td><td>{_report_link(run)}</td><td>{sections or '—'}</td>"
        f"<td class='muted'>{numbers or '—'}</td></tr>"
    )


def direction_page(
    direction: Direction,
    runs: list[Run],
    threads: list[Comment],
    approved: Approved | None = None,
) -> str:
    """Every run of one direction, grouped by source and task, newest first."""
    approved_runs = approved.run_keys() if approved else set()
    groups: dict[tuple[str, str], list[Run]] = {}
    for run in runs_of(runs, direction):
        groups.setdefault((run.source, run.task), []).append(run)
    parts = [
        f"<h1>{html.escape(direction.title)}</h1><p class='sub'>{html.escape(direction.blurb)} "
        f"Відкритих коментарів: {count_open(threads, direction.slug)}. "
        f"{direction_note(approved, direction.slug)}</p>"
    ]
    for (source, task), group in groups.items():
        synthetic = " (синтетичні дані)" if group[0].is_synthetic else ""
        rows = "".join(_run_row(run, approved_runs) for run in group)
        parts.append(
            f"<h2>{html.escape(source)} · {html.escape(task)}{synthetic}</h2><div class='scroll'>"
            "<table data-noanchor><thead><tr><th>Запуск</th><th>Звіт</th><th>Файли</th>"
            f"<th>Головні числа</th></tr></thead><tbody>{rows}</tbody></table></div>"
        )
    if not groups:
        parts.append("<p>Запусків у цьому напрямі ще немає.</p>")
    return shell(direction.title, "".join(parts), count_open(threads))
