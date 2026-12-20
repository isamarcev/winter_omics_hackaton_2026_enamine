"""Pages that list things: all comments, a directory, the top of a CSV table."""

from __future__ import annotations

import html
from pathlib import Path
from urllib.parse import quote, urlencode

from cellpainting.share.approved import APPROVED_PATH, APPROVED_TITLE, Approved, approved_block
from cellpainting.share.comments import (
    KINDS,
    STATUS_OPEN,
    STATUS_RESOLVED,
    Comment,
    describe_pin,
)
from cellpainting.share.discovery import (
    DIRECTIONS,
    FILES_PREFIX,
    GENERAL_SLUG,
    OTHER,
    direction_slug_of_page,
    page_href,
)
from cellpainting.share.files import CsvPreview, list_directory
from cellpainting.share.markdown import render_markdown
from cellpainting.share.pages import count_open, shell

STATUS_LABELS = {STATUS_OPEN: "відкриті", STATUS_RESOLVED: "вирішені"}
GENERAL_TITLE = "Загальне"
BYTES_PER_KILOBYTE = 1024
#: Files a browser draws itself; a directory shows them under its listing.
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"})
GALLERY_TITLE = "Усі рисунки теки"


def direction_titles() -> dict[str, str]:
    """Filter values for the direction of a comment and their labels."""
    titles = {direction.slug: direction.title for direction in (*DIRECTIONS, OTHER)}
    return {**titles, GENERAL_SLUG: GENERAL_TITLE}


def filter_links(
    name: str, options: dict[str, str], current: dict[str, str], base: str = "/comments"
) -> str:
    """One row of filter links; the active choice is plain text."""
    links = []
    for value, label in {"": "усі", **options}.items():
        query = {key: item for key, item in {**current, name: value}.items() if item}
        href = base + (f"?{urlencode(query)}" if query else "")
        active = current.get(name, "") == value
        text = html.escape(label)
        links.append(f"<b>{text}</b>" if active else f"<a href='{html.escape(href)}'>{text}</a>")
    return " · ".join(links)


def _comment_block(comment: Comment, is_reply: bool) -> str:
    """One comment, escaped."""
    kind = html.escape(KINDS.get(comment.kind, comment.kind))
    when = html.escape(comment.at[:16].replace("T", " "))
    # why: the widget builds the inline editor from these attributes and the text element
    attributes = (
        f"data-comment-id='{html.escape(comment.id)}' "
        f"data-comment-kind='{html.escape(comment.kind)}' "
        f"data-comment-author='{html.escape(comment.author)}'"
    )
    return (
        f"<div class='{'reply' if is_reply else 'first'}' {attributes}>"
        f"<span class='badge'>{kind}</span> "
        f"<span class='muted' data-edit-slot>{html.escape(comment.author)} · {when}"
        f"{_edited_note(comment)}</span>"
        f"<div class='text'>{html.escape(comment.text)}</div>{_history_block(comment)}</div>"
    )


def _edited_note(comment: Comment) -> str:
    """ "changed at …", with the editor's name when it was not the author."""
    if not comment.edited_at:
        return ""
    when = html.escape(comment.edited_at[:16].replace("T", " "))
    by = f" ({html.escape(comment.edited_by)})" if comment.edited_by != comment.author else ""
    return f" · змінено {when}{by}"


def _history_block(comment: Comment) -> str:
    """Earlier versions of an edited comment, folded away but never gone."""
    if not comment.history:
        return ""
    versions = "".join(
        f"<div class='muted'>{html.escape(version['at'][:16].replace('T', ' '))} · "
        f"{html.escape(version['by'])} · {html.escape(KINDS.get(version['kind'], version['kind']))}"
        f"</div><div class='text'>{html.escape(version['text'])}</div>"
        for version in comment.history
    )
    return f"<details class='history'><summary>історія змін</summary>{versions}</details>"


def _thread_block(thread: Comment, runs_root: Path, titles: dict[str, str]) -> str:
    """One thread with a link back to its element and the status toggle."""
    is_open = thread.status == STATUS_OPEN
    # why: a pin is found by its thread, an element comment by the element it sits on
    target = (
        f"c-{quote(thread.id, safe='')}" if thread.pin else f"c={quote(thread.element, safe='')}"
    )
    href = f"{quote(page_href(runs_root, thread.page))}#{target}"
    pin = (
        f" <span class='badge warn'>📍 мітка</span> {html.escape(describe_pin(thread.pin))}"
        if thread.pin
        else ""
    )
    action, label = ("resolve", "Позначити вирішеним") if is_open else ("reopen", "Відкрити знову")
    direction = titles.get(direction_slug_of_page(thread.page), GENERAL_TITLE)
    run = f" · запуск {html.escape(thread.run)}" if thread.run else ""
    comments = "".join(
        _comment_block(comment, comment is not thread) for comment in [thread, *thread.replies]
    )
    return (
        f"<div class='thread{'' if is_open else ' resolved'}'>"
        f"<p class='muted'><span class='badge {'warn' if is_open else 'ok'}'>"
        f"{'відкрито' if is_open else 'вирішено'}</span> {html.escape(direction)} · "
        f"<a href='{html.escape(href)}'>{html.escape(thread.page)} → "
        f"{html.escape(thread.element)}</a>{run}{pin}</p>{comments}"
        f"<button type='button' data-status-id='{html.escape(thread.id)}' "
        f"data-status-action='{action}'>{label}</button></div>"
    )


def comments_page(
    threads: list[Comment], runs_root: str | Path, status: str = "", direction: str = ""
) -> str:
    """Every thread, newest first, filtered by status and direction.

    Args:
        threads: all threads in their current state.
        runs_root: the runs directory, to link run pages through ``latest``.
        status: ``open``, ``resolved`` or empty for both.
        direction: a direction slug, ``general`` or empty for all.
    """
    titles = direction_titles()
    current = {
        "status": status if status in STATUS_LABELS else "",
        "direction": direction if direction in titles else "",
    }
    shown = [
        thread
        for thread in reversed(threads)
        if (not current["status"] or thread.status == current["status"])
        and (
            not current["direction"] or direction_slug_of_page(thread.page) == current["direction"]
        )
    ]
    blocks = "".join(_thread_block(thread, Path(runs_root), titles) for thread in shown)
    body = (
        "<h1>Всі коментарі</h1>"
        f"<p class='sub'>Статус: {filter_links('status', STATUS_LABELS, current)}<br>"
        f"Напрям: {filter_links('direction', titles, current)}</p>"
        f"{blocks or '<p>Коментарів за цим фільтром немає.</p>'}"
    )
    return shell("Всі коментарі", body, count_open(threads))


def _tree_prefix(url_path: str) -> str:
    """The URL prefix of the served tree a path belongs to: ``/files/`` or ``/submission/``."""
    return "/" + url_path.strip("/").split("/", 1)[0] + "/"


def _breadcrumbs(url_path: str) -> str:
    """Links to every parent directory of a file page."""
    prefix = _tree_prefix(url_path)
    parts = [part for part in url_path[len(prefix) :].split("/") if part]
    crumbs = ["<a href='/'>головна</a>"]
    if prefix != FILES_PREFIX:
        crumbs.append(f"<a href='{APPROVED_PATH}'>{APPROVED_TITLE.lower()}</a>")
    for index, part in enumerate(parts[:-1]):
        href = prefix + "/".join(parts[: index + 1]) + "/"
        crumbs.append(f"<a href='{html.escape(quote(href))}'>{html.escape(part)}</a>")
    return f"<p class='muted'>{' / '.join(crumbs)}</p>"


def _gallery(entries: list[Path], url_path: str) -> str:
    """Every image of a directory drawn on the page, so none has to be opened on its own."""
    images = [
        entry
        for entry in entries
        if entry.is_file() and entry.suffix.lower() in IMAGE_SUFFIXES
    ]
    if not images:
        return ""
    figures = "".join(
        f"<figure><figcaption>{html.escape(image.name)}</figcaption>"
        f"<a href='{html.escape(quote(url_path + image.name))}'>"
        f"<img src='{html.escape(quote(url_path + image.name))}' alt='{html.escape(image.name)}' "
        "loading='lazy'></a></figure>"
        for image in images
    )
    return f"<h2>{GALLERY_TITLE} ({len(images)})</h2><div class='gallery'>{figures}</div>"


def directory_page(directory: Path, url_path: str, open_comments: int) -> str:
    """The visible content of a directory under the runs root, with its images drawn below.

    Args:
        directory: resolved directory to list.
        url_path: decoded URL path it was requested by, ending with a slash.
        open_comments: number for the navigation.
    """
    rows = []
    entries = list_directory(directory)
    for entry in entries:
        name = entry.name + ("/" if entry.is_dir() else "")
        size = "" if entry.is_dir() else f"{entry.stat().st_size / BYTES_PER_KILOBYTE:,.0f} КБ"
        rows.append(
            f"<tr><td><a href='{html.escape(quote(url_path + name))}'>{html.escape(name)}</a></td>"
            f"<td class='n muted'>{size}</td></tr>"
        )
    title = url_path[len(_tree_prefix(url_path)) :].strip("/") or url_path.strip("/")
    body = (
        f"{_breadcrumbs(url_path)}<h1>{html.escape(title.split('/')[-1])}</h1>"
        f"<table data-noanchor><tbody>{''.join(rows)}</tbody></table>"
        f"{_gallery(entries, url_path)}"
        if rows
        else f"{_breadcrumbs(url_path)}<h1>{html.escape(title)}</h1><p>Тека порожня.</p>"
    )
    return shell(title, body, open_comments)


def csv_page(preview: CsvPreview, url_path: str, open_comments: int) -> str:
    """The first rows of a CSV file as a table, with a download link.

    Args:
        preview: header and first rows.
        url_path: decoded URL path of the file.
        open_comments: number for the navigation.
    """
    name = url_path.rsplit("/", 1)[-1]
    head = "".join(f"<th>{html.escape(cell)}</th>" for cell in preview.header)
    rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
        for row in preview.rows
    )
    shown = len(preview.rows)
    note = (
        f"показано перші {shown} із {preview.total_rows} рядків"
        if shown < preview.total_rows
        else f"{preview.total_rows} рядків"
    )
    body = (
        f"{_breadcrumbs(url_path)}<h1>{html.escape(name)}</h1>"
        f"<p class='sub'>{note} · <a href='{html.escape(quote(url_path))}?raw=1' download>"
        "завантажити CSV</a></p>"
        f"<div class='scroll'><table data-noanchor><thead><tr>{head}</tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )
    return shell(name, body, open_comments)


def markdown_page(text: str, url_path: str, open_comments: int) -> str:
    """A Markdown file rendered for reading, with a link to its source.

    Args:
        text: the file's content, untrusted.
        url_path: decoded URL path of the file.
        open_comments: number for the navigation.
    """
    name = url_path.rsplit("/", 1)[-1]
    body = (
        f"{_breadcrumbs(url_path)}<p class='muted'><a href='{html.escape(quote(url_path))}?raw=1'>"
        f"{html.escape(name)} як текст</a></p>{render_markdown(text)}"
    )
    return shell(name, body, open_comments)


def approved_page(approved: Approved | None, open_comments: int) -> str:
    """The approved snapshot on a page of its own."""
    body = (
        f"<h1>{APPROVED_TITLE}</h1><p class='sub'>Заморожена копія результатів для подачі. "
        "Наступні запуски пайплайна її не змінюють; оновлює її лише власник командою "
        "<code>make submission</code>.</p>"
        f"{approved_block(approved)}"
    )
    return shell(APPROVED_TITLE, body, open_comments)
