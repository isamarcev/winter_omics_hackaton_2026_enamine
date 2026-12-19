"""Comments left on dashboard elements, kept as an append-only event log.

One JSON object per line in ``runs/_share/comments.jsonl``: ``create``,
``resolve`` or ``reopen``. Nothing is ever rewritten, so a crash or a bad
request cannot lose what people already wrote; the current state is the fold
of the events, computed by :func:`read_comments`. That function is also the
way to process comments from a terminal.
"""

from __future__ import annotations

import json
import logging
import math
import secrets
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from cellpainting.share.auth import SHARE_DIR

logger = logging.getLogger(__name__)

COMMENTS_FILE = "comments.jsonl"
#: Kind of a comment and the label people see.
KINDS = {
    "question": "питання",
    "remark": "зауваження",
    "clarification": "уточнення",
    "answer": "відповідь",
}
STATUS_OPEN = "open"
STATUS_RESOLVED = "resolved"
#: Event name and the status it leaves the thread in.
STATUS_EVENTS = {"resolve": STATUS_RESOLVED, "reopen": STATUS_OPEN}
EVENT_CREATE = "create"
EVENT_EDIT = "edit"

MAX_AUTHOR_LENGTH = 60
MAX_TEXT_LENGTH = 4000
MAX_KEY_LENGTH = 300
MAX_COMMENTS = 5000
ID_BYTES = 6
#: What a pin's coordinates are fractions of: the element itself, one table row of it,
#: the section its heading opens, or the whole page.
PIN_SCOPES = ("element", "row", "section", "page")
MAX_PIN_COLUMN = 1000
MAX_FINGERPRINT_LENGTH = 200
DEFAULT_AUTHOR = "Анонім"


class CommentError(ValueError):
    """A comment request that cannot be stored; the message is safe to show."""


class CommentNotFoundError(CommentError):
    """A request about a comment that is not in the log."""


@dataclass
class Comment:
    """One comment in its current state.

    Attributes:
        id: identifier assigned when the comment was created.
        at: creation time, ISO 8601 with the server's offset.
        page: stable key of the page the comment belongs to.
        element: stable key of the element on that page.
        author: display name the commenter chose.
        kind: one of :data:`KINDS`.
        text: the comment itself, untrusted.
        parent: id of the thread's first comment, or None for that first comment.
        run: the run the page showed when the comment was written, if any.
        pin: where on the element the comment points, for comments dropped as a
            pin; see :func:`clean_pin` for its fields.
        status: ``open`` or ``resolved``; meaningful on a thread's first comment.
        edited_at: when the text or kind was last changed; empty if never.
        edited_by: display name of whoever made that change.
        history: earlier versions, oldest first: ``text``, ``kind``, and the
            ``at`` and ``by`` of whoever wrote that version.
        replies: comments answering this one, oldest first.
    """

    id: str
    at: str
    page: str
    element: str
    author: str
    kind: str
    text: str
    parent: str | None = None
    run: str | None = None
    pin: dict[str, Any] | None = None
    status: str = STATUS_OPEN
    edited_at: str = ""
    edited_by: str = ""
    history: list[dict[str, str]] = field(default_factory=list)
    replies: list[Comment] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Plain data for the JSON API."""
        return asdict(self)


def comments_path(runs_root: str | Path) -> Path:
    """Where the comment log of a runs directory lives."""
    return Path(runs_root) / SHARE_DIR / COMMENTS_FILE


def fold_events(events: list[dict[str, Any]]) -> list[Comment]:
    """Turn the event log into threads in their current state.

    Args:
        events: decoded lines of the log, oldest first.

    Returns:
        The first comment of every thread, oldest first, each with its replies
        attached. Events that refer to an unknown comment are ignored.
    """
    by_id: dict[str, Comment] = {}
    for event in events:
        name = event.get("event")
        if name == EVENT_CREATE:
            comment = _comment_from_event(event)
            if comment:
                by_id[comment.id] = comment
        elif name in STATUS_EVENTS and event.get("id") in by_id:
            by_id[event["id"]].status = STATUS_EVENTS[name]
        elif name == EVENT_EDIT and event.get("id") in by_id:
            _apply_edit(by_id[event["id"]], event)
    threads: list[Comment] = []
    for comment in by_id.values():
        root = by_id.get(comment.parent) if comment.parent else None
        if root is None:
            threads.append(comment)
        else:
            root.replies.append(comment)
    return threads


def _apply_edit(comment: Comment, event: dict[str, Any]) -> None:
    """Replace a comment's text and kind, keeping the version it had in its history."""
    text, kind = event.get("text"), event.get("kind")
    if not isinstance(text, str) or not text or kind not in KINDS:
        logger.warning("ignoring a malformed edit of comment %s", comment.id)
        return
    comment.history.append(
        {
            "text": comment.text,
            "kind": comment.kind,
            "at": comment.edited_at or comment.at,
            "by": comment.edited_by or comment.author,
        }
    )
    comment.text, comment.kind = text, kind
    comment.edited_at, comment.edited_by = str(event.get("at", "")), str(event.get("author", ""))


def _comment_from_event(event: dict[str, Any]) -> Comment | None:
    """Build a comment from a ``create`` event, or None when the line is malformed."""
    try:
        return Comment(
            id=str(event["id"]),
            at=str(event["at"]),
            page=str(event["page"]),
            element=str(event["element"]),
            author=str(event["author"]),
            kind=str(event["kind"]),
            text=str(event["text"]),
            parent=event.get("parent") or None,
            run=event.get("run") or None,
            pin=_stored_pin(event),
        )
    except KeyError:
        logger.warning("skipping a malformed comment event")
        return None


def _stored_pin(event: dict[str, Any]) -> dict[str, Any] | None:
    """The pin of a stored event; a pin that no longer validates leaves a plain comment."""
    try:
        return clean_pin(event.get("pin"))
    except CommentError:
        logger.warning("ignoring a malformed pin on comment %s", event.get("id"))
        return None


def read_events(path: str | Path) -> list[dict[str, Any]]:
    """Decode the log, skipping lines that are not JSON objects."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    events = []
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("skipping an unreadable line in %s", path)
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def read_comments(runs_root: str | Path) -> list[Comment]:
    """Every comment thread of a runs directory in its current state."""
    return fold_events(read_events(comments_path(runs_root)))


def open_threads(threads: list[Comment]) -> list[Comment]:
    """The threads nobody has resolved yet."""
    return [thread for thread in threads if thread.status == STATUS_OPEN]


def format_threads(threads: list[Comment]) -> str:
    """Render threads as plain text grouped by page, for the terminal."""
    if not threads:
        return "Коментарів немає.\n"
    pages: dict[str, list[Comment]] = {}
    for thread in threads:
        pages.setdefault(thread.page, []).append(thread)
    lines: list[str] = []
    for page, group in pages.items():
        lines.append(f"\n{page}  ({len(group)})")
        for thread in group:
            lines.append(f"  [{thread.id}] {thread.status} · {thread.element}")
            if thread.pin:
                lines.append(f"    📍 мітка: {describe_pin(thread.pin)}")
            for comment in [thread, *thread.replies]:
                indent = "    " if comment is thread else "      ↳ "
                label = KINDS.get(comment.kind, comment.kind)
                lines.append(f"{indent}{comment.at[:16]} {comment.author} ({label}): ")
                lines += [f"{indent}  {row}" for row in comment.text.splitlines()]
                lines += _history_lines(comment, indent)
    return "\n".join(lines) + "\n"


def _history_lines(comment: Comment, indent: str) -> list[str]:
    """Who changed a comment and what it said before, so an edit never hides a question."""
    if not comment.edited_at:
        return []
    lines = [f"{indent}  (змінено {comment.edited_at[:16]}, {comment.edited_by})"]
    for version in comment.history:
        label = KINDS.get(version["kind"], version["kind"])
        first, *rest = version["text"].splitlines() or [""]
        lines.append(f"{indent}  було ({version['at'][:16]}, {version['by']}, {label}): {first}")
        lines += [f"{indent}    {row}" for row in rest]
    return lines


def clean_text(value: Any, limit: int, name: str, required: bool = True) -> str:
    """A trimmed string field within its length cap."""
    if not isinstance(value, str):
        raise CommentError(f"{name}: очікується рядок")
    text = value.strip()
    if required and not text:
        raise CommentError(f"{name}: порожнє значення")
    if len(text) > limit:
        raise CommentError(f"{name}: задовго (максимум {limit} символів)")
    return text


def _fraction(value: Any, name: str) -> float:
    """A coordinate inside its element: a finite number from 0 to 1."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CommentError(f"pin.{name}: очікується число")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise CommentError(f"pin.{name}: очікується число від 0 до 1")
    return round(float(value), 4)


def clean_pin(value: Any) -> dict[str, Any] | None:
    """Validate the position a comment was pinned at.

    Args:
        value: untrusted ``pin`` object of a request or a stored event, or None.

    Returns:
        None when there is no pin, otherwise a mapping with exactly these keys:
        ``scope`` (one of :data:`PIN_SCOPES`), ``x`` and ``y`` (fractions of the
        scope's box), ``row`` (key of the table row, for the ``row`` scope),
        ``col`` (column index in that row, optional) and ``fingerprint`` (what
        the pinned image looked like, optional). Unknown keys are dropped.

    Raises:
        CommentError: the value is not an object or a field is out of range.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise CommentError("pin: очікується об’єкт")
    scope = value.get("scope", PIN_SCOPES[0])
    if scope not in PIN_SCOPES:
        raise CommentError("pin.scope: невідоме значення")
    row, column, fingerprint = value.get("row"), value.get("col"), value.get("fingerprint")
    if scope == "row" and row is None:
        raise CommentError("pin.row: для мітки на рядку потрібен ключ рядка")
    if column is not None and (
        isinstance(column, bool) or not isinstance(column, int) or not 0 <= column <= MAX_PIN_COLUMN
    ):
        raise CommentError("pin.col: очікується номер стовпця")
    return {
        "scope": scope,
        "x": _fraction(value.get("x"), "x"),
        "y": _fraction(value.get("y"), "y"),
        "row": None if row is None else clean_text(row, MAX_KEY_LENGTH, "pin.row"),
        "col": column,
        "fingerprint": None
        if fingerprint is None
        else clean_text(fingerprint, MAX_FINGERPRINT_LENGTH, "pin.fingerprint", False),
    }


def describe_pin(pin: dict[str, Any]) -> str:
    """One line on where a pin sits, for the terminal and the comments page."""
    place = f"x={pin['x']:.2f}, y={pin['y']:.2f}"
    if pin.get("row") is not None:
        column = f", стовпець {pin['col'] + 1}" if pin.get("col") is not None else ""
        return f"рядок «{pin['row']}»{column} ({place})"
    scopes = {"section": "у розділі", "page": "на сторінці", "element": "на елементі"}
    return f"{scopes.get(pin.get('scope'), 'на елементі')} ({place})"


class CommentStore:
    """Appends comment events to the log, one writer at a time.

    Args:
        runs_root: the runs directory the comments belong to.
    """

    def __init__(self, runs_root: str | Path) -> None:
        self.path = comments_path(runs_root)
        self._lock = threading.Lock()

    def threads(self) -> list[Comment]:
        """Every thread in its current state."""
        return fold_events(read_events(self.path))

    def create(self, payload: dict[str, Any], run: str | None = None) -> Comment:
        """Validate and store a new comment or reply.

        Args:
            payload: untrusted fields from the request: ``page``, ``element``,
                ``author``, ``kind``, ``text`` and optionally ``parent`` and
                ``pin`` (kept on a thread's first comment only).
            run: the run the commented page currently shows, if it is a run page.

        Returns:
            The stored comment.

        Raises:
            CommentError: a field is missing, too long or refers to nothing.
        """
        kind = payload.get("kind")
        if kind not in KINDS:
            raise CommentError("kind: невідомий тип коментаря")
        event = {
            "event": EVENT_CREATE,
            "id": secrets.token_hex(ID_BYTES),
            "at": now_stamp(),
            "page": clean_text(payload.get("page"), MAX_KEY_LENGTH, "page"),
            "element": clean_text(payload.get("element"), MAX_KEY_LENGTH, "element"),
            "author": clean_text(payload.get("author", ""), MAX_AUTHOR_LENGTH, "author", False)
            or DEFAULT_AUTHOR,
            "kind": kind,
            "text": clean_text(payload.get("text"), MAX_TEXT_LENGTH, "text"),
            "parent": None,
            "run": run,
            "pin": clean_pin(payload.get("pin")),
        }
        with self._lock:
            events = read_events(self.path)
            if sum(1 for item in events if item.get("event") == EVENT_CREATE) >= MAX_COMMENTS:
                raise CommentError("Забагато коментарів; спершу опрацюйте наявні")
            event["parent"] = _thread_root(events, payload.get("parent"), event["page"])
            if event["parent"] or event["pin"] is None:
                # why: a reply lives in its thread's place; old readers never see a null pin
                del event["pin"]
            self._append(event)
        return _comment_from_event(event)  # type: ignore[return-value]

    def set_status(self, comment_id: str, event_name: str, author: str = "") -> Comment:
        """Resolve or reopen a thread.

        Args:
            comment_id: id of the thread's first comment.
            event_name: ``resolve`` or ``reopen``.
            author: display name of whoever pressed the button.

        Returns:
            The thread in its new state.

        Raises:
            CommentError: the event is unknown or no such thread exists.
        """
        if event_name not in STATUS_EVENTS:
            raise CommentError("Невідома дія")
        actor = clean_text(author, MAX_AUTHOR_LENGTH, "author", False) or DEFAULT_AUTHOR
        with self._lock:
            threads = {thread.id: thread for thread in fold_events(read_events(self.path))}
            if comment_id not in threads:
                raise CommentError("Такого коментаря немає")
            self._append(
                {"event": event_name, "id": comment_id, "at": now_stamp(), "author": actor}
            )
        thread = threads[comment_id]
        thread.status = STATUS_EVENTS[event_name]
        return thread

    def edit(self, comment_id: str, payload: dict[str, Any]) -> Comment:
        """Change the text and kind of a comment or reply; the old version stays in the log.

        Args:
            comment_id: id of the comment to change.
            payload: untrusted fields from the request: ``text``, ``kind`` and
                ``author`` (who is editing, recorded with the change).

        Returns:
            The comment in its new state, with its history.

        Raises:
            CommentNotFoundError: no comment has this id.
            CommentError: the kind is unknown or the text is empty or too long.
        """
        kind = payload.get("kind")
        if kind not in KINDS:
            raise CommentError("kind: невідомий тип коментаря")
        text = clean_text(payload.get("text"), MAX_TEXT_LENGTH, "text")
        editor = clean_text(payload.get("author", ""), MAX_AUTHOR_LENGTH, "author", False)
        event = {
            "event": EVENT_EDIT,
            "id": comment_id,
            "at": now_stamp(),
            "author": editor or DEFAULT_AUTHOR,
            "kind": kind,
            "text": text,
        }
        with self._lock:
            events = read_events(self.path)
            if not any(
                e.get("event") == EVENT_CREATE and e.get("id") == comment_id for e in events
            ):
                raise CommentNotFoundError("Такого коментаря немає")
            self._append(event)
            threads = fold_events([*events, event])
        everyone = [comment for thread in threads for comment in (thread, *thread.replies)]
        return next(comment for comment in everyone if comment.id == comment_id)

    def _append(self, event: dict[str, Any]) -> None:
        """Write one event as one line; the caller holds the lock."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def _thread_root(events: list[dict[str, Any]], parent: Any, page: str) -> str | None:
    """The id of the thread a reply joins: replies to replies stay in one thread."""
    if parent is None or parent == "":
        return None
    created = {item.get("id"): item for item in events if item.get("event") == EVENT_CREATE}
    target = created.get(parent) if isinstance(parent, str) else None
    if target is None or target.get("page") != page:
        raise CommentError("parent: такого коментаря на цій сторінці немає")
    return target.get("parent") or target["id"]


def now_stamp() -> str:
    """Current local time with its UTC offset, to the second."""
    return datetime.now().astimezone().isoformat(timespec="seconds")
