"""Request handling of the dashboard, independent of sockets.

:meth:`ShareApp.handle` maps a :class:`Request` to a :class:`Response`; the
HTTP server in ``server.py`` only translates between these and the wire. The
application reads the runs directory and appends comments — it has no route
that runs the pipeline or any command.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlsplit

from cellpainting.share.approved import (
    APPROVED_PATH,
    SUBMISSION_PREFIX,
    Approved,
    read_approved,
)
from cellpainting.share.auth import (
    COOKIE_MAX_AGE_SECONDS,
    COOKIE_NAME,
    LoginThrottle,
    Secret,
    issue_token,
    password_matches,
    token_is_valid,
)
from cellpainting.share.checks import read_checks
from cellpainting.share.comments import (
    STATUS_EVENTS,
    CommentError,
    CommentNotFoundError,
    CommentStore,
)
from cellpainting.share.discovery import (
    BIOLOGISTS_REPORT,
    FILES_PREFIX,
    discover_runs,
    find_direction,
    page_href,
    page_key,
)
from cellpainting.share.files import BINARY_TYPE, content_type, read_csv_preview, resolve_path
from cellpainting.share.listing import (
    approved_page,
    comments_page,
    csv_page,
    directory_page,
    markdown_page,
)
from cellpainting.share.pages import count_open, direction_page, home_page, login_page, message_page
from cellpainting.share.task_page import TASKS_PATH, tasks_page
from cellpainting.share.tasks import TaskError, TaskStore, read_tasks
from cellpainting.share.widget import inject_widget
from cellpainting.submission.snapshot import DEFAULT_DESTINATION

logger = logging.getLogger(__name__)

HTML_TYPE = "text/html; charset=utf-8"
JSON_TYPE = "application/json; charset=utf-8"
LOGIN_PATH = "/login"
API_PREFIX = "/api/"
COMMENTS_API = "/api/comments"
TASKS_API = "/api/tasks/"
#: Last path segment of a task write and the store method it calls.
TASK_ACTIONS = ("status", "step")
DIRECTION_PREFIX = "/d/"
MAX_BODY_BYTES = 16 * 1024
#: Sent with every answer: nothing is cached, framed or loaded from elsewhere.
SECURITY_HEADERS = {
    "Cache-Control": "private, no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "SAMEORIGIN",
    "Referrer-Policy": "same-origin",
    "X-Robots-Tag": "noindex, nofollow",
    "Content-Security-Policy": (
        "default-src 'self' 'unsafe-inline' data:; form-action 'self'; frame-ancestors 'self'"
    ),
}


@dataclass(frozen=True)
class Request:
    """What the application needs to know about an HTTP request.

    Attributes:
        method: ``GET`` or ``POST``.
        target: the request target as sent: path and optional query.
        headers: header values keyed by lower-case name.
        body: raw request body.
        client: address of the peer, used when no proxy header names one.
    """

    method: str
    target: str
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""
    client: str = "local"

    @property
    def path(self) -> str:
        """Decoded path without the query."""
        return unquote(urlsplit(self.target).path)

    @property
    def query(self) -> dict[str, str]:
        """First value of every query parameter."""
        return {key: values[0] for key, values in parse_qs(urlsplit(self.target).query).items()}


@dataclass
class Response:
    """An answer for the HTTP layer to send.

    Attributes:
        status: HTTP status code.
        body: bytes to send, unless ``file`` is set.
        content_type: value of the ``Content-Type`` header.
        headers: extra headers.
        file: a file to stream instead of ``body``.
    """

    status: int = HTTPStatus.OK
    body: bytes = b""
    content_type: str = HTML_TYPE
    headers: dict[str, str] = field(default_factory=dict)
    file: Path | None = None


def _html(document: str, status: int = HTTPStatus.OK) -> Response:
    """An HTML answer."""
    return Response(status=status, body=document.encode("utf-8"))


def _json(payload: dict[str, Any], status: int = HTTPStatus.OK) -> Response:
    """A JSON answer."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return Response(status=status, body=body, content_type=JSON_TYPE)


def _error(message: str, status: int) -> Response:
    """A JSON error the widget can show."""
    return _json({"error": message}, status)


def _redirect(location: str) -> Response:
    """A temporary redirect."""
    return Response(status=HTTPStatus.FOUND, headers={"Location": location})


@dataclass
class ShareApp:
    """The dashboard over one runs directory.

    Attributes:
        runs_root: the directory with run directories and the ``_share`` folder.
        secret: password and cookie signing key.
        store: where comments are appended.
        tasks: where task progress is appended.
        submission_root: the approved snapshot; next to the runs directory by default.
        throttle: counter of failed logins.
    """

    runs_root: Path
    secret: Secret
    store: CommentStore = field(init=False)
    tasks: TaskStore = field(init=False)
    throttle: LoginThrottle = field(default_factory=LoginThrottle)
    submission_root: Path | None = None

    def __post_init__(self) -> None:
        self.runs_root = Path(self.runs_root)
        if self.submission_root is None:
            self.submission_root = self.runs_root.resolve().parent / DEFAULT_DESTINATION
        self.submission_root = Path(self.submission_root)
        self.store = CommentStore(self.runs_root)
        self.tasks = TaskStore(self.runs_root)

    def handle(self, request: Request) -> Response:
        """Answer one request; every route but the login needs a valid cookie."""
        if request.method == "POST":
            return self._post(request)
        if request.method != "GET":
            return _error("Метод не підтримується", HTTPStatus.METHOD_NOT_ALLOWED)
        if request.path == LOGIN_PATH:
            return _html(login_page())
        if not self._is_authenticated(request):
            return self._refuse(request)
        return self._get(request)

    def _is_authenticated(self, request: Request) -> bool:
        """Whether the request carries a cookie this server signed."""
        try:
            cookie = SimpleCookie(request.headers.get("cookie", ""))
        except CookieError:
            return False
        morsel = cookie.get(COOKIE_NAME)
        return token_is_valid(self.secret, morsel.value if morsel else None)

    def _refuse(self, request: Request) -> Response:
        """Send a browser to the login page and an API caller a 401."""
        if request.path.startswith(API_PREFIX) or request.method == "POST":
            return _error("Потрібен вхід", HTTPStatus.UNAUTHORIZED)
        return _redirect(f"{LOGIN_PATH}?next={quote(request.target, safe='')}")

    def _get(self, request: Request) -> Response:
        """Route an authenticated GET."""
        path = request.path
        if path == "/":
            return self._home()
        if path == "/comments":
            return self._comments_page(request)
        if path == TASKS_PATH:
            tasks, problem = read_tasks(self.runs_root)
            document = tasks_page(tasks, problem, self.store.threads(), request.query)
            return _html(self._widget(document, TASKS_PATH))
        if path == COMMENTS_API:
            page = request.query.get("page", "")
            threads = [thread for thread in self.store.threads() if thread.page == page]
            return _json({"threads": [thread.to_dict() for thread in threads]})
        if path.startswith(DIRECTION_PREFIX):
            return self._direction(path)
        if path.startswith(FILES_PREFIX):
            return self._file(request, self.runs_root, FILES_PREFIX)
        if path == APPROVED_PATH:
            return _html(self._widget(approved_page(self._approved(), self._open_count()), path))
        if path.startswith(SUBMISSION_PREFIX) and self.submission_root.is_dir():
            return self._file(request, self.submission_root, SUBMISSION_PREFIX)
        return self._not_found()

    def _not_found(self) -> Response:
        """The same answer for missing, private and out-of-bounds paths."""
        text = "Такої сторінки чи файлу тут немає."
        document = message_page("Не знайдено", text, self._open_count())
        # why: an empty page key takes no comments; the page still gets the navigation drawer
        return _html(self._widget(document, "", anchors=False), HTTPStatus.NOT_FOUND)

    def _home(self) -> Response:
        """The landing page."""
        threads = self.store.threads()
        document = home_page(
            discover_runs(self.runs_root),
            threads,
            read_checks(self.runs_root),
            (self.runs_root / BIOLOGISTS_REPORT).is_file(),
            tasks=read_tasks(self.runs_root)[0],
            approved=self._approved(),
        )
        return _html(self._widget(document, "/"))

    def _direction(self, path: str) -> Response:
        """One direction's runs."""
        direction = find_direction(path[len(DIRECTION_PREFIX) :].strip("/"))
        if direction is None:
            return self._not_found()
        document = direction_page(
            direction, discover_runs(self.runs_root), self.store.threads(), self._approved()
        )
        return _html(self._widget(document, f"{DIRECTION_PREFIX}{direction.slug}"))

    def _comments_page(self, request: Request) -> Response:
        """Every comment, with status toggles but no comment buttons of its own."""
        query = request.query
        document = comments_page(
            self.store.threads(),
            self.runs_root,
            query.get("status", ""),
            query.get("direction", ""),
        )
        return _html(self._widget(document, "/comments", anchors=False))

    def _approved(self) -> Approved | None:
        """The approved snapshot compared with the current runs; None when there is none."""
        return read_approved(self.submission_root, self.runs_root)

    def _file(self, request: Request, root: Path, prefix: str) -> Response:
        """A file or directory of a served tree, shown the way a browser reads it best."""
        raw_path = urlsplit(request.target).path
        resolved = resolve_path(root, raw_path[len(prefix) :])
        if resolved is None:
            return self._not_found()
        path = request.path
        key, run = page_key(self.runs_root, path)
        if resolved.is_dir():
            if not path.endswith("/"):
                return _redirect(quote(path) + "/")
            document = directory_page(resolved, path, self._open_count())
            return _html(self._widget(document, key, run))
        if resolved.suffix.lower() == ".html":
            document = resolved.read_text(encoding="utf-8", errors="replace")
            return _html(self._widget(document, key, run))
        if resolved.suffix.lower() == ".csv" and "raw" not in request.query:
            document = csv_page(read_csv_preview(resolved), path, self._open_count())
            return _html(self._widget(document, key, run))
        if resolved.suffix.lower() == ".md" and "raw" not in request.query:
            text = resolved.read_text(encoding="utf-8", errors="replace")
            document = markdown_page(text, path, self._open_count())
            return _html(self._widget(document, key, run))
        kind = content_type(resolved)
        headers = {"Content-Disposition": "attachment"} if kind == BINARY_TYPE else {}
        return Response(content_type=kind, headers=headers, file=resolved)

    def _widget(
        self, document: str, page: str, run: str | None = None, anchors: bool = True
    ) -> str:
        """A page with the comment widget and the navigation drawer added."""
        return inject_widget(document, page, run, anchors, self._open_count())

    def _open_count(self) -> int:
        """Open threads, for the navigation."""
        return count_open(self.store.threads())

    def _post(self, request: Request) -> Response:
        """Route a POST: same origin, JSON object, then login or an authenticated write."""
        if not _is_same_origin(request):
            return _error("Запит з іншого сайту відхилено", HTTPStatus.FORBIDDEN)
        if len(request.body) > MAX_BODY_BYTES:
            return _error("Завеликий запит", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        payload = _json_object(request)
        if payload is None:
            return _error("Очікується JSON-об’єкт", HTTPStatus.BAD_REQUEST)
        if request.path == LOGIN_PATH:
            return self._login(request, payload)
        if not self._is_authenticated(request):
            return self._refuse(request)
        try:
            return self._write(request, payload)
        except CommentNotFoundError as error:
            return _error(str(error), HTTPStatus.NOT_FOUND)
        except (CommentError, TaskError) as error:
            return _error(str(error), HTTPStatus.BAD_REQUEST)

    def _login(self, request: Request, payload: dict[str, Any]) -> Response:
        """Check the password and hand out the cookie."""
        client = _client_key(request)
        if self.throttle.is_blocked(client):
            return _error("Забагато спроб. Зачекайте кілька хвилин.", HTTPStatus.TOO_MANY_REQUESTS)
        password = payload.get("password")
        if not isinstance(password, str) or not password_matches(self.secret, password):
            self.throttle.record_failure(client)
            logger.warning("failed login from %s", client)
            return _error("Невірний пароль", HTTPStatus.FORBIDDEN)
        # why: the tunnel terminates TLS, so only its header says the browser used https
        secure = "; Secure" if request.headers.get("x-forwarded-proto") == "https" else ""
        cookie = (
            f"{COOKIE_NAME}={issue_token(self.secret)}; Max-Age={COOKIE_MAX_AGE_SECONDS}; "
            f"Path=/; HttpOnly; SameSite=Lax{secure}"
        )
        response = _json({"ok": True})
        response.headers["Set-Cookie"] = cookie
        return response

    def _write(self, request: Request, payload: dict[str, Any]) -> Response:
        """Create a comment, change a thread's status or record task progress."""
        path = request.path
        if path.startswith(TASKS_API):
            return self._task_write(path[len(TASKS_API) :].split("/"), payload)
        if path == COMMENTS_API:
            page = payload.get("page")
            # why: the key has no run in it; today's URL of the page says which run it shows
            current = page_href(self.runs_root, page) if isinstance(page, str) else ""
            _, run = page_key(self.runs_root, current)
            comment = self.store.create(payload, run)
            return _json({"comment": comment.to_dict()}, HTTPStatus.CREATED)
        parts = path[len(COMMENTS_API) :].strip("/").split("/")
        if path.startswith(COMMENTS_API + "/") and len(parts) == 2 and parts[1] == "edit":
            return _json({"comment": self.store.edit(parts[0], payload).to_dict()})
        if path.startswith(COMMENTS_API + "/") and len(parts) == 2 and parts[1] == "status":
            action = payload.get("action")
            if action not in STATUS_EVENTS:
                raise CommentError("action: очікується resolve або reopen")
            author = payload.get("author") if isinstance(payload.get("author"), str) else ""
            thread = self.store.set_status(parts[0], action, author)
            return _json({"comment": thread.to_dict()})
        return _error("Такого маршруту немає", HTTPStatus.NOT_FOUND)

    def _task_write(self, parts: list[str], payload: dict[str, Any]) -> Response:
        """Record a task's new status or a ticked step."""
        if len(parts) != 2 or parts[1] not in TASK_ACTIONS:
            return _error("Такого маршруту немає", HTTPStatus.NOT_FOUND)
        author = payload.get("author")
        if parts[1] == "status":
            self.tasks.set_status(parts[0], payload.get("status"), author, payload.get("note"))
        else:
            self.tasks.set_step(parts[0], payload.get("step"), payload.get("checked"), author)
        return _json({"ok": True})


def _json_object(request: Request) -> dict[str, Any] | None:
    """The request body as a JSON object, or None when it is anything else."""
    if "application/json" not in request.headers.get("content-type", "").lower():
        return None
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _is_same_origin(request: Request) -> bool:
    """Whether a POST comes from a page this server (or its tunnel) served."""
    source = request.headers.get("origin") or request.headers.get("referer") or ""
    origin_host = urlsplit(source).netloc
    own_hosts = {request.headers.get("host"), request.headers.get("x-forwarded-host")}
    return bool(origin_host) and origin_host in own_hosts


def _client_key(request: Request) -> str:
    """Who to count a failed login against: the address the tunnel reports, else the peer."""
    forwarded = request.headers.get("x-forwarded-for", "")
    # why: a client can prepend anything; the last entry is the one the tunnel added
    return forwarded.split(",")[-1].strip() or request.client
