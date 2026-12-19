"""The HTTP side of the dashboard: a local, standard-library server.

It listens on the loopback interface only; people outside reach it through
the tunnel that ``make share`` opens. Requests are translated to the
application in ``app.py`` and back, nothing more.
"""

from __future__ import annotations

import logging
import os
import shutil
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cellpainting.exceptions import CellPaintingError
from cellpainting.share.app import (
    JSON_TYPE,
    MAX_BODY_BYTES,
    SECURITY_HEADERS,
    Request,
    Response,
    ShareApp,
)
from cellpainting.share.auth import PASSWORD_ENV, SECRET_FILE, SHARE_DIR, load_secret

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
DEFAULT_PORT = 8787
PORT_ENV = "SHARE_PORT"
TOO_LARGE_BODY = '{"error": "Завеликий запит"}'.encode()


def default_port(environ: dict[str, str] | None = None) -> int:
    """The port from ``SHARE_PORT``, or the default."""
    value = (os.environ if environ is None else environ).get(PORT_ENV, "").strip()
    if not value:
        return DEFAULT_PORT
    if not value.isdigit():
        raise CellPaintingError(f"{PORT_ENV} must be a port number, got {value!r}")
    return int(value)


def make_handler(app: ShareApp) -> type[BaseHTTPRequestHandler]:
    """Build the request handler class bound to one application."""

    class Handler(BaseHTTPRequestHandler):
        """Translates between the wire and :class:`ShareApp`."""

        server_version = "cellpainting-share"
        sys_version = ""

        def do_GET(self) -> None:  # noqa: N802  (name fixed by http.server)
            """Answer a GET."""
            self._answer(b"")

        def do_POST(self) -> None:  # noqa: N802  (name fixed by http.server)
            """Answer a POST, unless its body is larger than any valid request."""
            length = self.headers.get("Content-Length", "")
            if not length.isdigit() or int(length) > MAX_BODY_BYTES:
                # why: refuse before reading, so an oversized body never reaches memory
                self.close_connection = True
                status = HTTPStatus.REQUEST_ENTITY_TOO_LARGE
                self._send(Response(status=status, body=TOO_LARGE_BODY, content_type=JSON_TYPE))
                return
            self._answer(self.rfile.read(int(length)))

        def _answer(self, body: bytes) -> None:
            headers = {name.lower(): value for name, value in self.headers.items()}
            request = Request(self.command, self.path, headers, body, self.client_address[0])
            self._send(app.handle(request))

        def _send(self, response: Response) -> None:
            size = response.file.stat().st_size if response.file else len(response.body)
            self.send_response(int(response.status))
            self.send_header("Content-Type", response.content_type)
            self.send_header("Content-Length", str(size))
            for name, value in {**SECURITY_HEADERS, **response.headers}.items():
                self.send_header(name, value)
            self.end_headers()
            if response.file:
                with response.file.open("rb") as source:
                    shutil.copyfileobj(source, self.wfile)
            else:
                self.wfile.write(response.body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            """Send access records to the package logger instead of stderr."""
            logger.info("%s %s", self.client_address[0], format % args)

    return Handler


def serve(
    runs_root: str | Path, port: int | None = None, submission_root: str | Path | None = None
) -> None:
    """Serve the dashboard on localhost until interrupted.

    Args:
        runs_root: the runs directory to show.
        port: TCP port; ``SHARE_PORT`` or the default when None.
        submission_root: the approved snapshot to show; next to the runs directory by default.

    Raises:
        CellPaintingError: the runs directory is missing or the port is taken.
    """
    root = Path(runs_root)
    if not root.is_dir():
        raise CellPaintingError(f"No runs directory at {root}; run a workflow first")
    port = default_port() if port is None else port
    secret = load_secret(root)
    app = ShareApp(root, secret, submission_root=Path(submission_root) if submission_root else None)
    try:
        server = ThreadingHTTPServer((HOST, port), make_handler(app))
    except OSError as error:
        raise CellPaintingError(f"Cannot listen on {HOST}:{port}: {error}") from error
    origin = f"${PASSWORD_ENV}" if not secret.generated else str(root / SHARE_DIR / SECRET_FILE)
    logger.info("dashboard: http://%s:%d/  (read-only, loopback only)", HOST, port)
    logger.info("password: %s  (from %s)", secret.password, origin)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("stopping")
    finally:
        server.server_close()
