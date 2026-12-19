"""A temporary runs directory and a dashboard over it; the real ``runs/`` is never touched."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cellpainting.share.app import Request, Response, ShareApp
from cellpainting.share.auth import COOKIE_NAME, LoginThrottle, Secret, issue_token

HOST = "dashboard.test"
PASSWORD = "correct horse"
REPORT = (
    "<html><body><h1>Звіт</h1><h2>Доза-відповідь</h2>"
    "<img alt='dose response' src='data:image/png;base64,AAAA'>"
    "<table><tbody><tr><td>1</td></tr></tbody></table></body></html>"
)


def make_run(root: Path, source: str, task: str, stamp: str, metrics: dict) -> Path:
    """Create a directory shaped like a finished run and point ``latest`` at it."""
    directory = root / source / task / stamp
    for name in ("meta", "tables", "figures"):
        (directory / name).mkdir(parents=True)
    (directory / "meta" / "metrics.json").write_text(json.dumps(metrics))
    (directory / "report.html").write_text(REPORT, encoding="utf-8")
    (directory / "tables" / "effect.csv").write_text("condition,effect\nDMSO,0.2\n<b>X</b>,7\n")
    (directory / "figures" / "plot.png").write_bytes(b"\x89PNG fake")
    link = directory.parent / "latest"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(stamp)
    return directory


@pytest.fixture
def runs_root(tmp_path: Path) -> Path:
    """Runs of three tasks, one private folder and one file outside the root."""
    root = tmp_path / "runs"
    make_run(root, "enamine-4t1", "warmup", "20261219-100000", {"conditions": 13})
    make_run(root, "enamine-4t1", "compare", "20261219-100500", {"conditions_above_noise": 12})
    make_run(root, "enamine-4t1", "compare", "20261219-110000", {})
    make_run(root, "enamine-4t1-synthetic", "warmup", "20261219-120000", {"conditions": 99})
    (root / "_archive").mkdir()
    (root / "_archive" / "old.html").write_text("<html><body>old</body></html>")
    (root / "_share").mkdir()
    (root / "report-biologists.html").write_text("<html><body><h1>Зведення</h1></body></html>")
    (tmp_path / "outside.txt").write_text("secret outside")
    return root


@pytest.fixture
def app(runs_root: Path) -> ShareApp:
    """The dashboard with a known password and no login delay."""
    secret = Secret(password=PASSWORD, signing_key=b"k" * 32, generated=False)
    return ShareApp(runs_root, secret, throttle=LoginThrottle(delay=0))


@pytest.fixture
def cookie(app: ShareApp) -> str:
    """A valid ``Cookie`` header value."""
    return f"{COOKIE_NAME}={issue_token(app.secret)}"


def get(app: ShareApp, target: str, cookie: str | None = None) -> Response:
    """Send a GET to the application."""
    headers = {"host": HOST, **({"cookie": cookie} if cookie else {})}
    return app.handle(Request("GET", target, headers))


def post(
    app: ShareApp,
    target: str,
    payload: object,
    cookie: str | None = None,
    origin: str | None = f"http://{HOST}",
    content_type: str = "application/json",
) -> Response:
    """Send a JSON POST to the application."""
    headers = {"host": HOST, "content-type": content_type}
    if cookie:
        headers["cookie"] = cookie
    if origin:
        headers["origin"] = origin
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return app.handle(Request("POST", target, headers, body))


def body_json(response: Response) -> dict:
    """Decode a JSON answer."""
    return json.loads(response.body.decode())
