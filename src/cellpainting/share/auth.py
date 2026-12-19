"""Password check and the signed cookie that remembers a browser.

The password is shared by the whole team, so the cookie carries no identity:
it only proves that this browser entered the current password before the
expiry time. Changing the password invalidates every cookie.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

SHARE_DIR = "_share"
SECRET_FILE = "secret.json"
PASSWORD_ENV = "SHARE_PASSWORD"
COOKIE_NAME = "share_auth"
COOKIE_MAX_AGE_SECONDS = 30 * 24 * 60 * 60
GENERATED_PASSWORD_BYTES = 9
SIGNING_KEY_BYTES = 32
SECRET_FILE_MODE = 0o600

FAILURE_WINDOW_SECONDS = 300
MAX_FAILURES_PER_CLIENT = 8
MAX_FAILURES_TOTAL = 60
FAILURE_DELAY_SECONDS = 1.0


@dataclass(frozen=True)
class Secret:
    """What the server needs to authenticate a browser.

    Attributes:
        password: the shared password people type on the login page.
        signing_key: key of the HMAC that signs cookies.
        generated: True when the password was generated here, not set by the owner.
    """

    password: str
    signing_key: bytes
    generated: bool


def load_secret(runs_root: str | Path, environ: dict[str, str] | None = None) -> Secret:
    """Read the password and signing key, creating them on first use.

    Args:
        runs_root: the runs directory; the secret lives in its ``_share`` folder.
        environ: environment to read ``SHARE_PASSWORD`` from; the process one by default.

    Returns:
        The secret. A password from the environment wins over the stored one
        and is never written to disk.
    """
    environ = os.environ if environ is None else environ
    path = Path(runs_root) / SHARE_DIR / SECRET_FILE
    stored = _read_secret_file(path)
    if not stored.get("signing_key") or not stored.get("password"):
        stored = {
            "password": stored.get("password") or secrets.token_urlsafe(GENERATED_PASSWORD_BYTES),
            "signing_key": stored.get("signing_key") or secrets.token_hex(SIGNING_KEY_BYTES),
        }
        _write_secret_file(path, stored)
    from_environment = environ.get(PASSWORD_ENV, "").strip()
    return Secret(
        password=from_environment or stored["password"],
        signing_key=bytes.fromhex(stored["signing_key"]),
        generated=not from_environment,
    )


def _read_secret_file(path: Path) -> dict[str, str]:
    """The stored secret, or an empty mapping when it is missing or unreadable."""
    try:
        content = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return content if isinstance(content, dict) else {}


def _write_secret_file(path: Path, content: dict[str, str]) -> None:
    """Store the secret readable by the owner only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n")
    path.chmod(SECRET_FILE_MODE)
    logger.info("wrote %s", path)


def password_matches(secret: Secret, candidate: str) -> bool:
    """Compare a typed password with the real one in constant time."""
    return hmac.compare_digest(secret.password.encode(), candidate.encode())


def _signature(secret: Secret, expires_at: int) -> str:
    """MAC over the expiry and the password, so a new password voids old cookies."""
    password_digest = hashlib.sha256(secret.password.encode()).hexdigest()
    message = f"{expires_at}|{password_digest}".encode()
    return hmac.new(secret.signing_key, message, hashlib.sha256).hexdigest()


def issue_token(secret: Secret, now: float | None = None) -> str:
    """Make the cookie value for a browser that just logged in."""
    expires_at = int((time.time() if now is None else now) + COOKIE_MAX_AGE_SECONDS)
    return f"{expires_at}.{_signature(secret, expires_at)}"


def token_is_valid(secret: Secret, token: str | None, now: float | None = None) -> bool:
    """Whether a cookie value was issued by this server and has not expired."""
    if not token:
        return False
    expiry_text, _, signature = token.partition(".")
    if not expiry_text.isdigit() or not signature:
        return False
    expires_at = int(expiry_text)
    if expires_at < (time.time() if now is None else now):
        return False
    return hmac.compare_digest(_signature(secret, expires_at), signature)


@dataclass
class LoginThrottle:
    """Counts failed logins so the password cannot be guessed by brute force.

    Attributes:
        delay: seconds every failed attempt is held before it is answered.
    """

    delay: float = FAILURE_DELAY_SECONDS
    _failures: list[tuple[float, str]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def is_blocked(self, client: str, now: float | None = None) -> bool:
        """Whether this client, or everyone together, failed too often recently."""
        now = time.time() if now is None else now
        with self._lock:
            self._failures = [
                (at, who) for at, who in self._failures if now - at < FAILURE_WINDOW_SECONDS
            ]
            own = sum(1 for _, who in self._failures if who == client)
            return own >= MAX_FAILURES_PER_CLIENT or len(self._failures) >= MAX_FAILURES_TOTAL

    def record_failure(self, client: str, now: float | None = None) -> None:
        """Remember a wrong password and slow the answer down."""
        with self._lock:
            self._failures.append((time.time() if now is None else now, client))
        if self.delay:
            time.sleep(self.delay)
