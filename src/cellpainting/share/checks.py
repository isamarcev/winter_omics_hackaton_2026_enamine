"""Lint and test status shown on the dashboard.

The server never runs anything on request. ``make checks`` runs lint and the
test suite once, from the owner's terminal, and leaves a summary in
``runs/_share/checks.json``; the home page only reads that file.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from cellpainting.share.auth import SHARE_DIR

logger = logging.getLogger(__name__)

CHECKS_FILE = "checks.json"
LINT_COMMAND = (sys.executable, "-m", "ruff", "check", ".")
TEST_COMMAND = (sys.executable, "-m", "pytest", "-q")
GIT_HASH_COMMAND = ("git", "rev-parse", "--short", "HEAD")
GIT_DIRTY_COMMAND = ("git", "status", "--porcelain")
TEST_OUTCOMES = ("passed", "failed", "skipped", "error")
OUTCOME_PATTERN = re.compile(r"(\d+) (passed|failed|skipped|errors?)")


def checks_path(runs_root: str | Path) -> Path:
    """Where the check summary of a runs directory lives."""
    return Path(runs_root) / SHARE_DIR / CHECKS_FILE


def parse_test_counts(output: str) -> dict[str, int]:
    """Read passed / failed / skipped / error counts from pytest's last summary line."""
    counts = dict.fromkeys(TEST_OUTCOMES, 0)
    lines = [line for line in output.splitlines() if OUTCOME_PATTERN.search(line)]
    if lines:
        for number, outcome in OUTCOME_PATTERN.findall(lines[-1]):
            counts[outcome.rstrip("s") if outcome.startswith("error") else outcome] = int(number)
    return counts


def _run(command: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
    """Run a fixed command of this module and capture what it says."""
    return subprocess.run(command, capture_output=True, text=True, check=False)


def git_state() -> tuple[str | None, bool]:
    """Short hash of HEAD and whether the working tree has uncommitted changes."""
    commit = _run(GIT_HASH_COMMAND).stdout.strip() or None
    return commit, bool(_run(GIT_DIRTY_COMMAND).stdout.strip())


def run_checks(runs_root: str | Path) -> dict[str, Any]:
    """Run lint and tests once and store the summary.

    Args:
        runs_root: the runs directory; the summary goes to its ``_share`` folder.

    Returns:
        The summary that was written.
    """
    lint = _run(LINT_COMMAND)
    tests = _run(TEST_COMMAND)
    commit, dirty = git_state()
    summary = {
        "at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": commit,
        "uncommitted_changes": dirty,
        "lint": {"ok": lint.returncode == 0},
        "tests": {"ok": tests.returncode == 0, **parse_test_counts(tests.stdout)},
    }
    destination = checks_path(runs_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("wrote %s", destination)
    return summary


def read_checks(runs_root: str | Path) -> dict[str, Any] | None:
    """The last stored summary, or None when checks have not been run."""
    try:
        summary = json.loads(checks_path(runs_root).read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return summary if isinstance(summary, dict) else None
