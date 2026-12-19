"""Run directories.

Every run writes to ``<base>/<source>/<task>/<timestamp>/``: the data it ran on
comes first, so runs on the synthetic fixture never sit next to runs on real
plates, and ``ls`` inside a task reads as a history. Inside a run the files are
sorted by who opens them: reports at the top, ``tables/`` and ``figures/`` for
people, ``meta/`` for machines. Artifacts go through this object rather than
through bare paths, which keeps naming and serialization in one place.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from cellpainting.data.adapters import file_digest

logger = logging.getLogger(__name__)

TIMESTAMP_FORMAT = "%Y%m%d-%H%M%S"
TABLES_DIR = "tables"
FIGURES_DIR = "figures"
META_DIR = "meta"
LATEST_LINK = "latest"
UNNAMED = "unnamed"
#: Everything outside this set is replaced when a label becomes a directory name.
UNSAFE_CHARACTERS = re.compile(r"[^A-Za-z0-9._-]+")
TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "pyarrow",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "joblib",
)


def safe_name(label: str) -> str:
    """Turn a free-text label into a single, portable path component."""
    cleaned = UNSAFE_CHARACTERS.sub("-", label.strip()).strip("-.")
    return cleaned or UNNAMED


@dataclass
class RunDir:
    """One run's output directory."""

    path: Path
    started: float = field(default_factory=time.monotonic)

    @classmethod
    def create(cls, base: str | Path, task: str, source: str) -> RunDir:
        """Create ``<base>/<source>/<task>/<timestamp>/`` with its subfolders.

        Args:
            base: the directory that holds every run.
            task: the workflow name.
            source: what the data is; sanitized into a directory name.

        Returns:
            The new run directory. A second run within the same second gets
            ``-2``, ``-3``, … appended instead of failing.
        """
        parent = Path(base) / safe_name(source) / safe_name(task)
        parent.mkdir(parents=True, exist_ok=True)
        path = _claim_directory(parent, datetime.now().strftime(TIMESTAMP_FORMAT))
        for name in (TABLES_DIR, FIGURES_DIR, META_DIR):
            (path / name).mkdir()
        logger.info("run directory %s", path)
        return cls(path)

    @property
    def elapsed(self) -> float:
        """Seconds since the run directory was created."""
        return time.monotonic() - self.started

    @property
    def name(self) -> str:
        """``<source>/<task>/<timestamp>``: how a person refers to this run."""
        return "/".join(self.path.parts[-3:])

    def json(self, name: str, payload: Any) -> Path:
        """Write a JSON artifact into ``meta/``."""
        destination = self.path / META_DIR / f"{name}.json"
        destination.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str))
        return destination

    def table(self, name: str, frame: pd.DataFrame, index: bool = False) -> Path:
        """Write a CSV into ``tables/`` when the name says ``.csv``, else Parquet into ``meta/``."""
        if name.endswith(".csv"):
            destination = self.path / TABLES_DIR / name
            frame.to_csv(destination, index=index)
        else:
            destination = self.path / META_DIR / f"{name}.parquet"
            frame.to_parquet(destination, index=index)
        return destination

    def text(self, name: str, content: str) -> Path:
        """Write a text artifact such as the run report at the top of the run."""
        destination = self.path / name
        destination.write_text(content)
        return destination

    def model(self, name: str, obj: Any) -> Path:
        """Persist a fitted object with joblib into ``meta/``."""
        destination = self.path / META_DIR / f"{name}.joblib"
        joblib.dump(obj, destination)
        return destination

    def figure_path(self, name: str) -> Path:
        """Where a figure with this name belongs.

        The name stays readable in the figure's title; on disk spaces become
        hyphens so the file can be linked from HTML and Markdown as is.
        """
        return self.path / FIGURES_DIR / f"{safe_name(name)}.png"

    def listing(self) -> dict[str, list[str]]:
        """Relative paths of everything written so far, per subfolder."""
        return {
            name: sorted(f"{name}/{item.name}" for item in (self.path / name).iterdir())
            for name in (TABLES_DIR, FIGURES_DIR, META_DIR)
        }

    def mark_latest(self) -> None:
        """Point ``<task>/latest`` at this run.

        Called once the run has finished, so the link never leads to a
        half-written directory.
        """
        link = self.path.parent / LATEST_LINK
        staging = self.path.parent / f".{LATEST_LINK}-{os.getpid()}"
        try:
            staging.unlink(missing_ok=True)
            # why: a relative target keeps the link valid when runs/ is moved or copied
            staging.symlink_to(self.path.name, target_is_directory=True)
            os.replace(staging, link)
        except OSError as error:
            # why: a filesystem without symlinks must not cost the run its results
            logger.warning("could not update %s: %s", link, error)


def _claim_directory(parent: Path, stamp: str) -> Path:
    """Create ``parent/stamp``, numbering the name when the second is taken."""
    attempt = 1
    while True:
        path = parent / (stamp if attempt == 1 else f"{stamp}-{attempt}")
        try:
            path.mkdir()
        except FileExistsError:
            attempt += 1
            continue
        return path


def provenance(
    input_paths: list[Path], source: str, elapsed: float, sidecars: dict[str, str]
) -> dict:
    """Describe what produced a run, so two runs can be compared honestly."""
    return {
        "inputs": [{"path": str(path), "sha256": file_digest(path)} for path in input_paths],
        "auxiliary_sha256": sidecars,
        "source": source,
        "python": sys.version,
        "platform": platform.platform(),
        "seconds": round(elapsed, 2),
        "packages": _package_versions(),
    }


def _package_versions() -> dict[str, str]:
    """Installed versions of the packages that can change a number."""
    versions = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:  # pragma: no cover - depends on the environment
            continue
    return versions


def digest_sidecars(paths: dict[str, str | None]) -> dict[str, str]:
    """Hash every auxiliary file a run depended on, skipping the unused ones."""
    return {str(path): file_digest(path) for path in paths.values() if path}
