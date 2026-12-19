"""Run directories.

Every run writes to its own directory named by time and task, so ``ls runs/``
reads as a history. Artifacts go through this object rather than through bare
paths, which keeps naming and serialization in one place.
"""

from __future__ import annotations

import json
import logging
import platform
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
TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "pyarrow",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "joblib",
)


@dataclass
class RunDir:
    """One run's output directory."""

    path: Path
    started: float = field(default_factory=time.monotonic)

    @classmethod
    def create(cls, base: str | Path, task: str, label: str | None = None) -> RunDir:
        """Create ``<base>/<timestamp>-<task>[-<label>]`` and return it."""
        stamp = datetime.now().strftime(TIMESTAMP_FORMAT)
        name = f"{stamp}-{task}" + (f"-{label}" if label else "")
        path = Path(base) / name
        path.mkdir(parents=True, exist_ok=False)
        logger.info("run directory %s", path)
        return cls(path)

    @property
    def elapsed(self) -> float:
        """Seconds since the run directory was created."""
        return time.monotonic() - self.started

    def json(self, name: str, payload: Any) -> Path:
        """Write a JSON artifact."""
        destination = self.path / f"{name}.json"
        destination.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str))
        return destination

    def table(self, name: str, frame: pd.DataFrame, index: bool = False) -> Path:
        """Write a table as Parquet, or as CSV when the name says ``.csv``."""
        if name.endswith(".csv"):
            destination = self.path / name
            frame.to_csv(destination, index=index)
        else:
            destination = self.path / f"{name}.parquet"
            frame.to_parquet(destination, index=index)
        return destination

    def text(self, name: str, content: str) -> Path:
        """Write a text artifact such as the run report."""
        destination = self.path / name
        destination.write_text(content)
        return destination

    def model(self, name: str, obj: Any) -> Path:
        """Persist a fitted object with joblib."""
        destination = self.path / f"{name}.joblib"
        joblib.dump(obj, destination)
        return destination

    def figure_path(self, name: str) -> Path:
        """Where a figure with this name belongs."""
        return self.path / f"{name.replace('/', '_')}.png"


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
