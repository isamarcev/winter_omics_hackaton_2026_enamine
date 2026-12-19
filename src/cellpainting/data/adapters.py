"""Integration boundaries for feature extractors and acquired datasets.

Nothing here is implemented: these are the shapes a teammate's image encoder or
chemistry model has to produce so the rest of the pipeline accepts its output.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import pandas as pd

from cellpainting.config import ManifestConfig
from cellpainting.contracts import ProfileTable


class ImageFeatureExtractor(Protocol):
    """Turns images into profiles while preserving image, plate and well identifiers."""

    def extract(self, images: pd.DataFrame, channels: list[str]) -> ProfileTable:
        """Return cell, image or well profiles for the given images."""
        ...


class ChemistryFeatureExtractor(Protocol):
    """Turns validated structures into numeric fingerprints indexed by compound."""

    def extract(self, structures: pd.DataFrame) -> pd.DataFrame:
        """Return one fingerprint row per unique compound_id."""
        ...


def file_digest(path: str | Path) -> str:
    """SHA-256 of a file, used to prove two runs saw the same bytes."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dataset_manifest(path: str | Path, manifest: ManifestConfig) -> dict[str, object]:
    """Record where an acquired dataset came from and what it weighed."""
    file = Path(path)
    return {
        "path": str(file),
        "url": manifest.url,
        "terms": manifest.terms,
        "subset": manifest.subset,
        "retrieved": manifest.retrieved,
        "verified": datetime.now(UTC).isoformat(),
        "bytes": file.stat().st_size,
        "sha256": file_digest(file),
    }
