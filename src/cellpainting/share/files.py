"""Safe access to files under the runs directory.

Every path a browser asks for is resolved here and nowhere else, so the rules
live in one place: nothing outside the runs directory, nothing from the
archive, the share folder or dot-files, and symlinks are followed only while
they stay inside (the ``latest`` links do).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

from cellpainting.reporting.index import IGNORED_PREFIXES

MAX_CSV_ROWS = 200
BINARY_TYPE = "application/octet-stream"
#: Extension to content type; anything else is offered as a download.
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".log": "text/plain; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
}


@dataclass(frozen=True)
class CsvPreview:
    """The top of a CSV table.

    Attributes:
        header: column names.
        rows: at most :data:`MAX_CSV_ROWS` data rows.
        total_rows: number of data rows in the whole file.
    """

    header: list[str]
    rows: list[list[str]]
    total_rows: int


def _is_hidden(parts: tuple[str, ...]) -> bool:
    """Whether any path segment is private: ``_archive``, ``_share``, dot-files."""
    return any(part.startswith(IGNORED_PREFIXES) for part in parts)


def resolve_path(runs_root: str | Path, relative_url: str) -> Path | None:
    """Map a URL path to a file or directory the dashboard may show.

    Args:
        runs_root: the runs directory.
        relative_url: the URL path after ``/files/``, still percent-encoded.

    Returns:
        The resolved path, or None when it does not exist, leaves the runs
        directory (also through a symlink) or touches a private segment.
    """
    root = Path(runs_root).resolve()
    requested = tuple(part for part in unquote(relative_url).split("/") if part)
    if "\x00" in relative_url or _is_hidden(requested) or ".." in requested:
        return None
    try:
        resolved = root.joinpath(*requested).resolve(strict=True)
        inside = resolved.relative_to(root)
    except (OSError, ValueError):
        return None
    # why: a symlink with an innocent name may still point into the archive
    if _is_hidden(inside.parts):
        return None
    return resolved


def content_type(path: Path) -> str:
    """Content type by extension; unknown files are plain downloads."""
    return CONTENT_TYPES.get(path.suffix.lower(), BINARY_TYPE)


def list_directory(directory: Path) -> list[Path]:
    """Visible entries of a directory: folders first, then files, by name."""
    entries = [
        child for child in directory.iterdir() if not child.name.startswith(IGNORED_PREFIXES)
    ]
    return sorted(entries, key=lambda child: (not child.is_dir(), child.name))


def read_csv_preview(path: Path, limit: int = MAX_CSV_ROWS) -> CsvPreview:
    """Read the header and the first rows of a CSV file, counting the rest."""
    rows: list[list[str]] = []
    total = 0
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        for row in reader:
            total += 1
            if len(rows) < limit:
                rows.append(row)
    return CsvPreview(header=header, rows=rows, total_rows=total)
