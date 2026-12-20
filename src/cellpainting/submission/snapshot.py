"""Building and reading the approved snapshot.

A snapshot is a plain copy: no symlinks, no references back into ``runs/``.
It is built in a temporary directory next to its destination and swapped in
only when complete, so a failed build never leaves half a folder behind.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from cellpainting.exceptions import CellPaintingError
from cellpainting.reporting.artifacts import FIGURES_DIR, LATEST_LINK, META_DIR, TABLES_DIR
from cellpainting.share.checks import git_state
from cellpainting.submission.headline import copy_headline_tables, write_exclusion

logger = logging.getLogger(__name__)

DEFAULT_DESTINATION = "submission"
MANIFEST_NAME = "MANIFEST.json"
README_NAME = "README.md"
WARMUP_TABLE_NAME = "warmup_conditions.csv"
WARMUP_SOURCE_TABLE = "warmup_metrics.csv"
#: Run metadata worth keeping; the parquet and joblib files next to them are internal.
META_FILES = ("metrics.json", "config.json", "provenance.json")
HASH_CHUNK_BYTES = 1 << 20
#: The one-off studies: a plain folder under the runs root, not a pipeline run.
RESEARCH_FOLDER = "research"
RESEARCH_PATTERNS = ("*.csv", "*.png", "*.html")
RESEARCH_COMMAND = "make research"
#: Column of ``warmup_metrics.csv`` and its header in the table the organizers ask for.
WARMUP_COLUMNS = {
    "condition_id": "condition",
    "mean_count": "mean_cell_count",
    "cv_percent": "cv_percent",
    "count_percent_of_control": "percent_of_dmso",
    "effect_rms": "effect_strength",
    "reproducibility": "reproducibility",
    "has_signal": "has_signal",
}


class SubmissionError(CellPaintingError):
    """The snapshot cannot be built from what is in the runs directory."""


@dataclass(frozen=True)
class Part:
    """One task's share of the snapshot.

    Attributes:
        folder: where it goes inside the snapshot; also its key in the manifest.
        title: what people see.
        source: data source directory under the runs root.
        task: workflow name.
        command: how to produce the run when it is missing.
        with_figures: whether the run's figures are copied as well as its tables.
    """

    folder: str
    title: str
    source: str
    task: str
    command: str
    with_figures: bool = True


#: The whole mapping from snapshot folders to runs; ``--source`` overrides ``source``.
PARTS = (
    Part(
        "warmup",
        "Warm-up",
        "enamine-4t1",
        "warmup",
        "uv run cellpainting run --config configs/enamine.yaml",
    ),
    Part(
        "main",
        "Основне завдання",
        "enamine-4t1",
        "compare",
        "uv run cellpainting run --config configs/enamine_compare.yaml",
    ),
    Part(
        "bonus",
        "Бонус",
        "enamine-mdamb231",
        "moa",
        "uv run cellpainting run --config configs/enamine_bonus.yaml",
    ),
    Part(
        "bonus/reference",
        "Бонус: референс LINCS",
        "lincs-cpg0004-a549",
        "moa_reference",
        "make reference",
        with_figures=False,
    ),
)
WARMUP_PART = PARTS[0].folder


def parts_with_sources(overrides: dict[str, str] | None = None) -> tuple[Part, ...]:
    """The snapshot parts, with data sources replaced where asked.

    Args:
        overrides: snapshot folder (``warmup``, ``main``, ``bonus``,
            ``bonus/reference``) to the source directory to read instead.

    Raises:
        SubmissionError: an override names a folder the snapshot does not have.
    """
    overrides = overrides or {}
    unknown = sorted(set(overrides) - {part.folder for part in PARTS})
    if unknown:
        known = ", ".join(part.folder for part in PARTS)
        raise SubmissionError(f"Unknown snapshot part {unknown[0]!r}; known parts: {known}")
    return tuple(
        Part(
            part.folder,
            part.title,
            overrides.get(part.folder, part.source),
            part.task,
            part.command,
            part.with_figures,
        )
        for part in PARTS
    )


def sha256_of(path: Path) -> str:
    """Hex digest of a file's content."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _latest_run(runs_root: Path, part: Part) -> Path:
    """The finished run a part is copied from.

    Raises:
        SubmissionError: there is no finished run; the message says what to run.
    """
    link = runs_root / part.source / part.task / LATEST_LINK
    run = link.resolve()
    if not (run / META_DIR / "metrics.json").is_file():
        raise SubmissionError(
            f"No finished run for {part.title}: {link} is missing. Run `{part.command}` first."
        )
    return run


def _copy_part(run: Path, target: Path, with_figures: bool) -> list[Path]:
    """Copy one run's tables, figures and metadata; return what was written."""
    wanted = [(run / TABLES_DIR, "*.csv", target / TABLES_DIR)]
    if with_figures:
        wanted.append((run / FIGURES_DIR, "*.png", target / FIGURES_DIR))
    written: list[Path] = []
    target.mkdir(parents=True, exist_ok=True)
    for source_dir, pattern, target_dir in wanted:
        target_dir.mkdir(parents=True, exist_ok=True)
        for source in sorted(source_dir.glob(pattern)):
            # why: copyfile follows links, so the snapshot never points back into runs/
            written.append(Path(shutil.copyfile(source, target_dir / source.name)))
    for name in META_FILES:
        if (run / META_DIR / name).is_file():
            written.append(Path(shutil.copyfile(run / META_DIR / name, target / name)))
    return written


def _copy_research(runs_root: Path, target: Path) -> list[Path]:
    """Copy the tables, figures and pages of the one-off studies; return what was written.

    The scripts and the notes they read stay where they are; a missing or empty folder
    copies nothing and is not an error, because the studies are not part of the assignment.
    """
    source = runs_root / RESEARCH_FOLDER
    found = sorted(
        {path for pattern in RESEARCH_PATTERNS for path in source.glob(pattern) if path.is_file()}
    )
    if not found:
        logger.warning("no study outputs in %s; the snapshot is built without them", source)
        return []
    target.mkdir(parents=True, exist_ok=True)
    return [Path(shutil.copyfile(path, target / path.name)) for path in found]


def _research_entry(written: list[Path], root: Path) -> dict[str, Any] | None:
    """What the manifest says about the studies, or None when there were none to copy."""
    if not written:
        return None
    return {
        "source": RESEARCH_FOLDER,
        "command": RESEARCH_COMMAND,
        "files": _file_entries(written, root),
    }


def write_warmup_table(metrics_table: Path, destination: Path) -> Path:
    """Write the per-condition warm-up table under clear headers, numbers untouched.

    Args:
        metrics_table: the run's ``warmup_metrics.csv``.
        destination: where the table the organizers ask for goes.

    Raises:
        SubmissionError: the run's table is missing or lacks an expected column.
    """
    if not metrics_table.is_file():
        raise SubmissionError(f"The warm-up run has no {metrics_table.name}; re-run the warm-up")
    with metrics_table.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in WARMUP_COLUMNS if name not in (reader.fieldnames or [])]
        if missing:
            raise SubmissionError(f"{metrics_table.name} has no column {missing[0]!r}")
        rows = [[row[name] for name in WARMUP_COLUMNS] for row in reader]
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(WARMUP_COLUMNS.values())
        writer.writerows(rows)
    return destination


def _file_entries(paths: list[Path], root: Path) -> list[dict[str, str]]:
    """Path inside the snapshot and content hash of every file."""
    return [
        {"path": path.relative_to(root).as_posix(), "sha256": sha256_of(path)}
        for path in sorted(paths)
    ]


def _read_json(path: Path) -> dict[str, Any]:
    """A JSON object from disk, or an empty one when it is missing or malformed."""
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return content if isinstance(content, dict) else {}


def _part_entry(part: Part, run: Path, written: list[Path], root: Path) -> dict[str, Any]:
    """What the manifest says about one part."""
    return {
        "title": part.title,
        "source": part.source,
        "task": part.task,
        "run": run.name,
        "inputs": _read_json(run / META_DIR / "provenance.json").get("inputs", []),
        "files": _file_entries(written, root),
    }


def _fill(
    staging: Path,
    runs: dict[str, tuple[Part, Path]],
    by: str | None,
    code: tuple[str | None, bool],
    runs_root: Path,
) -> None:
    """Write the whole snapshot into an empty directory."""
    # why: imported here because the README is rendered from the manifest this module builds
    from cellpainting.submission.readme import render_readme

    parts = {}
    for folder, (part, run) in runs.items():
        written = _copy_part(run, staging / folder, part.with_figures)
        parts[folder] = _part_entry(part, run, written, staging)
    warmup_run = runs[WARMUP_PART][1]
    table = write_warmup_table(
        warmup_run / TABLES_DIR / WARMUP_SOURCE_TABLE, staging / WARMUP_TABLE_NAME
    )
    # why: copied from the snapshot's own folders, so the top-level files cannot differ from them
    headline = copy_headline_tables(staging)
    exclusion = write_exclusion(staging)
    commit, dirty = code
    manifest: dict[str, Any] = {
        "approved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "approved_by": by or None,
        "commit": commit,
        "uncommitted_changes": dirty,
        "parts": parts,
        # why: kept apart from the parts, which the dashboard reads as pipeline runs
        "research": _research_entry(_copy_research(runs_root, staging / RESEARCH_FOLDER), staging),
    }
    readme = staging / README_NAME
    readme.write_text(render_readme(manifest, staging), encoding="utf-8")
    top_level = [table, readme, *headline, *([exclusion] if exclusion else [])]
    manifest["files"] = _file_entries(top_level, staging)
    (staging / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def build_submission(
    runs_root: str | Path,
    destination: str | Path = DEFAULT_DESTINATION,
    by: str | None = None,
    sources: dict[str, str] | None = None,
) -> Path:
    """Freeze the current ``latest`` runs into the submission folder.

    Args:
        runs_root: the runs directory to copy from.
        destination: the folder to (re)build; an existing one is replaced whole.
        by: who approves this snapshot, recorded in the manifest.
        sources: snapshot folder to data source, to read other runs than the default.

    Returns:
        The destination path.

    Raises:
        SubmissionError: a run is missing or incomplete; nothing is changed then.
    """
    root, target = Path(runs_root), Path(destination)
    # why: every run is located before anything is written, so a missing one costs nothing
    runs = {part.folder: (part, _latest_run(root, part)) for part in parts_with_sources(sources)}
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".{target.name}-new-{os.getpid()}"
    retired = target.parent / f".{target.name}-old-{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    # why: asked before the staging folder exists — it sits next to the target, is not in
    # .gitignore, and would make every snapshot report uncommitted changes
    code = git_state()
    staging.mkdir()
    try:
        _fill(staging, runs, by, code, root)
        if target.exists():
            target.rename(retired)
        staging.rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(retired, ignore_errors=True)
    logger.info("wrote %s", target)
    return target


def read_manifest(destination: str | Path) -> dict[str, Any] | None:
    """The manifest of an existing snapshot, or None when there is no readable one."""
    manifest = _read_json(Path(destination) / MANIFEST_NAME)
    return manifest if isinstance(manifest.get("parts"), dict) else None
