"""What the dashboard shows: directions, their runs and stable page keys.

Runs are found by the same walk as the static index (``reporting/index.py``),
so the two pages can never disagree about what a run is. Which task belongs
to which direction is declared once, in :data:`DIRECTIONS`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from cellpainting.reporting.artifacts import (
    FIGURES_DIR,
    LATEST_LINK,
    META_DIR,
    TABLES_DIR,
    TIMESTAMP_FORMAT,
)
from cellpainting.reporting.index import _read_run, _run_directories

logger = logging.getLogger(__name__)

FILES_PREFIX = "/files/"
REPORT_NAME = "report.html"
BIOLOGISTS_REPORT = "report-biologists.html"
#: A source whose name contains this marker holds fixture data, not the organizers' plates.
SYNTHETIC_MARKER = "synthetic"
OTHER_SLUG = "other"
GENERAL_SLUG = "general"
MAX_FALLBACK_HEADLINES = 4
RUN_SECTIONS = (TABLES_DIR, FIGURES_DIR, META_DIR)


@dataclass(frozen=True)
class Direction:
    """One card on the home page.

    Attributes:
        slug: short name used in URLs.
        title: what people see.
        blurb: one sentence on the question this direction answers.
        tasks: workflow names whose runs belong here.
    """

    slug: str
    title: str
    blurb: str
    tasks: tuple[str, ...]


#: The whole mapping from tasks to directions: a new runner is one more name in ``tasks``.
DIRECTIONS = (
    Direction("warmup", "Warm-up", "Офіційний алгоритм: шість кроків, 13 умов.", ("warmup",)),
    Direction("main", "Основне завдання", "Порівняння чотирьох сполук.", ("compare",)),
    Direction(
        "bonus",
        "Бонус",
        "Механізм дії сполуки X і референсні напрямки з LINCS.",
        ("moa", "moa_reference"),
    ),
)
OTHER = Direction(OTHER_SLUG, "Інше", "Запуски задач поза трьома напрямами.", ())

#: Numbers shown on a card, per task: dotted key in ``metrics.json`` and its label.
HEADLINES: dict[str, tuple[tuple[str, str], ...]] = {
    "warmup": (
        ("conditions", "умов"),
        ("features_kept", "ознак після відбору"),
        ("conditions_with_signal", "умов із сигналом"),
        ("reproducibility_threshold", "поріг відтворюваності"),
    ),
    "compare": (
        ("conditions", "умов"),
        ("conditions_above_noise", "умов вище шуму"),
        ("density_independent_features", "ознак, незалежних від щільності"),
        # why: leave-one-well-out is inflated by replicates sharing a plate row,
        # so the card shows the cross-dose figures, the honest ones.
        ("separability_auc_cross_dose", "частка пар, де своя сполука ближча"),
        ("accuracy_leave_one_condition_out", "сполуку впізнано за іншими дозами"),
        ("accuracy_chance", "те саме навмання"),
    ),
    "moa": (
        # why: with a zero margin a single "leader" is an artefact of sort order.
        # why: the sum over doses punishes inactive doses, so the card and the
        # submission README show the strongest dose, where the conclusion is read.
        ("top_dose_condition", "умова з найвищою дозою"),
        ("top_dose_score.B", "бал класу B (HDAC) на найвищій дозі"),
        ("top_dose_score.C", "бал класу C (топоізомерази) на найвищій дозі"),
        ("top_dose_score.D", "бал класу D (Aurora/PLK) на найвищій дозі"),
        ("top_dose_margin", "відрив першого від другого на найвищій дозі"),
        ("min_count_percent_of_control", "клітин на найвищій дозі, % від DMSO"),
    ),
    "moa_reference": (
        ("expectations.agrees", "очікувань збігається"),
        ("expectations.not seen", "не спостерігається"),
        ("expectations.conflicts", "суперечить"),
        ("control_share_beyond_threshold", "частка контролю за порогом"),
    ),
}


@dataclass(frozen=True)
class Run:
    """One finished run as the dashboard lists it.

    Attributes:
        source: data source directory name.
        task: workflow name.
        name: run directory name (a timestamp).
        is_latest: whether the task's ``latest`` link points here.
        has_report: whether ``report.html`` exists.
        metrics: scalar metrics keyed by dotted path.
        sections: which of tables / figures / meta exist.
    """

    source: str
    task: str
    name: str
    is_latest: bool
    has_report: bool
    metrics: dict[str, Any]
    sections: tuple[str, ...]

    @property
    def is_synthetic(self) -> bool:
        """Whether this run used fixture data."""
        return SYNTHETIC_MARKER in self.source

    @property
    def url(self) -> str:
        """Dashboard path of the run directory."""
        return f"{FILES_PREFIX}{self.source}/{self.task}/{self.name}/"

    @property
    def started(self) -> str:
        """Human-readable start time, or the raw name when it is not a timestamp."""
        try:
            moment = datetime.strptime(self.name[: len("YYYYMMDD-HHMMSS")], TIMESTAMP_FORMAT)
        except ValueError:
            return self.name
        return moment.strftime("%d.%m.%Y %H:%M")


def discover_runs(runs_root: str | Path) -> list[Run]:
    """Every readable run: real-data sources first, then newest first within a task."""
    root = Path(runs_root)
    runs = []
    for directory in _run_directories(root):
        row = _read_run(directory, root)
        if not row:
            continue
        latest = root / row["source"] / row["task"] / LATEST_LINK
        runs.append(
            Run(
                source=row["source"],
                task=row["task"],
                name=row["run"],
                is_latest=latest.is_dir() and latest.resolve() == directory.resolve(),
                has_report=row["report"],
                metrics=row["metrics"],
                sections=tuple(name for name in RUN_SECTIONS if (directory / name).is_dir()),
            )
        )
    # why: sort is stable, so the newest-first order inside a source and task survives
    return sorted(runs, key=lambda run: run.is_synthetic)


def direction_of(task: str) -> Direction:
    """The direction a task is shown under; unknown tasks go to "Інше"."""
    for direction in DIRECTIONS:
        if task in direction.tasks:
            return direction
    return OTHER


def find_direction(slug: str) -> Direction | None:
    """Look a direction up by its URL name."""
    return next((item for item in (*DIRECTIONS, OTHER) if item.slug == slug), None)


def runs_of(runs: list[Run], direction: Direction) -> list[Run]:
    """The runs that belong to a direction, in discovery order."""
    return [run for run in runs if direction_of(run.task).slug == direction.slug]


def headline_runs(runs: list[Run]) -> list[Run]:
    """One run per task to put on a card: its newest, on real data when there is any."""
    chosen: dict[str, Run] = {}
    for run in runs:
        chosen.setdefault(run.task, run)
    return list(chosen.values())


def headlines(run: Run) -> list[tuple[str, Any]]:
    """Label and value of the numbers worth a glance; missing keys are left out."""
    wanted = HEADLINES.get(run.task)
    if wanted is None:
        numeric = [key for key, value in run.metrics.items() if not isinstance(value, str)]
        wanted = tuple((key, key) for key in numeric[:MAX_FALLBACK_HEADLINES])
    return [(label, run.metrics[key]) for key, label in wanted if key in run.metrics]


def page_key(runs_root: str | Path, url_path: str) -> tuple[str, str | None]:
    """Stable key of a page and the run it currently shows.

    A report reached through ``latest`` or through its timestamp is the same
    page to a commenter, and it should stay the same page after a re-run, so
    the run segment is dropped from the key.

    Args:
        runs_root: the runs directory.
        url_path: path part of the requested URL.

    Returns:
        ``(key, run_name)``; ``run_name`` is None for pages outside a run.
    """
    if not url_path.startswith(FILES_PREFIX):
        return url_path, None
    parts = [part for part in url_path[len(FILES_PREFIX) :].split("/") if part]
    if len(parts) < 4:
        return url_path, None
    run_directory = Path(runs_root, *parts[:3])
    if not (run_directory / META_DIR).is_dir():
        return url_path, None
    key = FILES_PREFIX + "/".join(parts[:2] + parts[3:])
    return key, run_directory.resolve().name


def page_href(runs_root: str | Path, key: str) -> str:
    """The URL that shows a page key today: run pages go through ``latest``."""
    if not key.startswith(FILES_PREFIX):
        return key
    parts = key[len(FILES_PREFIX) :].split("/")
    if len(parts) >= 3 and (Path(runs_root, *parts[:2]) / LATEST_LINK).is_dir():
        return FILES_PREFIX + "/".join([*parts[:2], LATEST_LINK, *parts[2:]])
    return key


def direction_slug_of_page(key: str) -> str:
    """Which direction a page key belongs to, for filtering comments."""
    if key.startswith("/d/"):
        return key[len("/d/") :].strip("/")
    if key.startswith(FILES_PREFIX):
        parts = key[len(FILES_PREFIX) :].split("/")
        if len(parts) >= 3:
            return direction_of(parts[1]).slug
    return GENERAL_SLUG
