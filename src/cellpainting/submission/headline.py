"""The files the assignment names, placed at the top of the snapshot.

The organizers ask for a file with condition profiles and computed metrics, a profile of
compound X and a written argument by exclusion. All of that is already in the task folders,
among dozens of supporting tables; here the few files that answer the request are put next
to the README under plain names. Tables are byte-for-byte copies of the snapshot's own
files, and the text is rendered from the snapshot's bonus tables, so nothing here can
differ from what the folders hold. A run that lacks a table simply has no such file.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from cellpainting.reporting.artifacts import TABLES_DIR

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HeadlineTable:
    """One table of a task folder that is also placed at the top of the snapshot.

    Attributes:
        name: file name at the top of the snapshot.
        folder: snapshot folder of the task the table belongs to.
        table: file name inside that folder's tables.
        what: one line for the README on what the file holds.
    """

    name: str
    folder: str
    table: str
    what: str

    @property
    def source(self) -> str:
        """Path of the original inside the snapshot."""
        return f"{self.folder}/{TABLES_DIR}/{self.table}"


#: The whole mapping from top-level names to the tables they copy.
HEADLINE_TABLES = (
    HeadlineTable(
        "condition_profiles.csv",
        "warmup",
        "condition_profiles.csv",
        "Профілі умов: медіана z-оцінок по реплікатах для кожної відібраної ознаки, "
        "по рядку на умову",
    ),
    HeadlineTable(
        "main_metrics.csv",
        "main",
        "effect-measures.csv",
        "Основне завдання: міри відмінності кожної умови від контролю",
    ),
    HeadlineTable(
        "bonus_profile.csv",
        "bonus",
        "moa-observations.csv",
        "Бонус: профіль сполуки X за трьома концентраціями — що змінюється, z і напрямок",
    ),
)
BONUS_FOLDER = "bonus"
EXCLUSION_NAME = "bonus_exclusion.md"
EXCLUSION_WHAT = (
    "Бонус: спостереження за і проти кожного класу механізму на кожній концентрації — "
    "матеріал для обґрунтування методом виключення"
)
EVIDENCE_TABLE, RANKING_TABLE, OBSERVATIONS_TABLE = (
    "moa-evidence.csv",
    "moa-ranking.csv",
    "moa-observations.csv",
)
TOP_DOSE_KEY = "top_dose_condition"
TOP_DOSE_MARK = " — найвища доза"
#: Direction of an expectation or an observation, in words.
STATES = {
    "up": "зростання",
    "down": "зменшення",
    "unchanged": "без змін",
    "any": "будь-яка зміна",
    "unavailable": "ознаки немає в наборі",
}
VERDICTS = {"supports": "підтримує", "contradicts": "суперечить", "unavailable": "не перевірити"}
EXCLUSION_INTRO = f"""# Бонус: спостереження за і проти кожного класу механізму

Текст згенеровано з таблиць цього знімка: `{BONUS_FOLDER}/{TABLES_DIR}/{EVIDENCE_TABLE}` і
`{BONUS_FOLDER}/{TABLES_DIR}/{RANKING_TABLE}`; числа не змінено. Для кожної концентрації —
бали класів і перелік очікувань кожного класу з тим, що спостерігається в даних. Очікування
для класів — робочі гіпотези з `configs/moa_classes.yaml`. Відсутність ознаки в наборі не є
доказом проти класу. Вибір класу та його біологічне тлумачення — у слайдах.
"""
RANKING_HEADER = (
    "| Місце | Клас | Бал | Підтримує | Суперечить | Недоступно |\n|---|---|---|---|---|---|"
)


def copy_headline_tables(root: Path) -> list[Path]:
    """Place the named tables of the task folders at the top of the snapshot.

    Args:
        root: the snapshot directory, with the task folders already copied.

    Returns:
        The files written; a table the run did not produce is skipped.
    """
    written = []
    for item in HEADLINE_TABLES:
        source = root / item.source
        if not source.is_file():
            logger.warning("no %s in the snapshot; %s is not written", item.source, item.name)
            continue
        written.append(Path(shutil.copyfile(source, root / item.name)))
    return written


def _rows(path: Path) -> list[dict[str, str]]:
    """Lines of a table as dictionaries; a missing table has none."""
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _top_dose(root: Path) -> str | None:
    """The condition the bonus run names as its strongest dose, when it names one."""
    try:
        metrics = json.loads((root / BONUS_FOLDER / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return metrics.get(TOP_DOSE_KEY) if isinstance(metrics, dict) else None


def _evidence_line(row: dict[str, str], labels: dict[str, str]) -> str:
    """One expectation of a class against what the data show."""
    name = labels.get(row["observation"], row["observation"])
    note = f"; {row['note']}" if row.get("note") else ""
    return (
        f"- {VERDICTS.get(row['verdict'], row['verdict'])}: **{name}** — очікується "
        f"«{STATES.get(row['expected'], row['expected'])}», спостерігається "
        f"«{STATES.get(row['observed'], row['observed'])}» (вага {row['weight']}){note}"
    )


def _condition_section(
    condition: str,
    ranking: list[dict[str, str]],
    evidence: list[dict[str, str]],
    labels: dict[str, str],
    mark: str,
) -> str:
    """Scores of the classes at one condition and the evidence for each class."""
    lines = [f"## {condition}{mark}", "", RANKING_HEADER]
    for row in ranking:
        lines.append(
            f"| {row['rank']} | {row['class_id']} — {row['class_label']} | {row['score']} | "
            f"{row['supporting']} | {row['contradicting']} | {row['unavailable']} |"
        )
    for row in ranking:
        own = [item for item in evidence if item["class_id"] == row["class_id"]]
        lines += ["", f"### {row['class_id']} — {row['class_label']}", ""]
        lines += [_evidence_line(item, labels) for item in own]
    return "\n".join(lines) + "\n"


def write_exclusion(root: Path) -> Path | None:
    """Write the evidence for and against every class as text, from the bonus tables.

    Args:
        root: the snapshot directory, with the bonus folder already copied.

    Returns:
        The file written, or None when the bonus run has no evidence or ranking table.
    """
    tables = root / BONUS_FOLDER / TABLES_DIR
    evidence, ranking = _rows(tables / EVIDENCE_TABLE), _rows(tables / RANKING_TABLE)
    if not evidence or not ranking:
        logger.warning("no bonus evidence in the snapshot; %s is not written", EXCLUSION_NAME)
        return None
    labels = {row["observation"]: row["label"] for row in _rows(tables / OBSERVATIONS_TABLE)}
    top = _top_dose(root)
    sections = [
        _condition_section(
            condition,
            [row for row in ranking if row["condition_id"] == condition],
            [row for row in evidence if row["condition_id"] == condition],
            labels,
            TOP_DOSE_MARK if condition == top else "",
        )
        for condition in dict.fromkeys(row["condition_id"] for row in ranking)
    ]
    target = root / EXCLUSION_NAME
    target.write_text(EXCLUSION_INTRO + "\n" + "\n".join(sections), encoding="utf-8")
    return target


def headline_files(root: Path) -> list[tuple[str, str, str]]:
    """Name, content and origin of every headline file that is in the snapshot."""
    listed = [(item.name, item.what, f"копія `{item.source}`") for item in HEADLINE_TABLES]
    origin = f"згенеровано з `{BONUS_FOLDER}/{TABLES_DIR}/{EVIDENCE_TABLE}`"
    listed.append((EXCLUSION_NAME, EXCLUSION_WHAT, origin))
    return [entry for entry in listed if (root / entry[0]).is_file()]
