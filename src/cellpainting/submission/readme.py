"""The README of the submission folder, generated from the snapshot itself.

Every number comes from the copied ``metrics.json`` files and every file name
from what is actually in the folder, so the text cannot drift from the results
it describes. It points at numbers and files; it does not interpret them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cellpainting.reporting.index import _flatten
from cellpainting.share.discovery import HEADLINES
from cellpainting.submission.headline import headline_files

WARMUP_TABLE = "warmup_conditions.csv"
OTHER_LABEL = "Решта таблиць (контроль якості, позиція на планшеті, ембедінги, статистика ознак)"
#: Per snapshot folder: what the assignment asks and the files that answer it
#: (glob patterns relative to the folder).
GUIDE: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "warmup": (
        (
            "Метрики по кожній умові (повна таблиця)",
            ("tables/warmup_metrics.csv",),
        ),
        ("Відбір ознак: що лишилось і чому решту відкинуто", ("tables/feature_selection.csv",)),
        (
            "Нормалізовані профілі: по лунках і по умовах",
            ("tables/normalized_wells.csv", "tables/condition_profiles.csv"),
        ),
        ("Рисунки", ("figures/*.png",)),
    ),
    "main": (
        (
            "Питання 1 — міра відмінності від контролю",
            ("tables/effect-measures.csv", "tables/effect-significance.csv"),
        ),
        (
            "Питання 2 — залежність від дози",
            ("tables/dose-response.csv", "tables/dose-direction.csv"),
        ),
        (
            "Питання 3 — ознаки і структури клітини",
            ("tables/top-features.csv", "tables/group-effects.csv", "tables/count-dependence.csv"),
        ),
        (
            "Питання 4 — подібність і розрізнення сполук",
            (
                "tables/similarity-*.csv",
                "tables/separability*.csv",
                "tables/nearest-conditions.csv",
            ),
        ),
        ("Питання 5 — візуалізація", ("figures/*.png",)),
    ),
    "bonus": (
        (
            "Спостереження, докази, ранжування і консенсус по класах механізмів",
            (
                "tables/moa-observations.csv",
                "tables/moa-evidence.csv",
                "tables/moa-ranking.csv",
                "tables/moa-consensus.csv",
            ),
        ),
        ("Кількість клітин", ("tables/cell-count.csv",)),
        ("Референсні напрямки змін із LINCS", ("reference/tables/*.csv",)),
        ("Рисунки", ("figures/*.png",)),
    ),
}
#: The same order as ``make reproduce``: the bonus reads the directions the reference leaves.
REPRODUCE = """```sh
uv sync --locked
# файли організаторів покласти в data/main-task/ і data/bonus-task/
make lincs                                                     # завантажити референс LINCS
uv run cellpainting platemap --config configs/enamine.yaml --plate main
uv run cellpainting platemap --config configs/enamine_bonus.yaml --plate bonus
uv run cellpainting run --config configs/enamine.yaml          # warm-up
uv run cellpainting run --config configs/lincs.yaml            # референс LINCS, до бонусу
uv run cellpainting run --config configs/enamine_compare.yaml  # основне завдання
uv run cellpainting run --config configs/enamine_bonus.yaml    # бонус
make research                                                  # окремі дослідження
make submission                                                # зібрати цю теку заново
```

Без `make`: команди завантаження LINCS — у README репозиторію."""
RESEARCH_GROUPS = (("Сторінки", ".html"), ("Таблиці", ".csv"), ("Рисунки", ".png"))
RESEARCH_MISSING = (
    "На момент збирання знімка теки `runs/research/` не було, тому цю частину пропущено. "
    "Щоб вона з'явилась: `make research`, потім `make submission`.\n"
)
INTRO = """Ця тека — заморожена копія результатів трьох завдань: таблиці (CSV), рисунки (PNG),
метрики й конфігурація кожного запуску. Вона зібрана командою `make submission`
і не змінюється від наступних запусків пайплайна. Тут лише числа і вказівники на
файли; висновки біологів — у слайдах.

Результати отримано на даних організаторів, тому тека не комітиться в публічний
репозиторій (`/submission/` у `.gitignore`)."""
ASKED_INTRO = """Організатори просять чотири речі: код із README, файл із профілями умов та
обчисленими метриками (CSV), підсумкові візуалізації і 3–5 слайдів. Файли з результатами,
які названо в завданні, лежать у корені цієї теки:"""
ASKED_REST = """Усе інше в теках завдань — допоміжні таблиці й рисунки, на які ці файли спираються;
путівник по них — нижче. Код — репозиторій, з якого зібрано знімок (коміт зазначено в розділі
«Знімок»); як запустити — розділ «Як відтворити». Підсумкові візуалізації та слайди з
висновками подаються окремо, у презентації."""
LIMITS = (
    "Один планшет на кожну клітинну лінію: відтворюваність між планшетами не оцінюється.",
    "Репліки технічні (лунки одного планшета), а не незалежні експерименти.",
    "Кожна умова займає власний рядок планшета, тому ефект умови не відокремлюється "
    "від ефекту позиції.",
    "z-оцінки масштабуються розкидом чотирьох лунок DMSO; у ознак із малим розкидом "
    "у контролі вони завищені.",
)


def _metrics(root: Path, folder: str) -> dict[str, Any]:
    """Scalar metrics of one snapshot part, keyed by dotted path."""
    try:
        return _flatten(json.loads((root / folder / "metrics.json").read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        return {}


def _links(root: Path, folder: str, patterns: tuple[str, ...]) -> list[str]:
    """Markdown links to the files of a part that match the patterns."""
    base = root / folder
    found = sorted({path for pattern in patterns for path in base.glob(pattern)})
    return [f"[{path.name}]({path.relative_to(root).as_posix()})" for path in found]


def _guide(root: Path, folder: str) -> str:
    """Which file answers which question, as a table; unmatched tables are listed last."""
    rows, matched = [], set()
    for question, patterns in GUIDE.get(folder, ()):
        links = _links(root, folder, patterns)
        matched.update(links)
        if links:
            rows.append(f"| {question} | {', '.join(links)} |")
    rest = [link for link in _links(root, folder, ("tables/*.csv",)) if link not in matched]
    if rest:
        rows.append(f"| {OTHER_LABEL} | {', '.join(rest)} |")
    return "| Що | Файли |\n|---|---|\n" + "\n".join(rows)


def _headlines(root: Path, manifest: dict[str, Any], folder: str) -> str:
    """The headline numbers of one part, straight from its metrics."""
    task = manifest["parts"][folder]["task"]
    metrics = _metrics(root, folder)
    rows = [
        f"| {label} | `{key}` | {metrics[key]} |"
        for key, label in HEADLINES.get(task, ())
        if key in metrics
    ]
    if not rows:
        return "Головних чисел у `metrics.json` не знайдено.\n"
    return "| Показник | Ключ у metrics.json | Значення |\n|---|---|---|\n" + "\n".join(rows) + "\n"


def _snapshot_section(manifest: dict[str, Any]) -> str:
    """When, by whom and from which runs the snapshot was built."""
    dirty = " (були незакомічені зміни)" if manifest.get("uncommitted_changes") else ""
    lines = [
        f"- затверджено: {manifest['approved_at']}"
        + (f", {manifest['approved_by']}" if manifest.get("approved_by") else ""),
        f"- коміт коду: `{manifest.get('commit') or 'невідомо'}`{dirty}",
        "",
        "| Частина | Тека | Дані | Запуск | Вхідний файл (sha256) |",
        "|---|---|---|---|---|",
    ]
    for folder, part in manifest["parts"].items():
        inputs = "; ".join(
            f"`{item.get('path')}` ({str(item.get('sha256'))[:12]}…)" for item in part["inputs"]
        )
        lines.append(
            f"| {part['title']} | `{folder}/` | {part['source']} | `{part['run']}` | "
            f"{inputs or '—'} |"
        )
    return "\n".join(lines) + "\n"


def _task_section(root: Path, manifest: dict[str, Any], folder: str) -> str:
    """Headline numbers and the file guide of one task."""
    title = manifest["parts"][folder]["title"]
    heading = f"### {title} — `{folder}/`\n\n{_headlines(root, manifest, folder)}"
    # why: a part without its own guide (the LINCS reference) is listed in its parent's
    return heading + (f"\n{_guide(root, folder)}\n" if folder in GUIDE else "")


def _asked_section(root: Path) -> str:
    """What the assignment asks to hand in and where each item is."""
    rows = [
        f"| [`{WARMUP_TABLE}`]({WARMUP_TABLE}) | Warm-up: таблиця умов, яку просять організатори "
        "| колонки перейменовано з `warmup/tables/warmup_metrics.csv` |"
    ]
    rows += [
        f"| [`{name}`]({name}) | {what} | {origin} |" for name, what, origin in headline_files(root)
    ]
    table = "| Файл | Що в ньому | Звідки |\n|---|---|---|\n" + "\n".join(rows)
    return f"{ASKED_INTRO}\n\n{table}\n\n{ASKED_REST}\n"


def _research_section(manifest: dict[str, Any]) -> str:
    """The one-off studies copied into the snapshot, grouped by kind of file."""
    research = manifest.get("research")
    if not research:
        return RESEARCH_MISSING
    names = [entry["path"] for entry in research["files"]]
    lines = [
        f"Код — у теці `research/` репозиторію, запуск — `{research['command']}` після основних "
        "завдань. Сторінка пояснює одне дослідження; таблиці й рисунки поруч — її числа. "
        "Посилання всередині сторінок, що починаються з `/files/`, ведуть на дашборд команди.",
        "",
    ]
    for label, suffix in RESEARCH_GROUPS:
        links = ", ".join(f"[{Path(name).name}]({name})" for name in names if name.endswith(suffix))
        if links:
            lines.append(f"- **{label}:** {links}")
    return "\n".join(lines) + "\n"


def render_readme(manifest: dict[str, Any], root: Path) -> str:
    """Render the README for a snapshot that is already on disk.

    Args:
        manifest: the snapshot's manifest (parts, runs, commit, approval).
        root: the snapshot directory, to list its files and read its metrics.

    Returns:
        Markdown text in Ukrainian.
    """
    warmup = _metrics(root, "warmup")
    kept, conditions = warmup.get("features_kept", "—"), warmup.get("conditions", "—")
    tasks = "\n".join(_task_section(root, manifest, folder) for folder in manifest["parts"])
    limits = "\n".join(f"- {item}" for item in LIMITS)
    return f"""# Подача: Cell Painting, затверджений знімок результатів

{INTRO}

## Знімок

{_snapshot_section(manifest)}
Повний перелік файлів із контрольними сумами — у `MANIFEST.json`.

## Що подається

{_asked_section(root)}
## Warm-up: таблиця, яку просять організатори

[`{WARMUP_TABLE}`]({WARMUP_TABLE}) — {conditions} умов, по рядку на умову: середня кількість
клітин, CV %, % від DMSO, сила ефекту, відтворюваність, чи є сигнал. Після відбору
лишилось ознак: **{kept}**. Колонки перейменовано з `warmup/tables/warmup_metrics.csv`,
числа не змінено.

## Як відтворити

Потрібні Python 3.12 і `uv`; версії всіх залежностей зафіксовано в `uv.lock`.

{REPRODUCE}

## Завдання: головні числа і путівник по файлах

У кожній теці завдання також лежать `metrics.json` (усі метрики), `config.json`
(з якими параметрами рахувалось) і `provenance.json` (вхідні файли та версії пакетів).

{tasks}
## Окремі дослідження — `research/`

{_research_section(manifest)}
## Обмеження

{limits}
"""
