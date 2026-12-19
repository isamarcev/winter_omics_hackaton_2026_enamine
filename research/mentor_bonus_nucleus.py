"""One-off after the mentor meeting: every bonus feature at the top dose, and the nucleus.

Run from the repository root after ``make reproduce``:
    uv run python -m research.mentor_bonus_nucleus
Writes runs/research/mentor-bonus-*.{csv,png,html}.

Raw per-well values of the bonus plate. Every feature is compared between the control and the
top dose against a noise threshold from control wells posing as a condition; the nucleus is
read through its area, its mean DNA intensity and their product; the same quantities are then
taken from the blocks of the file that lie outside the data set.
"""

import html
import itertools
import logging
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from research.common import (  # noqa: E402
    BACK_LINK,
    CSS,
    OUT,
    Notes,
    configure_logging,
    grid,
    number,
    write_text,
)

logger = logging.getLogger(__name__)

RAW = "data/bonus-task/CP_MDA_MB_231_summary_by_well_bonus_task.csv"
PLATE_MAP = "data/raw/plate_map_bonus.csv"
PAGE = "mentor-bonus-nucleus"
CONTROL = "DMSO"
COMPOUND = "Cmpd X"
DOSES = ("EC20", "EC50", "EC80")
TOP_DOSE = "EC80"
TOP = f"{COMPOUND} {TOP_DOSE}"
FEATURE_OBJECTS = ("Nuclei", "Cells", "Organelles")
AREA = "Nuclei Area wv1"
INTENSITY = "Nuclei Intensity wv1"
COUNT = "Nuclei Nuclei Count wv1"
CELL_AREA = "Cells Area wv5"
#: Estimate of the total DNA signal of a nucleus: its area times its mean intensity.
TOTAL = "total"
FAKE_CONDITION_WELLS = 3
NOISE_QUANTILE = 0.95
WHOLE_NUMBERS_FROM = 100  # a control mean this large is printed without decimals
THOUSAND = 1000
#: The layout repeated across the file: name of the block and its first plate column.
OWN_BLOCK = "колонки 14–17 (наш набір, Cmpd X)"
BLOCKS = {"колонки 2–5": 2, "колонки 6–9": 6, "колонки 10–13": 10, OWN_BLOCK: 14}
BLOCK_WIDTH = 4
CONTROL_ROWS = ("H", "L")
TREATED_ROWS = ("I", "J", "K")
BLOCK_QUANTITIES = (AREA, INTENSITY, TOTAL, CELL_AREA, COUNT)
LAST_COLUMN = 17
#: Frame around the data set on the plate maps, in heat-map cells: corner, width and height.
FRAME_CORNER, FRAME_WIDTH, FRAME_HEIGHT = (11.5, -0.5), 4, 5
MAPS = ((AREA, "Площа ядра"), (INTENSITY, "Середня інтенсивність ДНК"))
LABELS = {
    "Cells Area wv5": "Площа клітини",
    "Nuclei Area wv1": "Площа ядра",
    "Organelles 1 Org per Cell wv3": "РНК-об'єктів (тип 1) на клітину",
    "Nuclei Intensity wv1": "Середня інтенсивність ДНК у ядрі",
    "Organelles Org per Cell wv4": "AGP-об'єктів на клітину",
    "Organelles 2 Cells with Org wv3": "Клітин з РНК-об'єктами (тип 2)",
    "Nuclei Nuclei Count wv1": "Кількість ядер",
    "Cells Cell Count wv5": "Кількість клітин",
    "Organelles 2 Average Fiber Length wv3": "Довжина волокон, wv3 (тип 2)",
    "Organelles 1 Cells with Org wv3": "Клітин з РНК-об'єктами (тип 1)",
    "Cells Intensity (Cell) wv5": "Інтенсивність мітохондрій у клітині",
    "Organelles Cells with Org wv4": "Клітин з AGP-об'єктами",
    "Organelles 2 Intensity wv3": "Інтенсивність РНК-об'єктів (тип 2)",
    "Nuclei Max Intensity wv1": "Максимальна інтенсивність ДНК",
    "Organelles 1 Intensity wv3": "Інтенсивність РНК-об'єктів (тип 1)",
    "Organelles 1 Area wv3": "Площа РНК-об'єктів (тип 1)",
    "Cells Max Intensity wv5": "Максимальна інтенсивність мітохондрій",
    "Organelles Area wv4": "Площа AGP-об'єктів",
    "Organelles Intensity wv4": "Інтенсивність AGP-об'єктів",
}
PAGE_TITLE = "Бонус: що відбувається з ядром і всі ознаки на найвищій дозі"
HEAD = (
    "<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'>"
    f"<title>{PAGE_TITLE}</title>{CSS}</head><body>"
)
FEATURE_HEADER = [
    "№",
    "Ознака",
    CONTROL,
    TOP_DOSE,
    "Зміна, %",
    "По лунках, %",
    "Шум, %",
    "У скільки разів більше за шум",
    "За межами шуму",
    "EC50, %",
    "EC20, %",
]
WELL_HEADER = [
    "Лунка",
    "Умова",
    "Ядер",
    "Площа ядра",
    "Середня інтенсивність ДНК",
    "Площа × інтенсивність, тис.",
]
BLOCK_HEADER = [
    "Блок",
    "Колонка",
    "Площа ядра, %",
    "Середня інтенсивність ДНК, %",
    "Площа × інтенсивність, %",
    "Площа клітини, %",
    "Кількість ядер, %",
]
SCATTER_TITLE = "Площа ядра і середня інтенсивність ДНК"
BLOCKS_HEADING = "3. Інші блоки файлу"


def load_wells() -> pd.DataFrame:
    """Every well of the file with its condition where it has one, and the DNA estimate."""
    raw, plate = pd.read_csv(RAW), pd.read_csv(PLATE_MAP)
    raw = raw.assign(well_id=raw.Row + raw.Column.astype(str).str.zfill(2))
    wells = raw.merge(plate[["well_id", "condition_id"]], on="well_id", how="left")
    wells = wells.set_index("well_id")
    wells[TOTAL] = wells[AREA] * wells[INTENSITY]
    return wells


def noise_threshold(wells: pd.DataFrame, columns: list[str], controls: list[str]) -> pd.Series:
    """Percent change that control wells posing as a condition reach by chance."""
    # why: control wells posing as a condition show nothing but noise, so the spread of
    # their "effects" is what a real condition has to exceed.
    fake = pd.DataFrame(
        [
            100
            * (
                wells.loc[list(posing), columns].mean()
                / wells.loc[[w for w in controls if w not in posing], columns].mean()
                - 1
            )
            for posing in itertools.combinations(controls, FAKE_CONDITION_WELLS)
        ]
    )
    return fake.abs().quantile(NOISE_QUANTILE)


def feature_table(wells: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Every feature and the DNA estimate: control, each dose and the noise, strongest first."""
    controls = list(wells.index[wells.condition_id == CONTROL])
    top = list(wells.index[wells.condition_id == TOP])
    columns = [*features, TOTAL]
    base = wells.loc[controls, columns].mean()
    table = pd.DataFrame({"control_mean": base, "ec80_mean": wells.loc[top, columns].mean()})
    for dose in DOSES:
        own = wells.loc[wells.condition_id == f"{COMPOUND} {dose}", columns]
        table[dose] = 100 * (own.mean() / base - 1)
    table["wells"] = [
        " / ".join(
            f"{100 * (value / base[name] - 1):+.0f}".replace("-", "−")
            for value in wells.loc[top, name]
        )
        for name in columns
    ]
    table["noise"] = noise_threshold(wells, columns, controls)
    table["times_noise"] = table[TOP_DOSE].abs() / table.noise
    return table.sort_values("times_noise", ascending=False)


def block_changes(wells: pd.DataFrame) -> pd.DataFrame:
    """Percent change of each treated column of each block against the block's controls."""
    rows = []
    for name, first in BLOCKS.items():
        in_block = wells.Column.between(first, first + BLOCK_WIDTH - 1)
        own_controls = (wells.Column == first) & wells.Row.isin(TREATED_ROWS)
        controls = wells[in_block & (wells.Row.isin(CONTROL_ROWS) | own_controls)]
        for column in range(first + 1, first + BLOCK_WIDTH):
            part = wells[(wells.Column == column) & wells.Row.isin(TREATED_ROWS)]
            change = {
                quantity: 100 * (part[quantity].mean() / controls[quantity].mean() - 1)
                for quantity in BLOCK_QUANTITIES
            }
            rows.append({"block": name, "column": column, **change})
    names = {AREA: "area", INTENSITY: "intensity", CELL_AREA: "cell_area", COUNT: "count"}
    return pd.DataFrame(rows).rename(columns=names)


def draw_plate_map(figure: plt.Figure, axis: plt.Axes, wells: pd.DataFrame, feature: str) -> None:
    """Heat map of one feature over the whole file with the data set framed."""
    shown = wells[wells.Column <= LAST_COLUMN].pivot(index="Row", columns="Column", values=feature)
    image = axis.imshow(shown.to_numpy(), cmap="viridis", aspect="auto")
    figure.colorbar(image, ax=axis, fraction=0.03)
    axis.set_xticks(range(shown.shape[1]), shown.columns, fontsize=7)
    axis.set_yticks(range(shown.shape[0]), shown.index)
    frame = plt.Rectangle(FRAME_CORNER, FRAME_WIDTH, FRAME_HEIGHT, fill=False, ec="red", lw=2)
    axis.add_patch(frame)
    axis.set_title(dict(MAPS)[feature] + " по всьому файлу (червона рамка — наш набір)", fontsize=9)
    axis.set_xlabel("колонка планшета")


def draw_figure(wells: pd.DataFrame, points: pd.DataFrame, scatter_title: str) -> None:
    """Two plate maps and nucleus area against mean DNA intensity for every block."""
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    for axis, (feature, _) in zip(axes, MAPS, strict=False):
        draw_plate_map(figure, axis, wells, feature)
    own, other = points[points.block == OWN_BLOCK], points[points.block != OWN_BLOCK]
    axis = axes[2]
    axis.scatter(
        other.area, other.intensity, s=45, color="#8a93a0", label="інші блоки файлу (не наш набір)"
    )
    doses = ", ".join(reversed(DOSES))
    axis.scatter(own.area, own.intensity, s=70, color="#c0392b", label=f"{COMPOUND}: {doses}")
    area = np.linspace(0, points.area.max() + 1, 20)
    # why: the same amount of DNA spread over a larger nucleus lowers the mean by this much
    same_total = 100 * (1 / (1 + area / 100) - 1)
    axis.plot(
        area,
        same_total,
        color="black",
        lw=1,
        ls="--",
        label="та сама кількість ДНК на більшій площі",
    )
    axis.axhline(0, color="#d5dbe3", lw=0.8)
    axis.set_xlabel("площа ядра, % до контролю блоку")
    axis.set_ylabel("середня інтенсивність ДНК, %")
    axis.legend(frameon=False, fontsize=8)
    axis.set_title(scatter_title, fontsize=9)
    figure.tight_layout()
    figure.savefig(OUT + PAGE + ".png", dpi=140)
    plt.close(figure)


def feature_rows(table: pd.DataFrame) -> list[list[Any]]:
    """Lines of the table of all features, strongest change first."""
    rows = []
    for position, (name, row) in enumerate(table.drop(index=TOTAL).iterrows(), 1):
        digits = 1 if row.control_mean < WHOLE_NUMBERS_FROM else 0
        beyond = row.times_noise > 1
        change = number(row[TOP_DOSE], 1, True)
        rows.append(
            [
                f"{position}",
                f"{html.escape(LABELS[name])}<br><span class='low'>{html.escape(name)}</span>",
                number(row.control_mean, digits),
                number(row.ec80_mean, digits),
                f"<b>{change}</b>" if beyond else change,
                row.wells,
                "±" + number(row.noise),
                number(row.times_noise),
                "<b>так</b>" if beyond else "ні",
                number(row.EC50, 1, True),
                number(row.EC20, 1, True),
            ]
        )
    return rows


def well_rows(wells: pd.DataFrame) -> list[list[Any]]:
    """The nucleus in every control well and every well of the top dose, by plate column."""
    shown = wells[wells.condition_id.isin([CONTROL, TOP])]
    return [
        [
            well,
            html.escape(str(row.condition_id)),
            int(row[COUNT]),
            number(row[AREA]),
            number(row[INTENSITY], 0),
            number(row[TOTAL] / THOUSAND, 0),
        ]
        for well, row in sorted(shown.iterrows(), key=lambda item: (int(item[0][1:]), item[0][0]))
    ]


def block_rows(points: pd.DataFrame) -> list[list[Any]]:
    """Lines of the table of blocks."""
    quantities = ["area", "intensity", TOTAL, "cell_area", "count"]
    return [
        [html.escape(row.block), row.column, *[number(row[q], 1, True) for q in quantities]]
        for _, row in points.iterrows()
    ]


def note_values(study: dict[str, Any]) -> dict[str, Any]:
    """Everything the conclusions in the notes file may refer to."""
    table, points = study["table"], study["points"]
    other = points[points.block != OWN_BLOCK]
    top = table[TOP_DOSE]
    return {
        "features": len(table) - 1,
        "beyond_noise": int((table.drop(index=TOTAL).times_noise > 1).sum()),
        "signed": top.map(lambda value: number(value, 1, True)).to_dict(),
        "plain": top.map(number).to_dict(),
        "noise": table.noise.map(number).to_dict(),
        "correlation": number(study["correlation"], 2),
        "points": len(points),
        "total_second": number(points[TOTAL].nlargest(2).min()),
        "total_max": number(points[TOTAL].max()),
        "other_area_max": number(other.area.max()),
        "other_intensity_min": number(other.intensity.min(), 1, True),
    }


def features_section(study: dict[str, Any], notes: Notes, values: dict[str, Any]) -> str:
    """The table of all features with the method behind its noise column."""
    wells = study["wells"]
    controls = int((wells.condition_id == CONTROL).sum())
    treated = int((wells.condition_id == TOP).sum())
    fakes = len(list(itertools.combinations(range(controls), FAKE_CONDITION_WELLS)))
    return f"""<h2>1. Усі ознаки: контроль проти {TOP_DOSE}</h2>
<p>Контроль — {controls} лунок {CONTROL}, {TOP_DOSE} — {treated} лунки. «Шум» — наскільки
відрізняються три довільні контрольні лунки від решти восьми (95-й перцентиль зі {fakes}
комбінацій). Зміна в межах шуму нічого не означає.</p>
{grid(FEATURE_HEADER, feature_rows(study["table"]))}
{notes.text("features_reading", **values)}"""


def nucleus_section(study: dict[str, Any], notes: Notes, values: dict[str, Any]) -> str:
    """The nucleus well by well and how its mean intensity is to be read."""
    return f"""<h2>2. Ядро: що саме зменшується</h2>
<p>У наборі є лише три ознаки ядра, крім кількості: площа, середня інтенсивність ДНК і
максимальна інтенсивність. Форми ядра, текстури й сумарного сигналу немає.</p>
{grid(WELL_HEADER, well_rows(study["wells"]))}
{notes.text("nucleus_wells", **values)}
{notes.text("nucleus_meaning", **values)}
<p class='warn'><b>Обмеження оцінки.</b> «Площа × середня інтенсивність» пораховано із середніх
по лунці, а не по кожній клітині. Вона не замінює вимір плоїдності: якби частина клітин подвоїла
ДНК, а частина ні, середнє це згладило б.
{notes.text("estimate_reading", default="", **values)}</p>"""


def blocks_section(study: dict[str, Any], notes: Notes, values: dict[str, Any]) -> str:
    """The same quantities in the blocks of the file outside the data set."""
    return f"""<h2>{notes.text("blocks_heading", default=BLOCKS_HEADING, **values)}</h2>
<p>У файлі {len(study["wells"])} лунок; організатори позначили все поза H14–L17 як «ignore; not
part of the data set», і у висновки ми ці лунки не беремо.
{notes.text("blocks_layout", default="", **values)}</p>
<img src='{PAGE}.png' alt='Площа ядра та інтенсивність ДНК по всьому файлу'>
{grid(BLOCK_HEADER, block_rows(study["points"]))}
{notes.text("blocks_reading", **values)}"""


def closing_section(notes: Notes, values: dict[str, Any]) -> str:
    """Where the expectation in the config came from, the limitations and the tables."""
    return f"""<h2>4. Звідки взялось «падає» в конфігу і що з цим робити</h2>
{notes.text("config_origin", **values)}
{notes.text("mentor_question", **values)}
<h2>Обмеження</h2>
<ul>
<li>Три лунки на дозу, один планшет, технічні реплікати.</li>
<li>Дози стоять по колонках, тому дозу не відділити від
положення{notes.text("limit_position", default="", **values)}.</li>
<li>Лунки поза набором використано лише як спостереження, не як доказ.</li>
</ul>
<p>Таблиці: <code>mentor-bonus-all-features.csv</code>, <code>mentor-bonus-blocks.csv</code>.</p>"""


def render_page(study: dict[str, Any], notes: Notes) -> str:
    """The page: tracked method text and tables, conclusions from the notes file."""
    values = note_values(study)
    features = values["features"]
    return f"""{HEAD}
{BACK_LINK}
<h1>{PAGE_TITLE}</h1>
{notes.text("summary", **values)}
<p>Сторінку зроблено після зустрічі з менторкою 19.12: перевірити, що саме відбувається з ядром,
і зібрати таблицю ознак, які змінюються між контролем і найвищою дозою. У бонусному наборі
найвища доза — {TOP_DOSE} (EC90 немає), а ознак усього {features}, тому таблиця нижче містить
усі {features} за порядком сили зміни; перші 15 — це й є «топ-15».</p>
{features_section(study, notes, values)}
{nucleus_section(study, notes, values)}
{blocks_section(study, notes, values)}
{closing_section(notes, values)}
</body></html>"""


def main() -> None:
    """Run the study and write its tables, figure and page."""
    configure_logging()
    notes = Notes(PAGE)
    wells = load_wells()
    features = [name for name in wells.columns if name.split()[0] in FEATURE_OBJECTS]
    table = feature_table(wells, features)
    table.round(3).to_csv(OUT + "mentor-bonus-all-features.csv", index_label="feature")
    points = block_changes(wells)
    saved = points[["block", "column", "area", "intensity", TOTAL]]
    saved.round(2).to_csv(OUT + "mentor-bonus-blocks.csv", index=False)
    study = {
        "wells": wells,
        "table": table,
        "points": points,
        "correlation": float(np.corrcoef(points.area, points.intensity)[0, 1]),
    }
    logger.info("%s", saved.round(1).to_string())
    logger.info("area against intensity over the blocks: r = %.3f", study["correlation"])
    logger.info("%s", table.loc[TOTAL].to_dict())
    draw_figure(wells, points, notes.text("figure_scatter_title", default=SCATTER_TITLE))
    write_text(PAGE + ".html", render_page(study, notes))
    logger.info("wrote %s%s.html", OUT, PAGE)


if __name__ == "__main__":
    main()
