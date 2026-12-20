"""One-off for the biologists: the nucleus of Cmpd 3 in the DNA channel, well by well.

Run from the repository root after ``make reproduce``:
    uv run python -m research.cmpd3_nucleus
Writes runs/research/cmpd3-nucleus-*.{csv,png,html}: five pages, one per question asked.

Raw per-well values of the main plate, no run is read. Every nuclear feature of the DNA channel
is expressed as a percentage of the mean of the DMSO wells and shown for each replicate; the
spread of the DMSO wells themselves is the yardstick. The pages cover the two counts, the full
feature table, the middle dose read through texture, the top dose replicate by replicate, and
three technical checks: plate position, saturation and the link to the number of cells.
"""

import html
import logging
import math
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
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

RAW = "data/main-task/CP_4T1summary_by_well_raw_data_main_task.csv"
PLATE_MAP = "data/raw/plate_map_main.csv"
STEM = "cmpd3-nucleus"
CONTROL = "DMSO"
COMPOUND = "Cmpd 3"
DOSES = ("EC20", "EC50", "EC90")
MIDDLE_DOSE, TOP_DOSE = "EC50", "EC90"
PREFIX, SUFFIX = "Nuclei ", " wv1"
NUCLEI_COUNT = "Nuclei Nuclei Count wv1"
CELL_COUNT = "Cells Cell Count wv3"
AREA = "Nuclei Area wv1"
INTENSITY = "Nuclei Intensity wv1"
SPREAD = "Nuclei Intensity SD wv1"
MAXIMUM = "Nuclei Max Intensity wv1"
BACKGROUND = "Nuclei Global Bckg Intensity wv1"
#: Largest value a pixel can take. why: the file does not state the bit depth, but the
#: maxima of the other channels stop at exactly this value, which is the 16-bit limit.
CEILING = 65535
SPREAD_MULTIPLE = 3  # mean plus this many SDs is the rough upper edge of the nuclear signal
SIGN_LEVEL = 0.05  # a column leaning one way in this few rows by chance is marked
WHOLE_NUMBERS_FROM = 100  # a raw value this large is printed without decimals
COLOR_LIMIT = 40  # percent change at which the heat map stops getting darker
DARK_CELL = 25  # a heat-map cell beyond this gets white text
PAGES = {
    "counts": "Cmpd 3: кількість ядер і кількість клітин по лунках",
    "features": "Cmpd 3: усі ядерні ознаки DNA-каналу, % від DMSO",
    "texture": "Cmpd 3, EC50: площа й яскравість ядра проти текстури та неоднорідності",
    "ec90": "Cmpd 3, EC90: чи повертається ядро до контролю в усіх чотирьох реплікатах",
    "checks": "Cmpd 3: положення на планшеті, насичення DNA-каналу, кількість клітин",
}
SIZE, SHAPE, SIGNAL, UNEVEN, TEXTURE = (
    "Розмір",
    "Форма",
    "Інтенсивність",
    "Неоднорідність",
    "Текстура",
)
COUNT_GROUP, TECHNICAL, OTHER = "Кількість", "Технічні", "Інше"
#: Measurement of the DNA channel: its group and its name on the pages.
MEASUREMENTS = {
    "Nuclei Count": (COUNT_GROUP, "Кількість ядер"),
    "Area": (SIZE, "Площа ядра"),
    "Diameter": (SIZE, "Діаметр"),
    "Perimeter": (SIZE, "Периметр"),
    "Major Axis": (SIZE, "Велика вісь"),
    "Minor Axis": (SIZE, "Мала вісь"),
    "Gyration Radius": (SIZE, "Радіус інерції"),
    "Form Factor": (SHAPE, "Округлість (form factor)"),
    "Elongation": (SHAPE, "Видовженість (elongation)"),
    "Compactness": (SHAPE, "Компактність (compactness)"),
    "Chord Ratio": (SHAPE, "Відношення хорд"),
    "Displacement": (SHAPE, "Зміщення центру (displacement)"),
    "Intensity": (SIGNAL, "Середня інтенсивність"),
    "Total Intensity": (SIGNAL, "Сумарна інтенсивність"),
    "Max Intensity": (SIGNAL, "Максимальна інтенсивність"),
    "Intensity-Bckg": (SIGNAL, "Середня інтенсивність мінус фон"),
    "Total Intensity-Bckg": (SIGNAL, "Сумарна інтенсивність мінус фон"),
    "Intensity/Global Bckg": (SIGNAL, "Інтенсивність до фону"),
    "Light Flux": (SIGNAL, "Light flux"),
    "Intensity SD": (UNEVEN, "SD інтенсивності"),
    "Intensity CV": (UNEVEN, "CV інтенсивності"),
    "Skewness": (UNEVEN, "Асиметрія (skewness)"),
    "Kurtosis": (UNEVEN, "Ексцес (kurtosis)"),
    "Energy": (TEXTURE, "Energy"),
    "Entropy": (TEXTURE, "Entropy"),
    "Grey Level Non uniformity": (TEXTURE, "Grey level non-uniformity"),
    "High Grey Level Run Emphasis": (TEXTURE, "High grey level run emphasis"),
    "Low Grey Level Run Emphasis": (TEXTURE, "Low grey level run emphasis"),
    "Run Length Non uniformity": (TEXTURE, "Run length non-uniformity"),
    "Global Bckg Intensity": (TECHNICAL, "Фон лунки"),
    "cg X": (TECHNICAL, "Центр мас, X"),
    "cg Y": (TECHNICAL, "Центр мас, Y"),
    "Major Axis Angle": (TECHNICAL, "Кут великої осі"),
}
GROUP_ORDER = (COUNT_GROUP, SIZE, SHAPE, SIGNAL, UNEVEN, TEXTURE, TECHNICAL, OTHER)
#: Groups the middle-dose page reads: what the nucleus looks like, without the technical ones.
MORPHOLOGY_GROUPS = (SIZE, SHAPE, SIGNAL, UNEVEN, TEXTURE)
TRAJECTORIES = (
    NUCLEI_COUNT,
    AREA,
    INTENSITY,
    "Nuclei Total Intensity wv1",
    SPREAD,
    "Nuclei Intensity CV wv1",
    "Nuclei Skewness wv1",
    "Nuclei Kurtosis wv1",
    "Nuclei Form Factor wv1",
    "Nuclei Grey Level Non uniformity wv1",
    "Nuclei High Grey Level Run Emphasis wv1",
    BACKGROUND,
)
TRAJECTORY_COLUMNS = 4
POSITION_FEATURES = (NUCLEI_COUNT, AREA, INTENSITY, SPREAD, MAXIMUM, BACKGROUND)
SCATTERS = (AREA, INTENSITY, BACKGROUND)
REPLICATE_COLORS = ("#3b7dd8", "#3c8a4e", "#d9a400", "#c0392b")
DOSE_COLORS = {"EC20": "#8fb8de", "EC50": "#3b7dd8", "EC90": "#c0392b"}
WITHIN_CONTROL = "на EC50 в межах контролю"
ONLY_TOP = "зміна лише на EC90"
OPPOSITE = "на EC90 по інший бік від контролю"
NO_RETURN = "без повернення"
RETURNED = "ближче до контролю: {closer} з {wells} лунок"
COUNTS_HEADER = [
    "Лунка",
    "Умова",
    "Nuclei Count",
    "Cell Count",
    "Nuclei / Cell",
    "Nuclei Count, % від DMSO",
    "Cell Count, % від DMSO",
]
MEANS_HEADER = ["Група", "Ознака", "DMSO, середнє в одиницях файлу", *[f"{d}, %" for d in DOSES]]
TEXTURE_HEADER = [
    "Група",
    "Ознака",
    "DMSO, розкид",
    "EC50 по лунках, %",
    "EC50, середнє",
    "Лунок за межами контролю в один бік",
    "ρ з яскравістю в межах умови",
    "ρ з площею в межах умови",
]
RELATION_HEADER = [
    "Група",
    "Ознака",
    "ρ з кількістю ядер, усі лунки",
    "ρ в межах умови",
    f"ρ серед лунок {COMPOUND}",
]
SATURATION_HEADER = [
    "Лунка",
    "Умова",
    "Максимум",
    "Максимум, % від межі",
    "Середня, % від межі",
    f"Середня + {SPREAD_MULTIPLE} SD, % від межі",
]
CHANNEL_HEADER = ["Колонка файлу", "Найменший максимум", "Найбільший максимум", "Лунок на межі"]


def load_wells() -> pd.DataFrame:
    """Every well of the main plate with its compound, dose and condition."""
    raw, plate = pd.read_csv(RAW), pd.read_csv(PLATE_MAP)
    raw = raw.assign(well_id=raw.Row + raw.Column.astype(str).str.zfill(2))
    keys = ["well_id", "compound_id", "dose", "condition_id"]
    return raw.merge(plate[keys], on="well_id").set_index("well_id")


def measurement(feature: str) -> str:
    """The middle of a DNA-channel feature name: what is measured."""
    return feature[len(PREFIX) : -len(SUFFIX)]


def group_of(feature: str) -> str:
    """Group of a feature; a measurement nobody listed is kept under its own heading."""
    return MEASUREMENTS.get(measurement(feature), (OTHER, ""))[0]


def label_cell(feature: str) -> str:
    """Table cell naming a feature: the readable name over the name in the file."""
    label = MEASUREMENTS.get(measurement(feature), (OTHER, measurement(feature)))[1]
    return f"{html.escape(label)}<br><span class='low'>{html.escape(feature)}</span>"


def dna_features(wells: pd.DataFrame) -> list[str]:
    """Nuclear features of the DNA channel, group by group in the order of the file."""
    names = [name for name in wells.columns if name.startswith(PREFIX) and name.endswith(SUFFIX)]
    return sorted(names, key=lambda name: GROUP_ORDER.index(group_of(name)))


def rank_correlation(first: pd.Series, second: pd.Series) -> float:
    """Spearman correlation of two columns over the same wells."""
    return float(first.rank().corr(second.rank()))


def build_study(wells: pd.DataFrame) -> dict[str, Any]:
    """Percent of control for every well and feature, and the yardsticks the pages share."""
    features = dna_features(wells)
    controls = list(wells.index[wells.condition_id == CONTROL])
    percent = 100 * wells[features] / wells.loc[controls, features].mean()
    own = {dose: list(wells.index[wells.condition_id == f"{COMPOUND} {dose}"]) for dose in DOSES}
    # why: wells of one condition differ only by replicate, so their deviations from the
    # condition mean show which features move together regardless of the treatment.
    condition_mean = wells.groupby("condition_id")[features].transform("mean")
    return {
        "wells": wells,
        "features": features,
        "controls": controls,
        "own": own,
        "own_wells": [well for dose in DOSES for well in own[dose]],
        "percent": percent,
        "band": pd.DataFrame(
            {"low": percent.loc[controls].min(), "high": percent.loc[controls].max()}
        ),
        "within": 100 * (wells[features] / condition_mean - 1),
    }


def marked(value: float, band: pd.Series) -> str:
    """A percentage, bold when it lies outside the spread of the control wells."""
    text = number(value)
    return text if band.low <= value <= band.high else f"<b>{text}</b>"


def band_text(band: pd.Series) -> str:
    """Spread of the control wells of one feature, as percent of their mean."""
    return f"{number(band.low)}–{number(band.high)}"


def raw_number(value: float) -> str:
    """A value in the units of the file: large ones whole, small ones with three decimals."""
    return number(value, 0 if abs(value) >= WHOLE_NUMBERS_FROM else 3)


def band_side(values: pd.Series, band: pd.Series) -> int:
    """Which side of the control spread all the wells are on: +1, −1, or 0 when not all are."""
    if (values > band.high).all():
        return 1
    return -1 if (values < band.low).all() else 0


def counts_table(study: dict[str, Any]) -> pd.DataFrame:
    """The two counts and their ratio in every control well and every well of the compound."""
    wells = study["wells"].loc[[*study["controls"], *study["own_wells"]]]
    base = wells.loc[study["controls"], [NUCLEI_COUNT, CELL_COUNT]].mean()
    return pd.DataFrame(
        {
            "condition": wells.condition_id,
            "nuclei_count": wells[NUCLEI_COUNT],
            "cell_count": wells[CELL_COUNT],
            "nuclei_per_cell": wells[NUCLEI_COUNT] / wells[CELL_COUNT],
            "nuclei_percent": 100 * wells[NUCLEI_COUNT] / base[NUCLEI_COUNT],
            "cell_percent": 100 * wells[CELL_COUNT] / base[CELL_COUNT],
        }
    )


def texture_table(study: dict[str, Any]) -> pd.DataFrame:
    """The middle dose feature by feature, and what each feature moves with inside a condition."""
    percent, within = study["percent"], study["within"]
    middle = study["own"][MIDDLE_DOSE]
    rows = []
    for name in study["features"]:
        if group_of(name) not in MORPHOLOGY_GROUPS:
            continue
        band, values = study["band"].loc[name], percent.loc[middle, name]
        rows.append(
            {
                "feature": name,
                "mean": values.mean(),
                "beyond": max(int((values > band.high).sum()), int((values < band.low).sum())),
                "with_intensity": rank_correlation(within[name], within[INTENSITY]),
                "with_area": rank_correlation(within[name], within[AREA]),
            }
        )
    return pd.DataFrame(rows).set_index("feature")


def return_verdict(middle: pd.Series, top: pd.Series, band: pd.Series) -> str:
    """Where the top-dose wells of one feature stand against the middle dose and the control."""
    middle_side, top_side = band_side(middle, band), band_side(top, band)
    if middle_side == 0:
        return ONLY_TOP if top_side else WITHIN_CONTROL
    if top_side == -middle_side:
        return OPPOSITE
    closer = int(((top - 100).abs() < (middle - 100).abs().min()).sum())
    return RETURNED.format(closer=closer, wells=len(top)) if closer else NO_RETURN


def return_table(study: dict[str, Any]) -> pd.DataFrame:
    """The top dose against the middle one: each well, the mean without each well, the verdict."""
    percent = study["percent"]
    rows = []
    for name in study["features"]:
        band = study["band"].loc[name]
        middle = percent.loc[study["own"][MIDDLE_DOSE], name]
        top = percent.loc[study["own"][TOP_DOSE], name]
        without_one = [top.drop(well).mean() for well in top.index]
        shifted = band_side(middle, band) != 0
        rows.append(
            {
                "feature": name,
                "middle_mean": middle.mean(),
                "top_mean": top.mean(),
                "without_one_low": min(without_one),
                "without_one_high": max(without_one),
                # why: the share only means something when the middle dose left the control
                "remaining_share": 100 * (top.mean() - 100) / (middle.mean() - 100)
                if shifted
                else float("nan"),
                "verdict": return_verdict(middle, top, band),
            }
        )
    return pd.DataFrame(rows).set_index("feature")


def sign_probability(above: int, rows: int) -> float:
    """Two-sided chance that a fair coin lands this lopsided in this many tosses."""
    tail = min(above, rows - above)
    return min(1.0, 2 * sum(math.comb(rows, k) for k in range(tail + 1)) / 2**rows)


def column_table(study: dict[str, Any]) -> pd.DataFrame:
    """How each plate column deviates from the mean of its row, over all rows of the plate."""
    wells, within = study["wells"], study["within"]
    rows = []
    for name in POSITION_FEATURES:
        for column, part in within[name].groupby(wells.Column):
            above = int((part > 0).sum())
            rows.append(
                {
                    "feature": name,
                    "column": column,
                    "mean_deviation": part.mean(),
                    "rows_above": above,
                    "rows": len(part),
                    "sign_probability": sign_probability(above, len(part)),
                }
            )
    return pd.DataFrame(rows)


def row_table(study: dict[str, Any]) -> pd.DataFrame:
    """Every row of the plate in its order: the condition and its mean percent of control."""
    wells = study["wells"]
    table = study["percent"][list(POSITION_FEATURES)].groupby(wells.Row).mean()
    table.insert(0, "condition", wells.groupby("Row").condition_id.first())
    return table


def saturation_table(study: dict[str, Any]) -> pd.DataFrame:
    """The brightest value and the bulk of the nuclear signal against the pixel ceiling."""
    wells = study["wells"]
    edge = wells[INTENSITY] + SPREAD_MULTIPLE * wells[SPREAD]
    return pd.DataFrame(
        {
            "condition": wells.condition_id,
            "maximum": wells[MAXIMUM],
            "maximum_percent": 100 * wells[MAXIMUM] / CEILING,
            "mean_percent": 100 * wells[INTENSITY] / CEILING,
            "edge_percent": 100 * edge / CEILING,
        }
    )


def channel_table(wells: pd.DataFrame) -> pd.DataFrame:
    """Per channel: the range of the nuclear maximum and the wells that sit at the ceiling."""
    names = [name for name in wells.columns if name.startswith(PREFIX + "Max Intensity")]
    return pd.DataFrame(
        {
            "lowest": wells[names].min(),
            "highest": wells[names].max(),
            "at_ceiling": (wells[names] >= CEILING).sum(),
        }
    )


def relation_table(study: dict[str, Any]) -> pd.DataFrame:
    """Rank correlation of every feature with the number of nuclei, three ways."""
    wells, within, own = study["wells"], study["within"], study["own_wells"]
    features = [name for name in study["features"] if name != NUCLEI_COUNT]
    return pd.DataFrame(
        {
            "all_wells": [rank_correlation(wells[f], wells[NUCLEI_COUNT]) for f in features],
            "within_condition": [
                rank_correlation(within[f], within[NUCLEI_COUNT]) for f in features
            ],
            "compound_wells": [
                rank_correlation(wells.loc[own, f], wells.loc[own, NUCLEI_COUNT]) for f in features
            ],
        },
        index=pd.Index(features, name="feature"),
    )


def draw_heat_map(study: dict[str, Any]) -> None:
    """Every DNA feature in every control and compound well as a change from the control."""
    shown = [*study["controls"], *study["own_wells"]]
    change = study["percent"].loc[shown].T - 100
    figure, axis = plt.subplots(figsize=(12, 11))
    axis.imshow(
        change.to_numpy(), cmap="RdBu_r", vmin=-COLOR_LIMIT, vmax=COLOR_LIMIT, aspect="auto"
    )
    conditions = study["wells"].condition_id
    ticks = [f"{well}\n{conditions[well].replace(COMPOUND + ' ', '')}" for well in shown]
    axis.set_xticks(range(len(shown)), ticks, fontsize=8)
    axis.set_yticks(range(len(change)), [measurement(name) for name in change.index], fontsize=8)
    for line, values in enumerate(change.to_numpy()):
        for position, value in enumerate(values):
            color = "white" if abs(value) > DARK_CELL else "black"
            text = f"{round(value):+d}".replace("-", "−") if round(value) else "0"
            axis.text(position, line, text, ha="center", va="center", fontsize=6.5, color=color)
    axis.set_title(
        f"Ядерні ознаки DNA-каналу: зміна проти середнього {CONTROL}, % (колір обрізано на"
        f" ±{COLOR_LIMIT})",
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(f"{OUT}{STEM}-features.png", dpi=140)
    plt.close(figure)


def draw_trajectory(axis: plt.Axes, study: dict[str, Any], feature: str) -> None:
    """One feature across the doses: a dot per well, coloured by plate column."""
    percent, band = study["percent"][feature], study["band"].loc[feature]
    groups = [study["controls"], *[study["own"][dose] for dose in DOSES]]
    axis.axhspan(band.low, band.high, color="#eef2f6")
    axis.axhline(100, color="#8a93a0", lw=0.8)
    axis.plot(range(len(groups)), [percent[group].mean() for group in groups], color="black", lw=1)
    for position, group in enumerate(groups):
        for well, color in zip(group, REPLICATE_COLORS, strict=True):
            axis.scatter(position, percent[well], s=26, color=color, zorder=3)
    axis.set_xticks(range(len(groups)), [CONTROL, *DOSES], fontsize=8)
    axis.tick_params(axis="y", labelsize=8)
    axis.set_title(measurement(feature), fontsize=9)


def draw_trajectories(study: dict[str, Any]) -> None:
    """Key features across the doses of the compound, replicate by replicate."""
    lines = math.ceil(len(TRAJECTORIES) / TRAJECTORY_COLUMNS)
    figure, axes = plt.subplots(lines, TRAJECTORY_COLUMNS, figsize=(14, 3.1 * lines))
    for axis, feature in zip(axes.ravel(), TRAJECTORIES, strict=True):
        draw_trajectory(axis, study, feature)
    columns = sorted(study["wells"].Column.unique())
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=color, label=f"колонка {column}")
        for column, color in zip(columns, REPLICATE_COLORS, strict=True)
    ]
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    figure.suptitle(
        f"{COMPOUND}: % від середнього {CONTROL}; сіра смуга — розкид лунок {CONTROL}", fontsize=10
    )
    figure.tight_layout(rect=(0, 0.03, 1, 0.98))
    figure.savefig(f"{OUT}{STEM}-doses.png", dpi=140)
    plt.close(figure)


def draw_count_relation(study: dict[str, Any]) -> None:
    """Three features against the number of nuclei: the whole plate, the compound on top."""
    percent, wells = study["percent"], study["wells"]
    figure, axes = plt.subplots(1, len(SCATTERS), figsize=(14, 4.4))
    for axis, feature in zip(axes, SCATTERS, strict=True):
        axis.scatter(
            percent[NUCLEI_COUNT], percent[feature], s=22, color="#c5ccd6", label="решта планшета"
        )
        controls = study["controls"]
        axis.scatter(
            percent.loc[controls, NUCLEI_COUNT],
            percent.loc[controls, feature],
            s=40,
            color="black",
            label=CONTROL,
        )
        for dose in DOSES:
            own = study["own"][dose]
            axis.scatter(
                percent.loc[own, NUCLEI_COUNT],
                percent.loc[own, feature],
                s=55,
                color=DOSE_COLORS[dose],
                label=f"{COMPOUND} {dose}",
            )
            for well in own:
                position = (percent.at[well, NUCLEI_COUNT], percent.at[well, feature])
                axis.annotate(well, position, fontsize=7, xytext=(4, 3), textcoords="offset points")
        axis.set_xlabel(f"кількість ядер, % від {CONTROL}")
        axis.set_ylabel(f"{measurement(feature)}, % від {CONTROL}")
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle(f"Ознака проти кількості ядер: усі {len(wells)} лунки планшета", fontsize=10)
    figure.tight_layout()
    figure.savefig(f"{OUT}{STEM}-count-relation.png", dpi=140)
    plt.close(figure)


def note_values(study: dict[str, Any]) -> dict[str, Any]:
    """Everything the conclusions in the notes files may refer to."""
    percent, wells = study["percent"], study["wells"]
    means = {dose: percent.loc[study["own"][dose]].mean() for dose in DOSES}
    return {
        "wells": len(wells),
        "equal_counts": int((wells[NUCLEI_COUNT] == wells[CELL_COUNT]).sum()),
        "features": len(study["features"]),
        "level": {dose: mean.map(number).to_dict() for dose, mean in means.items()},
        "change": {
            dose: (mean - 100).map(lambda value: number(value, 1, True)).to_dict()
            for dose, mean in means.items()
        },
        "well": {well: percent.loc[well].map(number).to_dict() for well in study["own_wells"]},
        "count": wells[NUCLEI_COUNT].to_dict(),
    }


def page(key: str, notes: Notes, values: dict[str, Any], body: str) -> str:
    """One page: the shared head, links to the sibling pages, the summary and the body."""
    title = PAGES[key]
    siblings = " · ".join(
        f"<b>{html.escape(name)}</b>"
        if other == key
        else f"<a href='{STEM}-{other}.html'>{html.escape(name)}</a>"
        for other, name in PAGES.items()
    )
    return f"""<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'>
<title>{html.escape(title)}</title>{CSS}</head><body>
{BACK_LINK}
<p class='low'>Запит біологів 20.12, п'ять сторінок: {siblings}</p>
<h1>{html.escape(title)}</h1>
{notes.text("summary", **values)}
<p>Дані — сирі значення по лунках основного планшета (4T1), без нормалізації пайплайна.
«% від DMSO» — значення лунки, поділене на середнє чотирьох лунок {CONTROL} і помножене на 100;
100 означає «як у контролі». Чотири реплікати — це чотири сусідні лунки одного ряду планшета
(колонки 2–5), тобто технічні повтори на одному планшеті.</p>
{body}
</body></html>"""


def counts_page(study: dict[str, Any], values: dict[str, Any]) -> str:
    """Page one: the two counts well by well and whether they are independent."""
    notes, table = Notes(f"{STEM}-counts"), counts_table(study)
    table.round(3).to_csv(f"{OUT}{STEM}-counts.csv", index_label="well")
    rows = [
        [
            well,
            html.escape(row.condition),
            int(row.nuclei_count),
            int(row.cell_count),
            number(row.nuclei_per_cell, 3),
            number(row.nuclei_percent),
            number(row.cell_percent),
        ]
        for well, row in table.iterrows()
    ]
    body = f"""<h2>Дві кількості в кожній лунці</h2>
<p>У файлі кількість ядер — колонка <code>{NUCLEI_COUNT}</code> (сегментація в DNA-каналі),
кількість клітин — <code>{CELL_COUNT}</code> (межі клітин визначено в каналі wv3). У всьому
файлі {values["wells"]} лунок; значення двох колонок збігаються в {values["equal_counts"]} з
них.</p>
{grid(COUNTS_HEADER, rows)}
{notes.text("reading", **values)}
<p>Таблиця: <code>{STEM}-counts.csv</code>.</p>"""
    return page("counts", notes, values, body)


def features_page(study: dict[str, Any], values: dict[str, Any]) -> str:
    """Page two: every DNA feature in percent of control, each replicate and the means."""
    notes, percent, wells = Notes(f"{STEM}-features"), study["percent"], study["wells"]
    shown = [*study["controls"], *study["own_wells"]]
    percent.loc[shown].T.round(2).to_csv(f"{OUT}{STEM}-percent.csv", index_label="feature")
    wells.loc[shown, study["features"]].T.to_csv(f"{OUT}{STEM}-raw.csv", index_label="feature")
    header = ["Група", "Ознака", "DMSO, розкид"]
    header += [f"{dose} {well}" for dose in DOSES for well in study["own"][dose]]
    by_well, means = [], []
    for name in study["features"]:
        band = study["band"].loc[name]
        start = [group_of(name), label_cell(name)]
        cells = [marked(percent.at[well, name], band) for well in study["own_wells"]]
        by_well.append([*start, band_text(band), *cells])
        dose_means = [marked(percent.loc[study["own"][d], name].mean(), band) for d in DOSES]
        means.append([*start, raw_number(wells.loc[study["controls"], name].mean()), *dose_means])
    body = f"""<h2>1. Кожна лунка окремо</h2>
<p>Усі {values["features"]} ядерні ознаки DNA-каналу (wv1), які є у файлі. «DMSO, розкид» —
найменше й найбільше значення серед чотирьох контрольних лунок у тих самих відсотках; <b>жирним</b>
виділено лунки, що виходять за цей розкид. Контрольних лунок лише чотири, тому розкид —
орієнтир, а не статистичний поріг.</p>
{grid(header, by_well)}
<img src='{STEM}-features.png' alt='Теплова карта ознак DNA-каналу по лунках'>
<h2>2. Середні по дозах</h2>
{grid(MEANS_HEADER, means)}
<p class='note'>Відсоток від контролю має зміст для величин, які не можуть бути від'ємними
(площа, інтенсивність, SD). Асиметрія й ексцес можуть переходити через нуль, тому для них
поруч варто дивитися сирі значення: <code>{STEM}-raw.csv</code>.</p>
{notes.text("reading", **values)}
<p>Таблиці: <code>{STEM}-percent.csv</code> (відсотки, разом із лунками {CONTROL}),
<code>{STEM}-raw.csv</code> (значення в одиницях файлу).</p>"""
    return page("features", notes, values, body)


def texture_page(study: dict[str, Any], values: dict[str, Any]) -> str:
    """Page three: whether texture and unevenness agree with the smaller, brighter nucleus."""
    notes, table, percent = Notes(f"{STEM}-texture"), texture_table(study), study["percent"]
    table.round(3).to_csv(f"{OUT}{STEM}-texture.csv")
    middle = study["own"][MIDDLE_DOSE]
    rows = [
        [
            group_of(name),
            label_cell(name),
            band_text(study["band"].loc[name]),
            " / ".join(number(percent.at[well, name]) for well in middle),
            marked(row["mean"], study["band"].loc[name]),
            f"{int(row.beyond)} з {len(middle)}",
            number(row.with_intensity, 2, True),
            number(row.with_area, 2, True),
        ]
        for name, row in table.iterrows()
    ]
    body = f"""<h2>1. {MIDDLE_DOSE}: розмір, інтенсивність, неоднорідність, текстура</h2>
<p>Лунки {MIDDLE_DOSE}: {", ".join(middle)}. Останні дві колонки показують, чи ознака є
окремим спостереженням. Для них з кожної лунки планшета віднято середнє її умови, тож лишається
лише різниця між реплікатами, і пораховано рангову кореляцію (ρ Спірмена) цього залишку із
залишком середньої інтенсивності та площі ядра по всіх {values["wells"]} лунках. ρ близько ±1
означає, що ознака рухається разом з яскравістю чи розміром за будь-якої обробки — тобто
повторює їх, а не додає нове.</p>
{grid(TEXTURE_HEADER, rows)}
<img src='{STEM}-doses.png' alt='Ключові ознаки по дозах і реплікатах'>
{notes.text("reading", **values)}
<p class='warn'><b>Обмеження.</b> У файлі — середні по лунці, а не окремі ядра: чи змінилися всі
ядра однаково, чи з'явилася окрема субпопуляція, звідси не видно. Як саме програма рахує SD,
асиметрію й ексцес (усередині ядра чи між ядрами), у файлі не зазначено.</p>
<p>Таблиця: <code>{STEM}-texture.csv</code>.</p>"""
    return page("texture", notes, values, body)


def ec90_page(study: dict[str, Any], values: dict[str, Any]) -> str:
    """Page four: the top dose replicate by replicate against the middle dose and the control."""
    notes, table, percent = Notes(f"{STEM}-ec90"), return_table(study), study["percent"]
    table.round(3).to_csv(f"{OUT}{STEM}-ec90.csv")
    top = study["own"][TOP_DOSE]
    header = ["Група", "Ознака", "DMSO, розкид", f"{MIDDLE_DOSE}, середнє"]
    header += [f"{TOP_DOSE} {well}" for well in top]
    header += [
        f"{TOP_DOSE}, середнє",
        "Середнє без однієї лунки",
        "Лишилося від зсуву, %",
        "Оцінка",
    ]
    rows = []
    for name, row in table.iterrows():
        band = study["band"].loc[name]
        share = "—" if math.isnan(row.remaining_share) else number(row.remaining_share, 0)
        rows.append(
            [
                group_of(name),
                label_cell(name),
                band_text(band),
                marked(row.middle_mean, band),
                *[marked(percent.at[well, name], band) for well in top],
                marked(row.top_mean, band),
                f"{number(row.without_one_low)}–{number(row.without_one_high)}",
                share,
                html.escape(row.verdict),
            ]
        )
    body = f"""<h2>1. {TOP_DOSE} по лунках проти {MIDDLE_DOSE} і контролю</h2>
<p>«Середнє без однієї лунки» — діапазон середнього {TOP_DOSE}, якщо по черзі прибирати кожну з
чотирьох лунок: вузький діапазон означає, що жодна окрема лунка результат не визначає. «Лишилося
від зсуву» — яку частку відхилення {MIDDLE_DOSE} від контролю зберігає середнє {TOP_DOSE}
(100 — без змін, 0 — як у контролі, від'ємне — по інший бік); пораховано лише там, де всі лунки
{MIDDLE_DOSE} вийшли за розкид контролю в один бік. «Оцінка»: лунка {TOP_DOSE} «ближче до
контролю», якщо вона ближча до 100, ніж кожна з лунок {MIDDLE_DOSE}.</p>
{grid(header, rows)}
<img src='{STEM}-doses.png' alt='Ключові ознаки по дозах і реплікатах'>
{notes.text("reading", **values)}
<p>Таблиця: <code>{STEM}-ec90.csv</code>.</p>"""
    return page("ec90", notes, values, body)


def position_section(study: dict[str, Any], notes: Notes, values: dict[str, Any]) -> str:
    """Plate columns against their rows, and the rows in their order on the plate."""
    columns, by_row = column_table(study), row_table(study)
    columns.round(4).to_csv(f"{OUT}{STEM}-columns.csv", index=False)
    by_row.round(2).to_csv(f"{OUT}{STEM}-rows.csv", index_label="row")
    numbers = sorted(columns.column.unique())
    column_rows = []
    for name, part in columns.groupby("feature", sort=False):
        cells = []
        for _, row in part.iterrows():
            text = f"{number(row.mean_deviation, 1, True)} % · {row.rows_above} з {row.rows}"
            cells.append(f"<b>{text}</b>" if row.sign_probability < SIGN_LEVEL else text)
        column_rows.append([label_cell(name), *cells])
    row_rows = [
        [row_name, html.escape(row.condition), *[number(row[f]) for f in POSITION_FEATURES]]
        for row_name, row in by_row.iterrows()
    ]
    row_header = [
        "Ряд",
        "Умова",
        *[f"{measurement(f)}, % від {CONTROL}" for f in POSITION_FEATURES],
    ]
    return f"""<h2>1. Положення на планшеті</h2>
<p>Розкладка: кожна умова займає один ряд, реплікати — колонки 2–5; {CONTROL} стоїть у ряду B,
{COMPOUND} — у рядах L ({TOP_DOSE}), M ({MIDDLE_DOSE}) і N (EC20). Доза збігається з рядом, тому
вплив ряду від впливу дози відділити неможливо. Вплив колонки перевірити можна: у кожному з
{values["plate_rows"]} рядів планшета відхилення лунки від середнього свого ряду не залежить від
обробки. У таблиці — середнє таке відхилення для колонки і в скількох рядах колонка вища за
середнє ряду; <b>жирним</b> — коли такий перекіс у бік випадковий рідше ніж у {SIGN_LEVEL:.0%}
випадків (знаковий тест; серед {len(columns)} комірок одна-дві можуть вийти жирними випадково).</p>
{grid(["Ознака", *[f"Колонка {n}" for n in numbers]], column_rows)}
<p>Ряди в порядку планшета (середнє чотирьох лунок):</p>
{grid(row_header, row_rows)}
{notes.text("position", **values)}"""


def saturation_section(study: dict[str, Any], notes: Notes, values: dict[str, Any]) -> str:
    """The nuclear maximum against the pixel ceiling, per well and per channel."""
    table, channels = saturation_table(study), channel_table(study["wells"])
    table.round(2).to_csv(f"{OUT}{STEM}-saturation.csv", index_label="well")
    shown = table.loc[[*study["controls"], *study["own_wells"]]]
    rows = [
        [
            well,
            html.escape(row.condition),
            int(row.maximum),
            number(row.maximum_percent),
            number(row.mean_percent),
            number(row.edge_percent),
        ]
        for well, row in shown.iterrows()
    ]
    channel_rows = [
        [
            html.escape(name),
            int(row.lowest),
            int(row.highest),
            f"{int(row.at_ceiling)} з {len(table)}",
        ]
        for name, row in channels.iterrows()
    ]
    return f"""<h2>2. Насичення DNA-каналу</h2>
<p>Межею взято {CEILING} — найбільше значення 16-бітного пікселя: розрядність у файлі не вказано,
але максимуми в інших каналах зупиняються рівно на цьому числі. «Середня + {SPREAD_MULTIPLE} SD»
— орієнтир верхнього краю основної маси ядерного сигналу.</p>
{grid(SATURATION_HEADER, rows)}
<p>Максимум ядерного сигналу в кожному каналі по всіх {len(table)} лунках планшета:</p>
{grid(CHANNEL_HEADER, channel_rows)}
{notes.text("saturation", **values)}
<p class='warn'><b>Обмеження.</b> У файлі одне значення максимуму на лунку. Частку ядер із
насиченими пікселями з нього порахувати неможливо — для цього потрібні дані по окремих ядрах або
самі зображення.</p>"""


def relation_section(study: dict[str, Any], notes: Notes, values: dict[str, Any]) -> str:
    """Every DNA feature against the number of nuclei."""
    table = relation_table(study)
    table.round(3).to_csv(f"{OUT}{STEM}-count-relation.csv")
    rows = [
        [group_of(name), label_cell(name), *[number(value, 2, True) for value in row]]
        for name, row in table.iterrows()
    ]
    own = len(study["own_wells"])
    return f"""<h2>3. Зв'язок із кількістю клітин</h2>
<p>Рангова кореляція (ρ Спірмена) кожної ознаки з кількістю ядер трьома способами: по всіх
{values["wells"]} лунках планшета (тут доза й кількість клітин змішані — сильніша обробка
одночасно вбиває клітини і змінює ядро); у межах умови (з кожної лунки віднято середнє її
умови, тож лишається лише різниця між реплікатами — це найближче до «чистого» впливу
щільності); серед {own} лунок {COMPOUND}.</p>
<img src='{STEM}-count-relation.png' alt='Ознаки проти кількості ядер'>
{grid(RELATION_HEADER, rows)}
{notes.text("relation", **values)}"""


def checks_page(study: dict[str, Any], values: dict[str, Any]) -> str:
    """Page five: plate position, saturation and the link to the number of cells."""
    notes = Notes(f"{STEM}-checks")
    values = {**values, "plate_rows": study["wells"].Row.nunique()}
    body = f"""{position_section(study, notes, values)}
{saturation_section(study, notes, values)}
{relation_section(study, notes, values)}
<p>Таблиці: <code>{STEM}-columns.csv</code>, <code>{STEM}-rows.csv</code>,
<code>{STEM}-saturation.csv</code>, <code>{STEM}-count-relation.csv</code>.</p>"""
    return page("checks", notes, values, body)


def main() -> None:
    """Run the study and write its tables, figures and five pages."""
    configure_logging()
    study = build_study(load_wells())
    values = note_values(study)
    draw_heat_map(study)
    draw_trajectories(study)
    draw_count_relation(study)
    renderers = {
        "counts": counts_page,
        "features": features_page,
        "texture": texture_page,
        "ec90": ec90_page,
        "checks": checks_page,
    }
    for key, render in renderers.items():
        write_text(f"{STEM}-{key}.html", render(study, values))
        logger.info("wrote %s%s-%s.html", OUT, STEM, key)


if __name__ == "__main__":
    main()
