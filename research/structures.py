"""One-off: which structures change, do the compounds agree, and which features can be trusted.

Run from the repository root:  uv run python -m research.structures
Writes runs/research/structures*.{csv,png,html}.
"""

import html
import logging
from dataclasses import dataclass
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from cellpainting.features import parse_feature  # noqa: E402
from research.common import BACK_LINK, OUT, Notes, configure_logging, write_text  # noqa: E402

logger = logging.getLogger(__name__)

RUN = "runs/enamine-4t1/compare/latest/tables/"
RAW = "data/main-task/CP_4T1summary_by_well_raw_data_main_task.csv"
PLATE_MAP = "data/raw/plate_map_main.csv"
COUNT = "Nuclei Nuclei Count wv1"
COMPOUNDS = ["Piperine", "Cmpd 1", "Cmpd 2", "Cmpd 3"]
STRONG_DOSES = ("EC50", "EC90")
ALL_DOSES = ("EC20", "EC50", "EC90")
TOP_DOSE = "EC90"
STRONG = [f"{c} {d}" for c in COMPOUNDS for d in STRONG_DOSES]
DENSITY_P = 0.01  # a feature follows density when its within-condition link has p below this
STAINS = {"DNA": "ДНК", "ER": "ER", "RNA": "РНК", "AGP": "AGP", "Mito": "мітохондрії"}
UNEVEN = ("Skewness", "Kurtosis", "Intensity CV")
TECHNICAL = ("cg X", "cg Y", "Major Axis Angle")
TEXTURE = ("Grey Level", "Energy", "Entropy", "Run Length")
KIND_TECHNICAL = "технічна (положення в полі зору)"
KIND_BACKGROUND = "побудована на фоні зображення"
KIND_CEILING = "обмежена стелею детектора"
KIND_TEXTURE = "текстура і нерівномірність"
KIND_SHAPE = "розмір і форма"
UNUSABLE = (KIND_TECHNICAL, KIND_BACKGROUND, KIND_CEILING)
TRUSTED = "так"
DENSITY = "обережно: щільність"
NO_TECHNICAL, NO_BACKGROUND, NO_CEILING = "ні: технічна", "ні: фон", "ні: стеля детектора"
REMOVED = "вилучено"
BROAD = {
    "Ядро: розмір і форма": "Ядро: розмір і форма",
    "Клітина: розмір і форма": "Клітина: розмір і форма",
    "Хроматин": "Хроматин (ДНК-сигнал у ядрі)",
    "ER": "ER",
    "РНК": "РНК і ядерця",
    "AGP": "AGP: актин, Гольджі, мембрана",
    "мітохондрії": "Мітохондрії",
}
ORDER = [
    "Ядро: розмір і форма",
    "Хроматин (ДНК-сигнал у ядрі)",
    "Клітина: розмір і форма",
    "ER",
    "РНК і ядерця",
    "AGP: актин, Гольджі, мембрана",
    "Мітохондрії",
]
SET_NO_UNUSABLE = "без фонових, технічних і обрізаних"
SET_TRUSTED = "лише незалежні від щільності"
#: Pairs of conditions whose likeness is followed across the feature sets.
TRACKED_PAIRS = (("Cmpd 1 EC90", "Cmpd 2 EC50"), ("Piperine EC90", "Cmpd 1 EC90"))
ROBUST_COLUMNS = ["Cmpd 3 EC50", "Cmpd 3 EC90", "Cmpd 2 EC90", "Piperine EC90"]
PERCENT_LABELS = {
    "Nuclei Area wv1": "Площа ядра",
    "Cells Area wv3": "Площа клітини",
    "Cells Form Factor wv3": "Округлість клітини (form factor)",
    "Nuclei Intensity CV wv1": "Нерівномірність ДНК-сигналу в ядрі (CV)",
    "Nuclei Intensity CV wv3": "Нерівномірність РНК-сигналу в ядрі (CV)",
    "Cells Intensity (Cell) wv4": "Інтенсивність AGP у клітині",
    "Organelles Total Intensity wv4": "Сумарна інтенсивність AGP-органел",
    "Organelles Total Area wv4": "Сумарна площа AGP-органел",
    "Cells Intensity (Cyto) wv5": "Інтенсивність мітохондрій у цитоплазмі",
}
EXAMPLES = [*PERCENT_LABELS, "Cells Entropy wv4"]
OBJECT_LABELS = {"Nuclei ": "ядро · ", "Cells ": "клітина · ", "Organelles ": "органели · "}
COLOR_LIMIT = 8
DENSE_SHOWN = 12
MIN_FEATURES_FOR_AGREEMENT = 2
CSS = (
    "<style>body{font:16px/1.55 -apple-system,'Segoe UI',sans-serif;max-width:1000px;"
    "margin:2rem auto;padding:0 1.2rem;color:#1c2430}h2{margin-top:2.2rem;"
    "border-bottom:2px solid #d5dbe3;padding-bottom:.3rem}table{border-collapse:collapse;"
    "font-size:.88rem;margin:.8rem 0}th,td{border:1px solid #d5dbe3;padding:.3rem .55rem;"
    "text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eef2f6}"
    "img{max-width:100%}.note{background:#fff6dc;border-left:4px solid #d9a400;"
    "padding:.5rem .9rem}.key{background:#e8f3ea;border-left:4px solid #3c8a4e;"
    "padding:.6rem 1rem}.low{color:#8a93a0}td.t{text-align:left}</style>"
)
PAGE_TITLE = "Які структури змінюються і яким ознакам довіряти"
HEADING = "Які структури змінюються, чи збігаються вони між сполуками і яким ознакам довіряти"


@dataclass(frozen=True)
class Plate:
    """The main plate on the scale of the pipeline's pooled profiles.

    Attributes:
        profiles: condition profiles in pooled z units, from the latest main-task run.
        features: profile features.
        wells: raw per-well values with the condition of each well.
        values: the profile features per well.
        condition: condition of each well.
        weak: conditions without an effect above the noise threshold, control included.
    """

    profiles: pd.DataFrame
    features: list[str]
    wells: pd.DataFrame
    values: pd.DataFrame
    condition: pd.Series
    weak: list[str]


def load_plate() -> Plate:
    """Read the pooled profiles of the latest run and the raw wells behind them."""
    profiles = pd.read_csv(RUN + "profiles-pooled.csv", index_col=0)
    features = list(profiles.columns)
    noise = pd.read_csv(RUN + "effect-significance-pooled.csv")
    raw, plate = pd.read_csv(RAW), pd.read_csv(PLATE_MAP)
    raw = raw.assign(well_id=raw.Row + raw.Column.astype(str).str.zfill(2))
    wells = raw.merge(plate[["well_id", "condition_id"]], on="well_id").set_index("well_id")
    return Plate(
        profiles=profiles,
        features=features,
        wells=wells,
        values=wells[features].astype(float),
        condition=wells.condition_id,
        weak=list(noise.condition_id[~noise.above_noise]),
    )


def kind(name: str) -> str:
    """What sort of measurement a feature is, or why it cannot be read as morphology."""
    parsed = parse_feature(name)
    if any(key in name for key in TECHNICAL):
        return KIND_TECHNICAL
    if "Bckg" in name:
        return KIND_BACKGROUND
    if "Max Intensity" in name:
        # why: a 16-bit detector tops out at 65 535; where the maximum sits at that ceiling
        # the value is cut off, not measured.
        return KIND_CEILING
    if any(key in name for key in UNEVEN + TEXTURE) or parsed.family == "texture":
        return KIND_TEXTURE
    if parsed.family == "intensity" or "Light Flux" in name:
        return "інтенсивність"
    if parsed.object == "Organelles":
        return "органели: кількість і форма"
    return KIND_SHAPE


def structure(name: str) -> str:
    """The cell structure a feature describes, by channel and kind of measurement."""
    parsed, what = parse_feature(name), kind(name)
    stain = STAINS.get(parsed.stain, parsed.stain)
    if what in UNUSABLE:
        return what
    if what == KIND_SHAPE:
        return "Ядро: розмір і форма" if parsed.object == "Nuclei" else "Клітина: розмір і форма"
    if parsed.object == "Organelles":
        return f"AGP-органели: {what.replace('органели: ', '')}"
    where = "у ядрі" if parsed.object == "Nuclei" else "у клітині"
    if parsed.stain == "DNA":
        return f"Хроматин (ДНК): {what}"
    return f"{stain} {where}: {what}"


def broad_structure(name: str) -> str:
    """The broad group a detailed structure belongs to, or the mark of a removed feature."""
    return next((label for key, label in BROAD.items() if name.startswith(key)), REMOVED)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine between two vectors."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def pairwise(names: list[str]) -> list[tuple[str, str]]:
    """Every unordered pair of names, in order."""
    return [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]


def density_link(plate: Plate, table: pd.DataFrame) -> dict[str, Any]:
    """Add to the table whether each feature follows the cell count at a fixed treatment.

    Returns:
        The within-condition residuals, their link to log count and the pooled SD, for the
        later steps.
    """
    # why: across conditions the count falls because of the compounds, so a plain correlation
    # confuses "depends on density" with "changed by the same treatment". Inside a condition
    # the treatment is the same, and what is left is the well-to-well link with cell number.
    values, condition = plate.values, plate.condition
    log_count = np.log(plate.wells[COUNT].astype(float))
    inside_count = log_count - log_count.groupby(condition).transform("mean")
    inside = values - values.groupby(condition).transform("mean")
    freedom = len(values) - condition.nunique() - 1
    slope = inside.apply(lambda column: float(np.polyfit(inside_count, column, 1)[0]))
    within_r = inside.apply(lambda column: float(np.corrcoef(inside_count, column)[0, 1]))
    t_value = within_r * np.sqrt(freedom / (1 - within_r**2))
    table["within_condition_r"] = within_r.to_numpy()
    table["within_condition_p"] = 2 * stats.t.sf(np.abs(t_value.to_numpy()), freedom)
    table["across_wells_r"] = values.apply(
        lambda column: float(np.corrcoef(log_count, column)[0, 1])
    ).to_numpy()
    table["follows_density"] = table.within_condition_p < DENSITY_P
    return {
        "log_count": log_count,
        "inside_count": inside_count,
        "inside": inside,
        "slope": slope,
        "freedom": freedom,
        "pooled_sd": np.sqrt((inside**2).sum() / (len(values) - condition.nunique())),
    }


def add_profiles_and_trust(plate: Plate, table: pd.DataFrame, link: dict[str, Any]) -> None:
    """Add the strong conditions, what density alone would do to them, and the trust mark."""
    log_count, condition = link["log_count"], plate.condition
    count_shift = log_count.groupby(condition).mean() - log_count[condition == "DMSO"].mean()
    # why: what density alone would do to each condition, in the pooled z units of the profiles
    expected = pd.DataFrame(
        np.outer(count_shift, link["slope"] / link["pooled_sd"]),
        index=count_shift.index,
        columns=plate.features,
    )
    for name in STRONG:
        table[name] = plate.profiles.loc[name].to_numpy()
        table[name + " | від щільності"] = expected.loc[name].to_numpy()
    table["trust"] = np.select(
        [
            table.structure.str.startswith("технічна"),
            table.structure.str.startswith("побудована"),
            table.structure.str.startswith("обмежена"),
            table.follows_density,
        ],
        [NO_TECHNICAL, NO_BACKGROUND, NO_CEILING, DENSITY],
        TRUSTED,
    )


def add_half_plate_slopes(plate: Plate, table: pd.DataFrame, link: dict[str, Any]) -> dict:
    """Repeat the density slope on wells without an effect and on the rest; compare the two."""

    def inside_slopes(mask: np.ndarray) -> pd.Series:
        """Slope of each feature on log cell count between wells of the same condition."""
        return (link["inside"][mask] / link["pooled_sd"]).apply(
            lambda column: float(np.polyfit(link["inside_count"][mask], column, 1)[0])
        )

    weak = plate.condition.isin(plate.weak).to_numpy()
    table["slope_untreated_like"] = inside_slopes(weak).to_numpy()
    table["slope_treated"] = inside_slopes(~weak).to_numpy()
    flagged = table[table.follows_density]
    same_sign = np.sign(flagged.slope_untreated_like) == np.sign(flagged.slope_treated)
    return {
        "flagged": len(flagged),
        "same_sign_in_both_halves": int(same_sign.sum()),
        "slope_correlation_flagged": float(
            np.corrcoef(flagged.slope_untreated_like, flagged.slope_treated)[0, 1]
        ),
        "slope_correlation_all": float(
            np.corrcoef(table.slope_untreated_like, table.slope_treated)[0, 1]
        ),
    }


def feature_table(plate: Plate) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """One line per feature: structure, density link, strong profiles and trust.

    Returns:
        The table, the agreement of the density check between the two halves of the plate,
        and the density link details.
    """
    table = pd.DataFrame({"feature": plate.features})
    table["structure"] = table.feature.map(structure)
    table["stain"] = table.feature.map(lambda n: STAINS.get(parse_feature(n).stain, "—"))
    link = density_link(plate, table)
    add_profiles_and_trust(plate, table, link)
    agreement = add_half_plate_slopes(plate, table, link)
    table["broad"] = table.structure.map(broad_structure)
    return table, agreement, link


def agreement_between_compounds(part: pd.DataFrame, dose: str) -> list[float]:
    """Cosine between every pair of compounds at one dose, over the features of a group."""
    names = [f"{c} {dose}" for c in COMPOUNDS]
    return [cosine(part[a].to_numpy(), part[b].to_numpy()) for a, b in pairwise(names)]


def structure_groups(usable: pd.DataFrame) -> pd.DataFrame:
    """Per broad structure: effect strength per condition and agreement between compounds."""
    rows = []
    for name, part in usable.groupby("broad"):
        clean = part[part.trust == TRUSTED]
        record = {"structure": name, "features": len(part), "trusted": len(clean)}
        for condition_name in STRONG:
            record[condition_name] = float(np.sqrt((part[condition_name] ** 2).mean()))
            record[condition_name + " trusted"] = float(
                np.sqrt((clean[condition_name] ** 2).mean())
            )
        for dose in STRONG_DOSES:
            pairs = agreement_between_compounds(part, dose)
            record[f"agreement {dose}"] = float(np.mean(pairs))
            record[f"agreement {dose} min"] = float(np.min(pairs))
            record[f"agreement {dose} trusted"] = (
                float(np.mean(agreement_between_compounds(clean, dose)))
                if len(clean) > MIN_FEATURES_FOR_AGREEMENT
                else np.nan
            )
        rows.append(record)
    return pd.DataFrame(rows).set_index("structure")


def robustness(plate: Plate, table: pd.DataFrame) -> pd.DataFrame:
    """Effect strength and likeness on all features, the usable ones and the trusted ones."""
    profiles = plate.profiles
    sets = (
        (f"усі {len(plate.features)}", plate.features),
        (SET_NO_UNUSABLE, list(table.feature[table.broad != REMOVED])),
        (SET_TRUSTED, list(table.feature[table.trust == TRUSTED])),
    )
    check = []
    for label, columns in sets:
        strength = np.sqrt((profiles[columns] ** 2).mean(axis=1))
        record = {"features": label, "n": len(columns)}
        for compound in COMPOUNDS:
            for dose in ALL_DOSES:
                record[f"{compound} {dose}"] = float(strength[f"{compound} {dose}"])
        top = profiles.loc[[f"{c} {TOP_DOSE}" for c in COMPOUNDS], columns]
        record[f"agreement {TOP_DOSE}"] = float(
            np.mean(
                [
                    cosine(top.loc[a].to_numpy(), top.loc[b].to_numpy())
                    for a, b in pairwise(list(top.index))
                ]
            )
        )
        for a, b in TRACKED_PAIRS:
            record[f"{a} ~ {b}"] = cosine(
                profiles.loc[a, columns].to_numpy(), profiles.loc[b, columns].to_numpy()
            )
        check.append(record)
    return pd.DataFrame(check).set_index("features")


def draw_figure(usable: pd.DataFrame) -> None:
    """Heat map of the trusted features, grouped by structure."""
    shown = pd.concat(
        [usable[(usable.broad == name) & (usable.trust == TRUSTED)] for name in ORDER]
    )
    figure, axis = plt.subplots(figsize=(9.6, 11.6))
    image = axis.imshow(
        shown[STRONG].to_numpy(), cmap="RdBu_r", vmin=-COLOR_LIMIT, vmax=COLOR_LIMIT, aspect="auto"
    )
    ticks = [name.replace(" EC", "\nEC") for name in STRONG]
    axis.set_xticks(range(len(STRONG)), ticks, fontsize=7.5)
    axis.xaxis.tick_top()
    axis.set_yticks(
        range(len(shown)), [feature_label(name) for name in shown.feature], fontsize=7.5
    )
    start = 0
    for name in ORDER:
        size = int((shown.broad == name).sum())
        axis.axhline(start - 0.5, color="black", lw=1.0)
        label = name.replace(": ", ":\n").replace(" (", "\n(").replace(", мембрана", ",\nмембрана")
        axis.text(
            len(STRONG) - 0.4,
            start + size / 2 - 0.5,
            label,
            fontsize=8.5,
            va="center",
            ha="left",
            fontweight="bold",
        )
        start += size
    for position in (1.5, 3.5, 5.5):
        axis.axvline(position, color="white", lw=2)
    bar = figure.colorbar(
        image, ax=axis, orientation="horizontal", pad=0.02, fraction=0.025, aspect=40
    )
    bar.set_label(
        "відхилення від контролю, у розкидах між реплікатами (шкала обрізана на ±8)", fontsize=8.5
    )
    figure.subplots_adjust(left=0.35, right=0.78, top=0.95, bottom=0.03)
    figure.savefig(OUT + "structures.png", dpi=140)
    plt.close(figure)


def feature_label(name: str) -> str:
    """A feature name with the object translated."""
    for english, ukrainian in OBJECT_LABELS.items():
        name = name.replace(english, ukrainian)
    return name


def grid(header: list[Any], body: list[list[Any]]) -> str:
    """An HTML table from a header and lines of ready cells."""
    head = "".join(f"<th>{html.escape(str(cell))}</th>" for cell in header)
    lines = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in line) + "</tr>" for line in body
    )
    return f"<table><tr>{head}</tr>{lines}</table>"


def number(value: float, digits: int = 2) -> str:
    """A number the way the page prints it: decimal comma, typographic minus."""
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def trust_grid(counts: pd.Series, notes: Notes) -> str:
    """How many features fall into each trust group and what to do with them."""
    hide = "не показувати"
    return grid(
        ["Група", "Ознак", "Що з ними робити"],
        [
            ["Не залежать від щільності", counts[TRUSTED], "<span>подавати як морфологію</span>"],
            [
                "Ідуть за кількістю клітин при тій самій обробці (p &lt; 0,01)",
                counts[DENSITY],
                "показувати з застереженням: частина зміни — щільність",
            ],
            [
                "Побудовані на фоні зображення",
                counts[NO_BACKGROUND],
                notes.text("trust_background", default=hide),
            ],
            [
                "Максимальна інтенсивність",
                counts[NO_CEILING],
                notes.text("trust_ceiling", default=hide),
            ],
            ["Технічні (положення в полі зору, кут осі)", counts[NO_TECHNICAL], hide],
        ],
    )


def page_grids(study: dict[str, Any]) -> dict[str, str]:
    """The computed tables of the page."""
    e, table, broad, check = html.escape, study["table"], study["broad"], study["check"]
    percent = study["percent"]
    top = [f"{c} {TOP_DOSE}" for c in COMPOUNDS]
    by_agreement = broad[f"agreement {TOP_DOSE}"].sort_values(ascending=False).index
    structure_rows = [
        [
            e(name),
            f"{int(broad.features[name])} / {int(broad.trusted[name])}",
            *[number(broad.loc[name, c], 1) for c in top],
            number(broad.loc[name, "agreement EC50"]),
            f"<b>{number(broad.loc[name, 'agreement EC90'])}</b>",
            number(broad.loc[name, "agreement EC90 min"]),
        ]
        for name in by_agreement
    ]
    percent_rows = [
        [e(label), *[f"{int(percent.loc[c, feature]):+d}".replace("-", "−") for c in STRONG]]
        for feature, label in PERCENT_LABELS.items()
    ]
    tracked = f"{TRACKED_PAIRS[0][0]} ~ {TRACKED_PAIRS[0][1]}"
    robust_rows = [
        [
            e(label),
            int(check.n[label]),
            *[number(check.loc[label, column]) for column in ROBUST_COLUMNS],
            number(check.loc[label, f"agreement {TOP_DOSE}"]),
            number(check.loc[label, tracked]),
        ]
        for label in check.index
    ]
    dense = table[table.trust == DENSITY].assign(strength=lambda t: t.within_condition_r.abs())
    dense_rows = [
        [
            e(row.feature),
            e(row.broad),
            number(row.within_condition_r),
            number(row.slope_untreated_like, 1),
            number(row.slope_treated, 1),
        ]
        for row in dense.nlargest(DENSE_SHOWN, "strength").itertuples()
    ]
    return {
        "structures": grid(STRUCTURE_HEADER, structure_rows),
        "percent": grid(["Ознака", *STRONG], percent_rows),
        "robust": grid(ROBUST_HEADER, robust_rows),
        "dense": grid(DENSE_HEADER, dense_rows),
    }


STRUCTURE_HEADER = [
    "Структура",
    "Ознак / незалежних від щільності",
    *COMPOUNDS,
    "Збіг на EC50",
    "Збіг на EC90",
    "Найгірша пара на EC90",
]
ROBUST_HEADER = [
    "Набір ознак",
    "Ознак",
    *ROBUST_COLUMNS,
    "Збіг сполук на EC90",
    "Cmpd 1 EC90 і Cmpd 2 EC50",
]
DENSE_HEADER = [
    "Ознака",
    "Структура",
    "Кореляція з кількістю клітин усередині умови",
    "Нахил у лунках без ефекту",
    "Нахил у решті лунок",
]


def note_values(study: dict[str, Any]) -> dict[str, Any]:
    """Everything the conclusions in the notes file may refer to."""
    table, broad, check, counts = study["table"], study["broad"], study["check"], study["counts"]
    agreement, percent = study["agreement"], study["percent"]
    all_label = check.index[0]
    return {
        "features": len(table),
        "counts": counts,
        "hidden": counts[NO_BACKGROUND] + counts[NO_TECHNICAL] + counts[NO_CEILING],
        "agreement_top": broad[f"agreement {TOP_DOSE}"].map(number),
        "same_sign": agreement["same_sign_in_both_halves"],
        "flagged": agreement["flagged"],
        "slope_correlation": number(agreement["slope_correlation_flagged"]),
        "percent": percent,
        "percent_abs": percent.abs(),
        "on_trusted": check.loc[SET_TRUSTED].map(number),
        "on_all": check.loc[all_label].map(number),
        "density_or_background": round(
            100 * (counts[DENSITY] + counts[NO_BACKGROUND]) / len(table)
        ),
        "freedom": study["freedom"],
    }


def closing_section(study: dict[str, Any], notes: Notes, values: dict[str, Any]) -> str:
    """The limitations of the study and where its script and tables are."""
    table = study["table"]
    return f"""<h2>Обмеження</h2>
<ul>
<li>Поділ на структури зроблено за каналом і типом вимірювання. Канал не дорівнює органелі: wv4
— це актин, Гольджі й мембрана разом, wv3 — ядерця й цитоплазматична РНК.</li>
<li>Тест на щільність має {study["freedom"]} ступенів свободи й поріг p &lt; 0,01; за ним серед
{len(table)} ознак випадково позначилась би приблизно одна.</li>
<li>Усередині умови лунки стоять поруч в одному рядку, тому «кількість клітин» тут частково
означає й положення в рядку.</li>
{notes.text("limit_saturation", default="", **values)}
<li>Яким ознакам довіряти біологічно, вирішують біологи; ця сторінка дає лише статистичну
частину відповіді.</li>
</ul>
<p>Скрипт: <code>research/structures.py</code>. Таблиці: <code>structures-features.csv</code>
(усі {len(table)} ознак із позначкою надійності), <code>structures-groups.csv</code>,
<code>structures-robustness.csv</code>, <code>structures-examples-percent.csv</code>.</p>"""


def render_page(study: dict[str, Any]) -> str:
    """The page: tracked method text and tables, conclusions from the notes file."""
    notes, values, grids = Notes("structures"), note_values(study), page_grids(study)
    table, counts, spread = study["table"], study["counts"], study["count_spread"]
    removed = table[table.broad == REMOVED]
    return f"""<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'>
<title>{PAGE_TITLE}</title>{CSS}</head><body>
{BACK_LINK}
<h1>{HEADING}</h1>
{notes.text("summary", **values)}
<p>Це зведення відповідає на третє питання основного завдання. Воно збирає чотири попередні
розбори (спільна відповідь, піперин проти Cmpd 1, перевірки розрізнення, сторінка по сполуках) і
додає те, чого в них не було: поділ ознак за надійністю.</p>
<h2>1. Яким ознакам довіряти</h2>
<p>Сполуки вбивають клітини, тому там, де ефект сильний, клітин мало. Частина ознак змінюється
вже через те, що клітини лежать рідше, і це не морфологія. Щоб відділити одне від іншого, ми
дивимось усередину умови: чотири лунки з тією самою сполукою і дозою мають різну кількість
клітин (розкид від {spread.min():.0f} до {spread.max():.0f} %). Якщо ознака в таких лунках іде
за кількістю клітин, вона залежить від щільності.</p>
{trust_grid(counts, notes)}
{notes.text("density_check", **values)}
<p>Найсильніше за кількістю клітин ідуть:</p>
{grids["dense"]}
<p class='low'>Вилучено: {html.escape(", ".join(removed.feature))}.</p>
<h2>2. Які структури змінюються і чи збігаються сполуки</h2>
<p>Ознаки згруповано за структурою. Сила — середньоквадратичне відхилення ознак структури від
контролю на EC90. Збіг — середній косинус між профілями чотирьох сполук у межах структури: 1
означає однаковий напрямок змін, 0 — жодного зв'язку.</p>
{grids["structures"]}
{notes.text("reading", **values)}
<img src='structures.png' alt='Ознаки, незалежні від щільності, згруповані за структурою'>
<p>На рисунку лише {counts[TRUSTED]} ознак, незалежних від щільності. Червоне — більше, ніж у
контролі, синє — менше.</p>
<p>Ті самі зміни у відсотках від контролю (EC50 і EC90):</p>
{grids["percent"]}
<h2>3. Де сполуки розходяться</h2>
{notes.text("divergence", **values)}
<h2>4. Чи тримаються висновки на надійних ознаках</h2>
{grids["robust"]}
{notes.text("robustness", **values)}
<h2>5. Висновок для слайда</h2>
{notes.text("slide", **values)}
{closing_section(study, notes, values)}
</body></html>"""


def log_checks(plate: Plate, study: dict[str, Any]) -> None:
    """Print the intermediate tables a reader may want to see in the terminal."""
    table, broad = study["table"], study["broad"]
    usable = table[table.broad != REMOVED]
    top = [f"{c} {TOP_DOSE}" for c in COMPOUNDS]
    logger.info("density check in two halves of the plate: %s", study["agreement"])
    logger.info("within-condition count CV, %%: %s", study["count_spread"].to_dict())
    agreement_columns = ["agreement EC50", "agreement EC90", "agreement EC90 min"]
    shown = ["features", "trusted", *top, *agreement_columns, "agreement EC90 trusted"]
    logger.info(broad[shown].round(2).to_string())
    logger.info(study["check"].round(2).T.to_string())
    logger.info(study["percent"].T.to_string())
    logger.info(table[table.broad == REMOVED].feature.tolist())
    logger.info(usable.groupby(["broad", "trust"]).size().unstack(fill_value=0).to_string())


def main() -> None:
    """Run the study and write its tables, figure and page."""
    configure_logging()
    plate = load_plate()
    table, agreement, link = feature_table(plate)
    table.round(4).to_csv(OUT + "structures-features.csv", index=False)
    usable = table[table.broad != REMOVED]
    broad = structure_groups(usable)
    broad.round(3).to_csv(OUT + "structures-groups.csv")
    check = robustness(plate, table)
    check.round(3).to_csv(OUT + "structures-robustness.csv")
    means = plate.values.groupby(plate.condition).mean()
    percent = (100 * (means[EXAMPLES] / means.loc["DMSO", EXAMPLES] - 1)).loc[STRONG].round(0)
    percent.to_csv(OUT + "structures-examples-percent.csv")
    counts_by_condition = plate.wells[COUNT].groupby(plate.condition)
    study = {
        "table": table,
        "agreement": agreement,
        "freedom": link["freedom"],
        "broad": broad,
        "check": check,
        "percent": percent,
        "counts": table.trust.value_counts(),
        "count_spread": (100 * counts_by_condition.std() / counts_by_condition.mean()).round(0),
    }
    log_checks(plate, study)
    draw_figure(usable)
    write_text("structures.html", render_page(study))
    logger.info("wrote %sstructures.html", OUT)


if __name__ == "__main__":
    main()
