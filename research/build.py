"""One-off: shared-axis split for 4T1 and a DNA-content proxy for compound X.

Writes runs/research/. Run from the repository root after ``make reproduce``:
    uv run python -m research.build
"""

import html
import logging
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from research.common import BACK_LINK, OUT, Notes, configure_logging, write_text  # noqa: E402

logger = logging.getLogger(__name__)

MAIN_RAW = "data/main-task/CP_4T1summary_by_well_raw_data_main_task.csv"
MAIN_PLATE_MAP = "data/raw/plate_map_main.csv"
FEATURE_SELECTION = "runs/enamine-4t1/warmup/latest/tables/feature_selection.csv"
BONUS_RAW = "data/bonus-task/CP_MDA_MB_231_summary_by_well_bonus_task.csv"
BONUS_PLATE_MAP = "data/raw/plate_map_bonus.csv"
LINCS_DIRECTIONS = (
    "runs/lincs-cpg0004-a549/moa_reference/latest/tables/moa-reference-directions.csv"
)
COUNT = "Nuclei Nuclei Count wv1"
CONTROL = "DMSO"
COMPOUNDS = ["Piperine", "Cmpd 1", "Cmpd 2", "Cmpd 3"]
DOSES = ["EC20", "EC50", "EC90"]
#: Doses whose profiles define the shared axis, and the pair whose residuals are compared.
STRONG_DOSES = ["EC50", "EC90"]
COLORS = dict(zip(COMPOUNDS, ["#2a78d6", "#e07b1a", "#2f9e5b", "#8a56c2"], strict=True))
#: Wells minus conditions on each plate: degrees of freedom of the pooled replicate spread.
MAIN_POOLED_FREEDOM = 52 - 13
BONUS_POOLED_FREEDOM = 20 - 4
STAINS = {"DNA": "ДНК", "ER": "ER", "RNA": "РНК", "AGP": "AGP", "Mito": "Мітохондрії"}
FAMILIES = {"intensity": "інтенсивність", "texture": "текстура", "morphometry": "форма"}
SHARED_COLOR = "#9aa3b0"
TOP_GROUPS, TOP_FEATURES = 12, 5
FRACTION_LABEL_OFFSET = 0.5
DPI = 140

BONUS_DOSES = ["Cmpd X EC20", "Cmpd X EC50", "Cmpd X EC80"]
TOP_BONUS_DOSE = BONUS_DOSES[-1]
CELL_AREA = "Cells Area wv5"
#: Measured and derived per-well quantities of the bonus plate: column and label.
PROXIES = [
    ("Nuclei Area wv1", "Площа ядра"),
    ("Nuclei Intensity wv1", "Середня інтенсивність ДНК"),
    ("dna_content", "Сумарна ДНК (площа × інтенсивність)"),
    (CELL_AREA, "Площа клітини"),
    ("nuclear_share", "Частка ядра в клітині"),
    ("rna_raw", "РНК-об'єктів на клітину"),
    ("rna_per_area", "РНК-об'єктів на одиницю площі"),
    ("agp_raw", "AGP-об'єктів на клітину"),
    ("agp_per_area", "AGP-об'єктів на одиницю площі"),
]
PLOTTED_PROXIES = 4
PROXY_Y_LIMITS = (-14, 22)
#: Observations shared with the LINCS reference: the proxy each one is read from.
OBSERVATION_PROXY = {
    "nuclear_area": "Площа ядра",
    "dna_intensity": "Середня інтенсивність ДНК",
    "dna_content": "Сумарна ДНК (площа × інтенсивність)",
    "cell_area": "Площа клітини",
}
OBSERVATION_LABELS = {**OBSERVATION_PROXY, "dna_content": "Сумарна ДНК"}
DERIVED_OBSERVATION = "dna_content"
#: |z| on the pooled replicate spread from which a proxy counts as changed.
CHANGED_Z = 3
CLASSES = list("ABCDE")
ARROWS = {"up": "↑", "down": "↓", "unchanged": "без змін", "mixed": "по-різному"}
CSS = (
    "<style>body{font:16px/1.55 -apple-system,'Segoe UI',sans-serif;max-width:980px;"
    "margin:2rem auto;padding:0 1.2rem;color:#1c2430}h2{margin-top:2.2rem;"
    "border-bottom:2px solid #d5dbe3;padding-bottom:.3rem}table{border-collapse:collapse;"
    "font-size:.9rem;margin:.8rem 0}th,td{border:1px solid #d5dbe3;padding:.3rem .6rem;"
    "text-align:right}th:first-child,td:first-child,.l{text-align:left}th{background:#eef2f6}"
    "img{max-width:100%}.note{background:#fff6dc;border-left:4px solid #d9a400;"
    "padding:.5rem .9rem}.key{background:#e8f3ea;border-left:4px solid #3c8a4e;"
    "padding:.5rem .9rem}.up{background:#fde3df}.dn{background:#dfeafc}.ok{background:#e3f2e5}"
    ".bad{background:#fde3df}.n{color:#8a93a0}</style>"
)

SUMMARY_HEADERS = {
    "condition": "Умова",
    "count_percent": "Клітин, % DMSO",
    "effect_rms": "Ефект (RMS)",
    "shared_rms": "Спільна вісь",
    "residual_rms": "Залишок",
    "shared_fraction": "Спільна частка",
}
SIMILARITY_NOTE = (
    "<p>Схожість залишку між двома дозами — косинус; 1 означало б той самий слід на обох дозах.</p>"
)
SPLIT_LIMITS = (
    "<p class='note'><b>Обмеження.</b> Спільна вісь — це опис, а не доведена «токсичність»:"
    " втрата клітин може бути і причиною, і наслідком змін морфології. Залишки різних"
    " сполук пораховані відносно різних осей, тому напряму між сполуками їх порівнювати не"
    " можна. Один планшет, 4 технічні повтори, умова = рядок.</p>"
)


def write_page(name: str, title: str, body: str) -> None:
    """Wrap a page body into the shared frame and write it."""
    escaped = html.escape(title)
    write_text(
        name,
        f"<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'><title>{escaped}</title>"
        f"{CSS}</head><body>{BACK_LINK}<h1>{escaped}</h1>{body}</body></html>",
    )


def html_table(frame: pd.DataFrame) -> str:
    """A frame as an HTML table: text escaped, numbers with two decimals."""
    head = "".join(f"<th>{html.escape(str(column))}</th>" for column in frame.columns)
    lines = "".join(
        "<tr>"
        + "".join(
            f"<td>{html.escape(value) if isinstance(value, str) else f'{value:.2f}'}</td>"
            for value in row
        )
        + "</tr>"
        for row in frame.itertuples(index=False)
    )
    return f"<table><tr>{head}</tr>{lines}</table>"


def cosine(first: np.ndarray, second: np.ndarray) -> float:
    """Cosine of the angle between two profiles."""
    return float(first @ second / np.linalg.norm(first) / np.linalg.norm(second))


@dataclass(frozen=True)
class MainPlate:
    """The 4T1 plate on the pooled-spread scale.

    Attributes:
        wells: raw per-well table with compound, dose and condition.
        selection: kept features with their stain, family and display group.
        features: names of the kept features, cell count excluded.
        values: per-well values of the features.
        control_mean: mean of the control wells per feature.
        pooled_sd: replicate spread per feature, pooled over all conditions.
        profiles: condition profiles, z against the control.
        count_percent: cell count of each condition, percent of the control.
    """

    wells: pd.DataFrame
    selection: pd.DataFrame
    features: list[str]
    values: pd.DataFrame
    control_mean: pd.Series
    pooled_sd: pd.Series
    profiles: pd.DataFrame
    count_percent: pd.Series


def load_main_plate() -> MainPlate:
    """Read the 4T1 wells and scale the warm-up's kept features by the pooled spread."""
    raw, plate_map = pd.read_csv(MAIN_RAW), pd.read_csv(MAIN_PLATE_MAP)
    raw["well_id"] = raw.Row + raw.Column.astype(str).str.zfill(2)
    wells = raw.merge(plate_map[["well_id", "compound_id", "dose", "condition_id"]], on="well_id")
    selection = pd.read_csv(FEATURE_SELECTION)
    selection = selection[selection.kept & (selection.feature != COUNT)].copy()
    selection["group"] = [
        f"{STAINS.get(stain, stain)}: {FAMILIES.get(family, 'інше')}"
        for stain, family in zip(selection.stain, selection.family, strict=True)
    ]
    features = list(selection.feature)
    values = wells[features].astype(float)
    means = values.groupby(wells.condition_id).mean()
    within = values - values.groupby(wells.condition_id).transform("mean")
    pooled_sd = np.sqrt((within**2).sum() / MAIN_POOLED_FREEDOM)
    count = wells.groupby("condition_id")[COUNT].mean()
    return MainPlate(
        wells=wells,
        selection=selection,
        features=features,
        values=values,
        control_mean=means.loc[CONTROL],
        pooled_sd=pooled_sd,
        profiles=(means - means.loc[CONTROL]) / pooled_sd,
        count_percent=100 * count / count[CONTROL],
    )


def shared_axis(profiles: pd.DataFrame, left_out: str) -> np.ndarray:
    """Mean unit direction of the strong-dose profiles of every compound but one."""
    # why: the axis of a compound is estimated from the other compounds only, so a
    # compound never shapes the axis it is projected on.
    names = [f"{other} {dose}" for other in COMPOUNDS if other != left_out for dose in STRONG_DOSES]
    others = profiles.loc[names].values
    axis = (others / np.linalg.norm(others, axis=1, keepdims=True)).mean(0)
    return axis / np.linalg.norm(axis)


def split_profiles(plate: MainPlate) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Split every condition profile into its part along the shared axis and the residual.

    Returns:
        One summary row per condition, and the residual profile of each condition.
    """
    rows, residuals = [], {}
    for compound in COMPOUNDS:
        axis = shared_axis(plate.profiles, compound)
        for dose in DOSES:
            name = f"{compound} {dose}"
            profile = plate.profiles.loc[name].values
            along = profile @ axis
            residual = profile - along * axis
            residuals[name] = pd.Series(residual, index=plate.features)
            rows.append(
                {
                    "condition": name,
                    "compound": compound,
                    "dose": dose,
                    "count_percent": plate.count_percent[name],
                    "effect_rms": np.sqrt((profile**2).mean()),
                    "shared_rms": abs(along) / np.sqrt(len(plate.features)),
                    "residual_rms": np.sqrt((residual**2).mean()),
                    "shared_fraction": along**2 / (profile**2).sum(),
                }
            )
    return pd.DataFrame(rows), residuals


def group_residuals(selection: pd.DataFrame, residuals: dict[str, pd.Series]) -> pd.DataFrame:
    """Median residual per feature group, largest groups first."""
    group_of = selection.set_index("feature").group
    groups = pd.DataFrame(
        {name: residual.groupby(group_of).median() for name, residual in residuals.items()}
    )
    return groups.loc[groups.abs().max(axis=1).sort_values(ascending=False).index]


def draw_energy(axes: Axes, summary: pd.DataFrame) -> None:
    """Stacked bars: profile energy along the shared axis and in the residual."""
    position = np.arange(len(summary))
    shared_energy = summary.shared_rms**2
    axes.bar(position, shared_energy, color=SHARED_COLOR, label="спільна вісь")
    axes.bar(
        position,
        summary.residual_rms**2,
        bottom=shared_energy,
        color=[COLORS[compound] for compound in summary.compound],
        label="власний залишок",
    )
    axes.set_xticks(position)
    ticks = [
        dose + (f"\n{compound}" if dose == DOSES[1] else "")
        for compound, dose in zip(summary.compound, summary.dose, strict=True)
    ]
    axes.set_xticklabels(ticks, fontsize=8)
    axes.set_ylabel("енергія профілю (середній z²)")
    axes.set_title("Скільки профілю — спільна відповідь", fontsize=11)
    for index, row in summary.iterrows():
        height = row.effect_rms**2 + FRACTION_LABEL_OFFSET
        axes.text(index, height, f"{row.shared_fraction:.0%}", ha="center", fontsize=8)
    handles = [
        Patch(color=SHARED_COLOR, label="спільна вісь"),
        Patch(facecolor="w", edgecolor="#555", label="власний залишок (колір сполуки)"),
    ]
    axes.legend(handles=handles, frameon=False, fontsize=9, loc="upper left")
    axes.text(
        0.02,
        0.80,
        "над стовпцем — спільна частка",
        transform=axes.transAxes,
        fontsize=8,
        color="#555",
    )


def draw_count_relation(axes: Axes, summary: pd.DataFrame, title: str) -> None:
    """Size along the shared axis against the cell count, one line per compound."""
    for compound in COMPOUNDS:
        own = summary[summary.compound == compound]
        color = COLORS[compound]
        axes.plot(own.count_percent, own.shared_rms, "-o", color=color, label=compound)
        for row in own.itertuples():
            axes.annotate(
                row.dose,
                (row.count_percent, row.shared_rms),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7,
                color=color,
            )
    axes.invert_xaxis()
    axes.set_xlabel("клітин, % від DMSO")
    axes.set_ylabel("величина по спільній осі (RMS)")
    axes.set_title(title, fontsize=11)
    axes.legend(frameon=False, fontsize=9)


def draw_group_residuals(axes: Axes, groups: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Heatmap of the residual by feature group, conditions in plate order."""
    shown = groups.head(TOP_GROUPS)
    limit = np.abs(shown.values).max()
    image = axes.imshow(shown.values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    axes.set_yticks(range(len(shown)))
    axes.set_yticklabels(shown.index, fontsize=8)
    axes.set_xticks(np.arange(len(summary)))
    axes.set_xticklabels([dose.replace("EC", "") for dose in summary.dose], fontsize=8)
    for index, compound in enumerate(COMPOUNDS):
        middle = 1 + len(DOSES) * index
        axes.text(middle, -0.9, compound, ha="center", fontsize=9, color=COLORS[compound])
        axes.axvline(middle + 1.5, color="w", lw=2)
    axes.set_title("Власний залишок за групами ознак (медіана z)", fontsize=11, pad=18)
    axes.figure.colorbar(image, ax=axes, fraction=0.04)


def draw_split(summary: pd.DataFrame, groups: pd.DataFrame, count_title: str) -> None:
    """The three-panel figure of the shared-axis split."""
    figure, panels = plt.subplots(
        1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.25, 1, 1.35]}
    )
    draw_energy(panels[0], summary)
    draw_count_relation(panels[1], summary, count_title)
    draw_group_residuals(panels[2], groups, summary)
    figure.tight_layout()
    figure.savefig(OUT + "shared-residual.png", dpi=DPI)
    plt.close(figure)


def split_statistics(
    plate: MainPlate, summary: pd.DataFrame, residuals: dict[str, pd.Series]
) -> dict[str, object]:
    """The numbers the page's conclusions quote, by the names used in the notes."""
    well_z = (plate.values - plate.control_mean) / plate.pooled_sd
    left, singular, _ = np.linalg.svd(well_z - well_z.mean(), full_matrices=False)
    strong = summary[summary.dose != DOSES[0]]
    treated = list(summary.condition)
    likeness = {
        first: {
            second: cosine(plate.profiles.loc[first].values, plate.profiles.loc[second].values)
            for second in treated
        }
        for first in treated
    }
    first_dose, second_dose = STRONG_DOSES
    return {
        "shared_min": strong.shared_fraction.min(),
        "shared_max": strong.shared_fraction.max(),
        "axis_count_correlation": np.corrcoef(summary.shared_rms, np.log(summary.count_percent))[
            0, 1
        ],
        "first_component_share": singular[0] ** 2 / (singular**2).sum(),
        "first_component_count_correlation": np.corrcoef(left[:, 0], np.log(plate.wells[COUNT]))[
            0, 1
        ],
        "count": plate.count_percent,
        "cosine": pd.DataFrame(likeness),
        "same_residual": {
            compound: cosine(
                residuals[f"{compound} {first_dose}"], residuals[f"{compound} {second_dose}"]
            )
            for compound in COMPOUNDS
        },
    }


def residual_rows(residuals: dict[str, pd.Series], same_residual: dict[str, float]) -> str:
    """Table rows: the largest residual features of each compound at the top dose."""
    rows = ""
    for compound in COMPOUNDS:
        residual = residuals[f"{compound} {DOSES[-1]}"]
        largest = residual.reindex(residual.abs().sort_values(ascending=False).index)
        listed = "; ".join(
            f"{html.escape(name)} ({value:+.1f})"
            for name, value in largest.head(TOP_FEATURES).items()
        )
        rows += (
            f"<tr><td>{compound}</td><td class='l'>{listed}</td>"
            f"<td>{same_residual[compound]:+.2f}</td></tr>"
        )
    return rows


def render_split_page(
    plate: MainPlate,
    summary: pd.DataFrame,
    residuals: dict[str, pd.Series],
    statistics: dict[str, object],
    notes: Notes,
) -> str:
    """Body of the shared-axis page: conclusions from the notes around the computed tables."""
    shown = summary[list(SUMMARY_HEADERS)].rename(columns=SUMMARY_HEADERS)
    return f"""
{notes.text("summary", **statistics)}
<h2>Що зроблено</h2>
<p>Профіль кожної умови ({len(plate.features)} ознак, z відносно DMSO з розкидом, об'єднаним по
реплікатах усіх умов) розкладено на дві частини: проєкцію на спільну вісь і залишок. Спільна
вісь для кожної сполуки оцінена <b>лише з трьох інших</b> сполук (середній напрям їхніх
профілів на EC50 і EC90), тож сполука не впливає на власну вісь.</p>
<img src='shared-residual.png'
alt='Спільна частка, зв’язок із кількістю клітин, залишок за групами'>
{html_table(shown)}
<h2>Власний слід на EC90</h2>
<table><tr><th>Сполука</th><th class='l'>П'ять найбільших залишкових ознак (z)</th>
<th>Схожість залишку EC50 і EC90</th></tr>{
        residual_rows(residuals, statistics["same_residual"])
    }</table>
{notes.text("residual_similarity", default=SIMILARITY_NOTE)}
<h2>Що з цього випливає</h2>
{notes.text("conclusions", **statistics)}
{notes.text("limits", default=SPLIT_LIMITS)}
<p>Файли: <a href='shared-residual.csv'>shared-residual.csv</a> ·
<a href='residual-by-group.csv'>residual-by-group.csv</a> ·
<a href='residual-by-feature.csv'>residual-by-feature.csv</a></p>"""


def study_shared_axis() -> None:
    """4T1: tables, figure and page of the shared-axis split."""
    notes = Notes("common-axis")
    plate = load_main_plate()
    summary, residuals = split_profiles(plate)
    summary.round(3).to_csv(OUT + "shared-residual.csv", index=False)
    groups = group_residuals(plate.selection, residuals)
    groups.round(2).to_csv(OUT + "residual-by-group.csv")
    pd.DataFrame(residuals).round(2).to_csv(OUT + "residual-by-feature.csv")
    draw_split(
        summary, groups, notes.text("count_panel_title", default="Спільна вісь і кількість клітин")
    )
    statistics = split_statistics(plate, summary, residuals)
    write_page(
        "common-axis.html",
        "4T1: спільна відповідь і власний слід кожної сполуки",
        render_split_page(plate, summary, residuals, statistics, notes),
    )
    logger.info("%s", summary.round(2).to_string())


def load_bonus_plate() -> pd.DataFrame:
    """Bonus wells with their condition and the derived per-well quantities."""
    raw, plate_map = pd.read_csv(BONUS_RAW), pd.read_csv(BONUS_PLATE_MAP)
    raw["well_id"] = raw.Row + raw.Column.astype(str).str.zfill(2)
    wells = raw.merge(plate_map[["well_id", "condition_id"]], on="well_id")
    # why: area times mean intensity stands in for the DNA content of a nucleus, which the
    # plate does not measure directly.
    wells["dna_content"] = wells["Nuclei Area wv1"] * wells["Nuclei Intensity wv1"]
    wells["nuclear_share"] = wells["Nuclei Area wv1"] / wells[CELL_AREA]
    wells["rna_raw"] = wells["Organelles 1 Org per Cell wv3"]
    wells["agp_raw"] = wells["Organelles Org per Cell wv4"]
    wells["rna_per_area"] = wells.rna_raw / wells[CELL_AREA]
    wells["agp_per_area"] = wells.agp_raw / wells[CELL_AREA]
    return wells


def percent_of_control(values: pd.Series | float, control_mean: float) -> pd.Series | float:
    """Percent change against the control mean."""
    return 100 * (values / control_mean - 1)


def proxy_table(wells: pd.DataFrame) -> pd.DataFrame:
    """Every proxy at every dose: percent change with the well range, and pooled z."""
    columns = [column for column, _ in PROXIES]
    control = wells[wells.condition_id == CONTROL]
    within = wells[columns] - wells.groupby("condition_id")[columns].transform("mean")
    pooled_sd = np.sqrt((within**2).sum() / BONUS_POOLED_FREEDOM)
    rows = []
    for column, label in PROXIES:
        base = control[column].mean()
        row = {"Ознака": label}
        for dose in BONUS_DOSES:
            treated = wells[wells.condition_id == dose][column]
            low, high = (percent_of_control(edge, base) for edge in (treated.min(), treated.max()))
            mean = percent_of_control(treated.mean(), base)
            row[dose.replace("Cmpd X ", "")] = f"{mean:+.1f} % ({low:+.0f}…{high:+.0f})"
            row["z_" + dose] = (treated.mean() - control[column].mean()) / pooled_sd[column]
        low, high = (
            percent_of_control(edge, base)
            for edge in (control[column].min(), control[column].max())
        )
        row["Розкид DMSO"] = f"{low:+.0f}…{high:+.0f} %"
        rows.append(row)
    return pd.DataFrame(rows)


def draw_proxies(wells: pd.DataFrame) -> None:
    """Per-well values of the first proxies, control and the three doses side by side."""
    conditions = [CONTROL, *BONUS_DOSES]
    figure, panels = plt.subplots(1, PLOTTED_PROXIES, figsize=(15, 4))
    for axes, (column, label) in zip(panels, PROXIES[:PLOTTED_PROXIES], strict=True):
        base = wells[wells.condition_id == CONTROL][column].mean()
        for index, condition in enumerate(conditions):
            values = percent_of_control(wells[wells.condition_id == condition][column], base)
            jitter = np.full(len(values), index) + np.linspace(-0.15, 0.15, len(values))
            color = "#7b8494" if index == 0 else "#c2452d"
            axes.scatter(jitter, values, color=color, s=28, zorder=3)
            axes.hlines(values.mean(), index - 0.28, index + 0.28, color="k", lw=1.5)
        axes.axhline(0, color="#b8bfca", lw=0.8)
        axes.set_xticks(range(len(conditions)))
        axes.set_xticklabels([condition.replace("Cmpd X ", "") for condition in conditions])
        axes.set_title(label, fontsize=10)
        axes.set_ylabel("% від середнього DMSO")
        axes.set_ylim(*PROXY_Y_LIMITS)
    figure.tight_layout()
    figure.savefig(OUT + "bonus-dna-proxy.png", dpi=DPI)
    plt.close(figure)


def direction(z_value: float) -> str:
    """Direction of a change from its pooled z."""
    if z_value >= CHANGED_Z:
        return "up"
    return "down" if z_value <= -CHANGED_Z else "unchanged"


def observed_directions(proxies: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Direction of every shared observation at every dose of compound X."""
    by_label = proxies.set_index("Ознака")
    return {
        dose: {
            observation: direction(by_label["z_" + dose][label])
            for observation, label in OBSERVATION_PROXY.items()
        }
        for dose in BONUS_DOSES
    }


def agreement(reference: str, observed: str) -> int:
    """+1 when the class direction matches the observed one, -1 when opposite, else 0."""
    if reference == observed:
        return 1
    return -1 if {reference, observed} == {"up", "down"} else 0


def class_scores(
    reference: pd.DataFrame, observed: dict[str, str], drop: tuple[str, ...] = ()
) -> dict[str, int]:
    """Sum of agreements over the observations, per mechanism class."""
    return {
        class_id: sum(
            agreement(row.direction, observed[row.observation])
            for row in rows.itertuples()
            if row.observation not in drop
        )
        for class_id, rows in reference.groupby("class_id")
    }


def evidence_table(
    reference: pd.DataFrame,
    observed: dict[str, str],
    scores: dict[str, int],
    scores_without_derived: dict[str, int],
) -> str:
    """Reference direction of each class per observation, coloured by agreement."""
    marks = {1: "ok", -1: "bad", 0: "n"}
    total = len(OBSERVATION_LABELS)
    head = "".join(f"<th>{label}</th>" for label in OBSERVATION_LABELS.values())
    own = "".join(f"<td><b>{ARROWS[observed[key]]}</b></td>" for key in OBSERVATION_LABELS)
    table = (
        f"<table><tr><th>Клас</th>{head}<th>Збігів на EC80</th><th>Без сумарної ДНК</th></tr>"
        f"<tr><td><b>Cmpd X, EC80</b></td>{own}<td></td><td></td></tr>"
    )
    for class_id, rows in reference.groupby("class_id"):
        rows = rows.set_index("observation")
        table += f"<tr><td class='l'>{class_id}. {html.escape(rows.class_label.iloc[0])}</td>"
        for key in OBSERVATION_LABELS:
            row = rows.loc[key]
            mark = marks[agreement(row.direction, observed[key])]
            table += (
                f"<td class='{mark}'>{ARROWS[row.direction]} <span class='n'>"
                f"(↑{row.share_up:.0%} ↓{row.share_down:.0%})</span></td>"
            )
        table += (
            f"<td><b>{scores[class_id]}</b> із {total}</td>"
            f"<td>{scores_without_derived[class_id]} із {total - 1}</td></tr>"
        )
    return table + "</table>"


def render_bonus_page(proxies: pd.DataFrame, evidence: str, notes: Notes) -> str:
    """Body of the DNA-proxy page: conclusions from the notes around the computed tables."""
    shown = proxies[["Ознака", "EC20", "EC50", "EC80", "Розкид DMSO"]]
    dna_content = proxies.set_index("Ознака").loc[OBSERVATION_PROXY[DERIVED_OBSERVATION]]
    summary = notes.text(
        "summary",
        dna_content_top_dose=dna_content["EC80"],
        dna_content_control=dna_content["Розкид DMSO"],
    )
    range_default = "<p>У дужках — найменша і найбільша лунка.</p>"
    return f"""
{summary}
<h2>Виміряне по лунках</h2>
<img src='bonus-dna-proxy.png'
alt='Площа ядра, інтенсивність ДНК, сумарна ДНК, площа клітини по лунках'>
<p>Кожна точка — лунка (11 DMSO, по 3 на дозу), риска — середнє.</p>
{html_table(shown)}
{notes.text("well_range", default=range_default)}
<h2>Звірка з референсом LINCS (A549)</h2>
<p>Чотири ознаки, які є і в наших даних, і в референсі. У клітинці — типовий напрям класу і
частка сполук класу зі зростанням і зменшенням. Зелене — збіг з Cmpd X на EC80, червоне —
протилежний напрям. Збіг +1, протилежний напрям −1, інше 0.</p>
{evidence}
<h2>Що з цього випливає</h2>
{notes.text("conclusions")}
<p class='note'><b>Обмеження.</b> Добуток середньої площі на середню інтенсивність по лунці —
оцінка, а не виміряний вміст ДНК чи плоїдність: розподілу по клітинах немає, багатоядерність
не видно. Референс знято на іншій лінії (A549) і в іншій програмі аналізу; чотири ознаки
взаємозалежні, тож «збіги» — не чотири незалежні докази. Форма ядра, найважливіша для A і D,
у бонусних даних відсутня. Оцінка — сумісність, а не ймовірність класу.</p>
<p>Файли: <a href='bonus-proxies.csv'>bonus-proxies.csv</a> ·
<a href='bonus-class-agreement.csv'>bonus-class-agreement.csv</a> ·
<a href='/files/lincs-cpg0004-a549/moa_reference/latest/tables/moa-reference-directions.csv'>напрями
LINCS</a></p>"""


def study_dna_proxy() -> None:
    """Bonus: tables, figure and page of the DNA-content proxy and the class agreement."""
    wells = load_bonus_plate()
    proxies = proxy_table(wells)
    proxies.to_csv(OUT + "bonus-proxies.csv", index=False)
    draw_proxies(wells)
    observed = observed_directions(proxies)
    reference = pd.read_csv(LINCS_DIRECTIONS)
    reference = reference[
        reference.class_id.isin(CLASSES) & reference.observation.isin(OBSERVATION_PROXY)
    ]
    scores = {dose: class_scores(reference, observed[dose]) for dose in BONUS_DOSES}
    without_derived = class_scores(reference, observed[TOP_BONUS_DOSE], drop=(DERIVED_OBSERVATION,))
    pd.DataFrame(scores).T.to_csv(OUT + "bonus-class-agreement.csv")
    evidence = evidence_table(
        reference, observed[TOP_BONUS_DOSE], scores[TOP_BONUS_DOSE], without_derived
    )
    write_page(
        "bonus-dna-proxy.html",
        "Бонус: сумарна ДНК у ядрі та перерахунок класів для Cmpd X",
        render_bonus_page(proxies, evidence, Notes("bonus-dna-proxy")),
    )
    logger.info("observed %s, scores %s, without derived %s", observed, scores, without_derived)


def main() -> None:
    """Run both studies."""
    configure_logging()
    study_shared_axis()
    study_dna_proxy()


if __name__ == "__main__":
    main()
