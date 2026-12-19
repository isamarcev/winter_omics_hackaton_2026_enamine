"""One-off: how much of the bonus class ranking survives an honest noise check.

Run from the repository root:  uv run python -m research.bonus_validation
Writes runs/research/bonus-validation*.{csv,png,html}.

The bonus plate has 11 DMSO wells, so three of them can pose as a "condition" while the other
eight serve as the control. Whatever such a fake condition shows is noise by construction.
"""

import html
import itertools
import logging
from dataclasses import dataclass
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

from cellpainting.bonus.moa_evidence import (  # noqa: E402
    EvidenceBook,
    evidence_matrix,
    load_evidence_book,
    rank_classes,
)
from research.common import BACK_LINK, OUT, Notes, configure_logging, write_text  # noqa: E402

logger = logging.getLogger(__name__)

RUN = "runs/enamine-mdamb231/moa/latest/tables/"
RAW = "data/bonus-task/CP_MDA_MB_231_summary_by_well_bonus_task.csv"
PLATE_MAP = "data/raw/plate_map_bonus.csv"
LINCS = "runs/lincs-cpg0004-a549/moa_reference/latest/tables/moa-reference-compounds.csv"
EVIDENCE = "configs/moa_classes.yaml"
DOSES = ["Cmpd X EC20", "Cmpd X EC50", "Cmpd X EC80"]
TOP_DOSE = DOSES[-1]
# why: the pipeline keeps these two out of the profile as copies of the cell count.
DROPPED = ["Cells Cell Count wv5", "Organelles Cells with Org wv4"]
COUNT = "Nuclei Nuclei Count wv1"
OBJECTS = ("Nuclei", "Cells", "Organelles")
FAKE_SIZE = 3  # wells per dose, so a fake condition is three control wells
CONTROL_SUBSET = 8  # control wells left when three pose as a condition
QUANTILE = 0.95
CONFIG_TOLERANCE = 0.01  # the config keeps two decimals of the computed thresholds
PIPELINE_RULE = "фіксований поріг 1,0 (до 19.12)"
HONEST_RULE = "чесний поріг по кожному спостереженню"
FIXED_RULES = (("поріг 2,0", 2.0), ("поріг 3,0", 3.0))
SWEEP = (0.5, 4.01, 0.1)
SWEEP_STEP = 0.1
LINCS_LIMIT = 2.0  # |z| from which a reference compound counts as changed
NEAR_FULL_MATCH = 3
#: Quantities present both on the bonus plate and in the reference: reference column to label.
SHARED = {
    "nuclear_area": "Площа ядра",
    "dna_intensity": "Середня інтенсивність ДНК",
    "dna_content": "Сумарна ДНК (площа × інтенсивність)",
    "cell_area": "Площа клітини",
}
SHARED_SHORT = {
    "nuclear_area": "площа ядра",
    "dna_intensity": "інтенсивність ДНК",
    "dna_content": "сумарна ДНК",
    "cell_area": "площа клітини",
}
SHARED_LONG = {**SHARED_SHORT, "dna_intensity": "середня інтенсивність ДНК"}
ARROWS = {1: "↑", -1: "↓", 0: "без змін"}
CONTROL_ROWS = ("H", "L")
SHORTLIST_COLORS = ("#3b7dd8", "#e07b1a", "#2f9e5b", "#9aa3b0", "#c9ced6")
DOSE_COLORS = dict(zip(DOSES, ("#b9d2f2", "#6fa3e6", "#1f5fbf"), strict=True))
COUNT_COLOR_LIMIT = 26
COUNT_DARK_CELL = 18
SCORE_AXIS = (-0.1, 2.15)
CSS = (
    "<style>body{font:16px/1.55 -apple-system,'Segoe UI',sans-serif;max-width:1020px;"
    "margin:2rem auto;padding:0 1.2rem;color:#1c2430}h2{margin-top:2.2rem;"
    "border-bottom:2px solid #d5dbe3;padding-bottom:.3rem}table{border-collapse:collapse;"
    "font-size:.88rem;margin:.8rem 0}th,td{border:1px solid #d5dbe3;padding:.3rem .55rem;"
    "text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eef2f6}"
    "img{max-width:100%}.note{background:#fff6dc;border-left:4px solid #d9a400;"
    "padding:.5rem .9rem}.key{background:#e8f3ea;border-left:4px solid #3c8a4e;"
    "padding:.6rem 1rem}.low{color:#8a93a0}.hit{background:#e8f3ea;font-weight:600}</style>"
)
TITLE = "Бонус: чесний поріг шуму і стійкість ранжування класів"
PAGE_TAIL = """<p class='note'><b>Обмеження.</b> Три лунки на дозу, один планшет, 19 ознак.
Фальшиві умови з 11 лунок не незалежні одна від одної (лунки повторюються), тому пороги —
оцінка, а не точна межа.
Референс LINCS знято на іншій лінії (A549, не MDA-MB-231) й іншим набором ознак; клас сполуки
там — анотація з бази, одна сполука може мати кілька механізмів. Бали класів — облік очікувань,
записаних людьми, а не ймовірності.</p>
<p>Файли: <a href='bonus-validation-noise.csv'>шум по спостереженнях</a> ·
<a href='bonus-validation-quantities.csv'>величини у відсотках</a> ·
<a href='bonus-validation-ranking.csv'>бали за різних порогів</a> ·
<a href='bonus-validation-position.csv'>положення на планшеті</a> ·
<a href='bonus-validation-lincs.csv'>збіг із LINCS по класах</a> ·
скрипт <code>research/bonus_validation.py</code></p>"""


@dataclass(frozen=True)
class Plate:
    """The bonus plate and the evidence book it is read with.

    Attributes:
        wells: raw per-well values with the plate map, indexed by well.
        features: measured features the pipeline keeps.
        controls: DMSO wells.
        book: observations, classes and the pipeline's threshold.
        labels: observation id to its label.
        members: observation id to the features that measure it.
        measured: observations with at least one feature on this plate.
    """

    wells: pd.DataFrame
    features: list[str]
    controls: list[str]
    book: EvidenceBook
    labels: dict[str, str]
    members: dict[str, list[str]]
    measured: list[str]

    def wells_of(self, condition: str) -> list[str]:
        """Wells of one condition."""
        return list(self.wells.index[self.wells.condition_id == condition])


def load_plate() -> Plate:
    """Read the bonus plate, its plate map and the evidence book."""
    book = load_evidence_book(EVIDENCE)
    raw, plate = pd.read_csv(RAW), pd.read_csv(PLATE_MAP)
    raw = raw.assign(well_id=raw.Row + raw.Column.astype(str).str.zfill(2))
    wells = raw.merge(plate[["well_id", "row", "column", "condition_id"]], on="well_id")
    wells = wells.set_index("well_id")
    features = [c for c in wells.columns if c.split()[0] in OBJECTS and c not in DROPPED]
    members = {o.id: o.matches(features) for o in book.observations}
    return Plate(
        wells=wells,
        features=features,
        controls=list(wells.index[wells.condition_id == "DMSO"]),
        book=book,
        labels={o.id: o.label for o in book.observations},
        members=members,
        measured=[key for key, value in members.items() if value],
    )


def observation_z(plate: Plate, condition_wells: list[str], control_wells: list[str]) -> pd.Series:
    """Median z of each observation, as the pipeline computes it, for any choice of wells."""
    reference = plate.wells.loc[control_wells, plate.features]
    z = (plate.wells.loc[condition_wells, plate.features] - reference.mean()) / reference.std(
        ddof=0
    )
    profile = z.median()
    return pd.Series({key: float(profile[plate.members[key]].median()) for key in plate.measured})


def class_scores(plate: Plate, z: pd.Series, thresholds: float | pd.Series) -> pd.Series:
    """Class scores from observation z-values under one threshold or one per observation."""
    if isinstance(thresholds, pd.Series):
        limit = thresholds
    else:
        limit = pd.Series(thresholds, index=z.index)
    state = np.where(z.abs() < limit, "unchanged", np.where(z > 0, "up", "down"))
    table = pd.DataFrame({"observation": z.index, "state": state})
    missing = [key for key in plate.members if key not in plate.measured]
    table = pd.concat([table, pd.DataFrame({"observation": missing, "state": "unavailable"})])
    return rank_classes(evidence_matrix(table, plate.book)).set_index("class_id").score


def real_profiles(plate: Plate) -> pd.DataFrame:
    """Observation z of the three doses, checked against the pipeline's own table.

    Raises:
        ValueError: the recomputed values differ from ``moa-observations.csv``.
    """
    real = pd.DataFrame(
        {name: observation_z(plate, plate.wells_of(name), plate.controls) for name in DOSES}
    ).T
    pipeline = pd.read_csv(RUN + "moa-observations.csv").pivot(
        index="condition_id", columns="observation", values="median_z"
    )
    if not np.allclose(real, pipeline.loc[DOSES, plate.measured], atol=1e-6):
        raise ValueError("does not reproduce moa-observations.csv")
    return real


def fake_conditions(plate: Plate) -> pd.DataFrame:
    """Every trio of control wells posing as a condition against the remaining controls."""
    fake = []
    for trio in itertools.combinations(plate.controls, FAKE_SIZE):
        rest = [well for well in plate.controls if well not in trio]
        z = observation_z(plate, list(trio), rest)
        scores = class_scores(plate, z, plate.book.threshold)
        fake.append({**z.to_dict(), **{f"score_{k}": v for k, v in scores.items()}})
    return pd.DataFrame(fake)


def noise_table(plate: Plate, fake: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    """Per observation: how often noise crosses the pipeline threshold, and an honest one."""
    measured = plate.measured
    noise = pd.DataFrame(
        {
            "label": pd.Series(plate.labels)[measured],
            "features": pd.Series({k: len(v) for k, v in plate.members.items()})[measured],
            "false_positive_share": (fake[measured].abs() >= plate.book.threshold).mean(),
            "honest_threshold": fake[measured].abs().quantile(QUANTILE),
        }
    )
    configured = {o.id: o.threshold for o in plate.book.observations}
    noise["config_threshold"] = pd.Series(configured)[measured].astype(float)
    for name in DOSES:
        noise[name] = real.loc[name]
    return noise


def check_config(noise: pd.DataFrame) -> None:
    """Warn when a threshold written in the class config no longer matches the controls."""
    gap = (noise.config_threshold - noise.honest_threshold).abs()
    stale = noise[gap.isna() | (gap > CONFIG_TOLERANCE)]
    for key, row in stale.iterrows():
        logger.warning(
            "%s: threshold %s in %s, computed %.2f; update the config",
            key,
            row.config_threshold,
            EVIDENCE,
            row.honest_threshold,
        )
    if stale.empty:
        logger.info("the thresholds in %s match the controls", EVIDENCE)


def ranking_table(plate: Plate, real: pd.DataFrame, honest: pd.Series) -> pd.DataFrame:
    """Class scores of every dose under each threshold rule."""
    rules = ((PIPELINE_RULE, plate.book.threshold), (HONEST_RULE, honest), *FIXED_RULES)
    ranking = [
        {"condition_id": name, "rule": rule, **class_scores(plate, real.loc[name], limit).to_dict()}
        for name in DOSES
        for rule, limit in rules
    ]
    return pd.DataFrame(ranking)


def threshold_sweep(plate: Plate, real: pd.DataFrame) -> pd.DataFrame:
    """Class scores at the top dose for a range of single thresholds."""
    return pd.DataFrame(
        [
            {"threshold": t, **class_scores(plate, real.loc[TOP_DOSE], t).to_dict()}
            for t in np.arange(*SWEEP)
        ]
    )


def control_stability(plate: Plate, honest: pd.Series) -> pd.DataFrame:
    """Leading class of every dose for every choice of eight control wells."""
    stability = []
    for eight in itertools.combinations(plate.controls, CONTROL_SUBSET):
        for name in DOSES:
            z = observation_z(plate, plate.wells_of(name), list(eight))
            result = class_scores(plate, z, honest)
            top = result[result == result.max()].index
            stability.append({"condition_id": name, "leader": "/".join(sorted(top))})
    return pd.DataFrame(stability)


def quantity_rules() -> dict[str, Any]:
    """The quantities a biologist reads, each as a rule over a frame of wells."""

    def rna_signal(frame: pd.DataFrame) -> pd.Series:
        return (frame["Organelles 1 Intensity wv3"] + frame["Organelles 2 Intensity wv3"]) / 2

    return {
        "Кількість клітин": lambda f: f[COUNT],
        "Площа ядра": lambda f: f["Nuclei Area wv1"],
        "Середня інтенсивність ДНК": lambda f: f["Nuclei Intensity wv1"],
        "Сумарна ДНК (площа × інтенсивність)": lambda f: (
            f["Nuclei Area wv1"] * f["Nuclei Intensity wv1"]
        ),
        "Площа клітини": lambda f: f["Cells Area wv5"],
        "РНК-сигнал (інтенсивність)": rna_signal,
    }


def percent(plate: Plate, condition_wells: list[str], control_wells: list[str]) -> dict[str, float]:
    """Percent change of each quantity: mean of the condition against mean of the control."""
    frame = plate.wells
    return {
        label: 100
        * (rule(frame.loc[condition_wells]).mean() / rule(frame.loc[control_wells]).mean() - 1)
        for label, rule in quantity_rules().items()
    }


def position_table(plate: Plate) -> pd.DataFrame:
    """Each dose against all controls, controls of its column and controls of its rows."""
    wells, controls = plate.wells, plate.controls
    position = []
    for name in DOSES:
        own = plate.wells_of(name)
        column = int(wells.loc[own, "column"].iloc[0])
        same_column = [w for w in controls if wells.column[w] == column]
        same_rows = [w for w in controls if wells.row[w] in set(wells.row[own])]
        references = (
            (f"усі {len(controls)} DMSO", controls),
            (f"DMSO тієї самої колонки ({len(same_column)} лунки)", same_column),
            (f"DMSO тих самих рядків ({len(same_rows)} лунки)", same_rows),
        )
        for kind, reference in references:
            position.append(
                {"condition_id": name, "control": kind, **percent(plate, own, reference)}
            )
    return pd.DataFrame(position)


def quantities_table(plate: Plate) -> pd.DataFrame:
    """The fake conditions again, in percent, next to the real doses."""
    controls = plate.controls
    fake_percent = pd.DataFrame(
        [
            percent(plate, list(trio), [w for w in controls if w not in trio])
            for trio in itertools.combinations(controls, FAKE_SIZE)
        ]
    )
    quantities = pd.DataFrame({"noise_threshold_percent": fake_percent.abs().quantile(QUANTILE)})
    for name in DOSES:
        quantities[name] = pd.Series(percent(plate, plate.wells_of(name), controls))
        quantities[name + " beyond"] = quantities[name].abs() > quantities.noise_threshold_percent
    return quantities


def observed_pattern(quantities: pd.DataFrame) -> dict[str, int]:
    """Direction of each shared quantity at the top dose: +1, -1, or 0 when inside the noise."""
    return {
        key: int(np.sign(quantities.loc[label, TOP_DOSE]))
        if quantities.loc[label, TOP_DOSE + " beyond"]
        else 0
        for key, label in SHARED.items()
    }


def lincs_agreement(pattern: dict[str, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How many reference compounds of each class show the pattern of compound X.

    Returns:
        The reference compounds with their match counts, and the per-class summary.
    """
    lincs = pd.read_csv(LINCS)
    state = (
        lincs[list(pattern)]
        .apply(lambda column: np.sign(column).where(column.abs() >= LINCS_LIMIT, 0))
        .astype(int)
    )
    lincs["matches"] = (state == pd.Series(pattern)).sum(axis=1)
    lincs["full_match"] = lincs.matches == len(pattern)
    by_class = (
        lincs.groupby(["class_id", "class_label"])
        .agg(
            compounds=("name", "size"),
            full_match=("full_match", "sum"),
            three_of_four=("matches", lambda v: int((v >= NEAR_FULL_MATCH).sum())),
            mean_matches=("matches", "mean"),
        )
        .reset_index()
    )
    for key, want in pattern.items():
        by_class[f"{key}_ok"] = by_class.class_id.map(
            lambda c, key=key, want=want: float(
                (state.loc[lincs.class_id == c, key] == want).mean()
            )
        )
    return lincs, by_class


def class_order(ranking: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Classes in display order: those the pipeline scores above zero at the top dose first.

    Returns:
        The full order and its leading shortlist.
    """
    row = ranking[(ranking.condition_id == TOP_DOSE) & (ranking.rule == PIPELINE_RULE)].iloc[0]
    classes = sorted(c for c in ranking.columns if c not in ("condition_id", "rule"))
    shortlist = [c for c in classes if row[c] > 0]
    return shortlist + [c for c in classes if c not in shortlist], shortlist


def draw_observations(axes: Axes, plate: Plate, real: pd.DataFrame, honest: pd.Series) -> None:
    """Observation z of the three doses over the band that noise alone fills."""
    measured, threshold = plate.measured, plate.book.threshold
    position_y = np.arange(len(measured))[::-1]
    axes.barh(
        position_y,
        2 * honest[measured],
        left=-honest[measured],
        height=0.62,
        color="#eceff3",
        label="шум: 95 % «умов» із лунок DMSO",
    )
    axes.axvline(threshold, color="#c0392b", lw=1, ls="--", label="поріг пайплайна ±1,0")
    axes.axvline(-threshold, color="#c0392b", lw=1, ls="--")
    for name in DOSES:
        axes.scatter(
            real.loc[name, measured],
            position_y,
            s=60,
            color=DOSE_COLORS[name],
            edgecolor="white",
            label=name,
            zorder=3,
        )
    axes.set_yticks(position_y, [plate.labels[key] for key in measured], fontsize=9)
    axes.set_xlabel("z відносно 11 лунок DMSO (медіана по ознаках спостереження)")
    axes.set_title("Спостереження проти шуму", fontsize=11)
    axes.legend(frameon=False, fontsize=8, loc="lower right")


def draw_sweep(
    axes: Axes, sweep: pd.DataFrame, honest: pd.Series, threshold: float, shortlist: list[str]
) -> None:
    """Scores of the shortlisted classes at the top dose against the threshold."""
    for key, colour in zip(shortlist, SHORTLIST_COLORS, strict=False):
        axes.step(
            sweep.threshold, sweep[key], where="post", color=colour, lw=2.4, label=f"клас {key}"
        )
    axes.axvline(threshold, color="#c0392b", lw=1, ls="--")
    axes.axvspan(honest.min(), honest.max(), color="#eceff3", zorder=0)
    axes.text(
        threshold - 0.05, 0.2, "пайплайн", fontsize=8, color="#c0392b", rotation=90, ha="right"
    )
    middle = (honest.min() + honest.max()) / 2
    axes.text(middle, 0.08, "чесні пороги", fontsize=8, color="#5c6470", ha="center")
    axes.set_ylim(*SCORE_AXIS)
    axes.set_xlabel("поріг |z|, нижче якого спостереження «без змін»")
    axes.set_ylabel("бал класу на EC80")
    title = Notes("bonus-validation").text(
        "figure_sweep_title", default="Бали класів на EC80 залежно від порога"
    )
    axes.set_title(title, fontsize=11)
    axes.legend(frameon=False, fontsize=9, loc="upper right")


def draw_counts(axes: Axes, plate: Plate, count_wells: pd.Series) -> None:
    """Cell count of every well as percent of the control mean, in plate layout."""
    grid = (
        count_wells.rename("value").to_frame().join(plate.wells[["row", "column", "condition_id"]])
    )
    rows_order, columns_order = sorted(grid.row.unique()), sorted(grid.column.unique())
    matrix = grid.pivot(index="row", columns="column", values="value")
    matrix = matrix.loc[rows_order, columns_order]
    axes.imshow(matrix, cmap="RdBu", vmin=-COUNT_COLOR_LIMIT, vmax=COUNT_COLOR_LIMIT)
    axes.set_xticks(range(len(columns_order)), columns_order)
    axes.set_yticks(range(len(rows_order)), rows_order)
    for (i, row), (j, column) in itertools.product(enumerate(rows_order), enumerate(columns_order)):
        well = grid[(grid.row == row) & (grid.column == column)].iloc[0]
        tag = "DMSO" if well.condition_id == "DMSO" else well.condition_id.split()[-1]
        axes.text(
            j,
            i,
            f"{tag}\n{well.value:+.0f} %",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if abs(well.value) > COUNT_DARK_CELL else "black",
        )
    axes.set_title("Клітин у лунці, % від DMSO", fontsize=10)


def table(header: list[Any], body: list[list[Any]]) -> str:
    """An HTML table; a cell that is already a ``<td>`` element is kept as it is."""
    head = "".join(f"<th>{html.escape(str(cell))}</th>" for cell in header)
    lines = "".join(
        "<tr>"
        + "".join(cell if str(cell).startswith("<td") else f"<td>{cell}</td>" for cell in line)
        + "</tr>"
        for line in body
    )
    return f"<table><tr>{head}</tr>{lines}</table>"


def marked(value: float, limit: float, digits: int = 2, unit: str = "") -> str:
    """A table cell, highlighted when the value is beyond its noise limit."""
    text = f"{value:+.{digits}f}{unit}"
    return f"<td class='hit'>{text}</td>" if abs(value) > limit else f"<td class='low'>{text}</td>"


def noise_tables(noise: pd.DataFrame, quantities: pd.DataFrame) -> tuple[str, str]:
    """The noise check per observation and the same check in percent."""
    e = html.escape
    short = [name.split()[-1] for name in DOSES]
    by_observation = table(
        ["Спостереження", "Ознак", "Хибних спрацювань при порозі 1,0", "Чесний поріг |z|", *short],
        [
            [
                e(r.label),
                int(r.features),
                f"{100 * r.false_positive_share:.0f} %",
                f"{r.honest_threshold:.2f}",
                *(marked(r[name], r.honest_threshold) for name in DOSES),
            ]
            for _, r in noise.iterrows()
        ],
    )
    in_percent = table(
        ["Величина", "Поріг шуму, ± %", *short],
        [
            [
                e(name),
                f"{r.noise_threshold_percent:.1f}",
                *(marked(r[dose], r.noise_threshold_percent, 1, " %") for dose in DOSES),
            ]
            for name, r in quantities.iterrows()
        ],
    )
    return by_observation, in_percent


def ranking_html(ranking: pd.DataFrame, order: list[str]) -> str:
    """Class scores per dose and rule, the leader of each line in bold."""
    e = html.escape
    body = []
    for _, r in ranking.iterrows():
        best = max(r[k] for k in order)
        cells = (f"<b>{r[key]:+.1f}</b>" if r[key] == best else f"{r[key]:+.1f}" for key in order)
        body.append([e(r.condition_id.split()[-1]), e(r.rule), *cells])
    return table(["Доза", "Правило", *(f"Клас {key}" for key in order)], body)


def position_html(position: pd.DataFrame) -> str:
    """Percent change of each quantity for every choice of control wells."""
    e = html.escape
    names = list(quantity_rules())
    return table(
        ["Доза", "З чим порівнюємо", *names],
        [
            [e(r.condition_id.split()[-1]), e(r.control), *(f"{r[name]:+.1f} %" for name in names)]
            for _, r in position.iterrows()
        ],
    )


def lincs_html(by_class: pd.DataFrame, pattern: dict[str, int]) -> str:
    """Per class: how many reference compounds match the pattern, and per quantity."""
    e = html.escape
    names = [f"{SHARED_SHORT[key]} {ARROWS[want]}" for key, want in pattern.items()]
    return table(
        ["Клас", "Сполук", "Усі 4 збігаються", "3 з 4 і більше", *names],
        [
            [
                e(f"{r.class_id} — {r.class_label}"),
                int(r.compounds),
                int(r.full_match),
                f"<b>{int(r.three_of_four)}</b> ({100 * r.three_of_four / r.compounds:.0f} %)",
                *(f"{100 * r[key + '_ok']:.0f} %" for key in pattern),
            ]
            for _, r in by_class.iterrows()
        ],
    )


def note_values(study: dict[str, Any]) -> dict[str, Any]:
    """Everything the conclusions in the notes file may refer to."""
    noise, quantities, ranking = study["noise"], study["quantities"], study["ranking"]
    sweep, position, fake_top = study["sweep"], study["position"], study["fake_top"]
    count_wells, honest = study["count_wells"], study["noise"].honest_threshold
    by_rule = ranking[ranking.condition_id == TOP_DOSE].set_index("rule")
    middle_dose = ranking[(ranking.condition_id == DOSES[1]) & (ranking.rule == HONEST_RULE)].iloc[
        0
    ]
    top_position = position[position.condition_id == TOP_DOSE][list(quantity_rules())]
    # why: the first single threshold at which another class takes the lead at the top dose
    classes = study["shortlist"]
    switches = [
        float(
            sweep.threshold[sweep[key] > sweep[[c for c in classes if c != key]].max(axis=1)].min()
        )
        for key in classes[1:]
    ]
    return {
        "false_positive_max": 100 * noise.false_positive_share.max(),
        "honest_scores": by_rule.loc[HONEST_RULE],
        "z": study["real"],
        "honest": honest,
        "honest_min": honest.min(),
        "honest_max": honest.max(),
        "quantities": quantities,
        "switches": switches,
        "before_switches": [value - SWEEP_STEP for value in switches],
        "lead": 100 * study["leader_share"][TOP_DOSE],
        "fake_top_max": fake_top.max(),
        "middle_dose": middle_dose,
        "fake_reach": 100 * (fake_top >= middle_dose[classes[0]]).mean(),
        "top_low": top_position.min(),
        "top_high": top_position.max(),
        "top_counts": ", ".join(f"{v:+.0f} %" for v in count_wells[study["top_wells"]]),
        "count_wells": count_wells,
        "full": html.escape(", ".join(study["lincs"][study["lincs"].full_match].name)),
        "compounds": study["by_class"].set_index("class_id").compounds,
    }


def render_page(study: dict[str, Any]) -> str:
    """The page: tracked method text and tables, conclusions from the notes file."""
    notes, values = Notes("bonus-validation"), note_values(study)
    by_observation, in_percent = noise_tables(study["noise"], study["quantities"])
    pattern = study["pattern"]
    drawing = ", ".join(f"{SHARED_LONG[key]} {ARROWS[want]}" for key, want in pattern.items())
    return f"""<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'>
<title>{TITLE}</title>{CSS}</head><body>
{BACK_LINK}
<h1>{TITLE}</h1>
{notes.text("summary", **values)}
<img src='bonus-validation.png'
 alt='Спостереження проти шуму; бали класів проти порога; кількість клітин по лунках'>
<h2>1. Який шум дає сам контроль</h2>
<p>На бонусному планшеті {len(study["controls"])} лунок DMSO. Три з них оголошуємо «умовою», решту
вісім — контролем, і проганяємо через ті самі розрахунки, що й справжні дози. Так перебрано всі
{len(study["fake"])} способів вибрати три лунки. Усе, що така «умова» показує, — шум.</p>
{by_observation}
<p>Зеленим виділено значення за межами шуму. «Чесний поріг» — значення, яке 95 % фальшивих умов
не перевищують. Він трохи суворіший, ніж треба: фальшиву умову порівнюють із вісьмома
контролями, а справжню — з одинадцятьма.</p>
<p>Ті самі перевірки у відсотках, для величин, які читає біолог:</p>
{in_percent}
{notes.text("doses", **values)}
<h2>2. Що це робить з ранжуванням класів</h2>
{ranking_html(study["ranking"], study["order"])}
{notes.text("ranking", **values)}
<h2>3. Положення на планшеті</h2>
<p>Кожна доза стоїть в одній колонці (EC80 — 15, EC50 — 16, EC20 — 17, рядки I–K), DMSO — у
рядках H і L та в колонці 14. Тому ефект дози можна порівняти з контролем тієї самої колонки і
з контролем тих самих рядків.</p>
{position_html(study["position"])}
{notes.text("position", **values)}
<h2>4. Звірка з LINCS: який клас дає такий самий малюнок</h2>
<p>Малюнок сполуки X на EC80 за чотирма величинами, які є в обох наборах: {drawing}. Для кожної
сполуки референсу (A549, 48 год, медіана двох найвищих доз, зміна — |z| ≥ {LINCS_LIMIT:g})
пораховано, скільки з чотирьох збігається. Медіана двох доз може скласти малюнок, якого немає на
жодній із них; той самий рахунок по кожній дозі окремо — на сторінці
<a href='bonus-single-dose.html'>«чи збігається малюнок на одній концентрації»</a>.</p>
{lincs_html(study["by_class"], pattern)}
{notes.text("lincs", **values)}
<h2>Що з цього випливає</h2>
{notes.text("conclusions", **values)}
{PAGE_TAIL}
</body></html>"""


def draw_figure(study: dict[str, Any], plate: Plate) -> None:
    """The three panels: observations against noise, the sweep, counts on the plate."""
    honest = study["noise"].honest_threshold
    figure, (left, middle, right) = plt.subplots(
        1, 3, figsize=(16.5, 5), gridspec_kw={"width_ratios": [1.25, 1.1, 0.8]}
    )
    draw_observations(left, plate, study["real"], honest)
    draw_sweep(middle, study["sweep"], honest, plate.book.threshold, study["shortlist"])
    draw_counts(right, plate, study["count_wells"])
    figure.tight_layout()
    figure.savefig(OUT + "bonus-validation.png", dpi=140)
    plt.close(figure)


def compute(plate: Plate) -> dict[str, Any]:
    """Run every check and write its table; return what the figure and the page need."""
    real = real_profiles(plate)
    fake = fake_conditions(plate)
    noise = noise_table(plate, fake, real)
    noise.round(3).to_csv(OUT + "bonus-validation-noise.csv", index_label="observation")
    check_config(noise)
    ranking = ranking_table(plate, real, noise.honest_threshold)
    ranking.to_csv(OUT + "bonus-validation-ranking.csv", index=False)
    stability = control_stability(plate, noise.honest_threshold)
    position = position_table(plate)
    position.round(2).to_csv(OUT + "bonus-validation-position.csv", index=False)
    quantities = quantities_table(plate)
    quantities.round(2).to_csv(OUT + "bonus-validation-quantities.csv", index_label="quantity")
    pattern = observed_pattern(quantities)
    lincs, by_class = lincs_agreement(pattern)
    by_class.round(3).to_csv(OUT + "bonus-validation-lincs.csv", index=False)
    order, shortlist = class_order(ranking)
    score_columns = [c for c in fake.columns if c.startswith("score_")]
    counts = plate.wells[COUNT]
    return {
        "controls": plate.controls,
        "real": real,
        "fake": fake,
        "fake_top": fake[score_columns].max(axis=1),
        "noise": noise,
        "ranking": ranking,
        "sweep": threshold_sweep(plate, real),
        "leader_share": stability.groupby("condition_id").leader.value_counts(normalize=True),
        "position": position,
        "quantities": quantities,
        "pattern": pattern,
        "lincs": lincs,
        "by_class": by_class,
        "order": order,
        "shortlist": shortlist,
        "top_wells": plate.wells_of(TOP_DOSE),
        "count_wells": 100 * (counts / counts[plate.controls].mean() - 1),
    }


def main() -> None:
    """Run the study and write its tables, figure and page."""
    configure_logging()
    plate = load_plate()
    study = compute(plate)
    draw_figure(study, plate)
    write_text("bonus-validation.html", render_page(study))
    logger.info("pattern at %s: %s", TOP_DOSE, study["pattern"])
    logger.info("leader share: %s", study["leader_share"][TOP_DOSE].to_dict())
    logger.info("wrote %sbonus-validation.html", OUT)


if __name__ == "__main__":
    main()
