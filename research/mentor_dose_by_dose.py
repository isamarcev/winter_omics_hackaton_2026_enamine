"""One-off after the mentor meeting: the four compounds compared at the same nominal dose.

Run from the repository root after ``make reproduce`` and ``research.structures``:
    uv run python -m research.mentor_dose_by_dose
Writes runs/research/mentor-dose-*.{csv,png,html}.

Pooled z profiles of the latest main-task run. Within each dose every pair of compounds gets a
cosine (all features, without the AGP channel, on the features ``research.structures`` marked
as independent of density), an RMS difference with an exact permutation p over the wells of
the two conditions, and the features with the widest spread between the compounds are listed.
"""

import html
import itertools
import logging
import math
from dataclasses import dataclass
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

RUN = "runs/enamine-4t1/compare/latest/tables/"
RAW = "data/main-task/CP_4T1summary_by_well_raw_data_main_task.csv"
PLATE_MAP = "data/raw/plate_map_main.csv"
TRUST_TABLE = OUT + "structures-features.csv"
PAGE = "mentor-dose-by-dose"
CONTROL = "DMSO"
COUNT = "Nuclei Nuclei Count wv1"
COMPOUNDS = ["Piperine", "Cmpd 1", "Cmpd 2", "Cmpd 3"]
DOSES = ["EC20", "EC50", "EC90"]
TOP_DOSE = "EC90"
TRUSTED = "так"
AGP_CHANNEL = "wv4"
REPLICATES = 4
#: Ways to split the wells of two conditions in two; the smallest p is two of them.
SPLITS = math.comb(2 * REPLICATES, REPLICATES)
STRONG_SPREAD = 3  # pooled SDs between two profiles that count as a strong difference
TOP_FEATURES = 15
COLOR_LIMIT = 8
DARK_CELL = 5  # a heat-map cell beyond this gets white text
TIE_TOLERANCE = 1e-12
OBJECT_LABELS = {"Nuclei ": "ядро·", "Cells ": "кліт·", "Organelles ": "орг·"}
KEY_FEATURES = {
    "Nuclei Area wv1": "Площа ядра",
    "Cells Area wv3": "Площа клітини",
    "Cells Form Factor wv3": "Округлість клітини",
    "Nuclei Intensity CV wv1": "Нерівномірність ДНК-сигналу",
    "Nuclei Intensity CV wv3": "Нерівномірність РНК-сигналу в ядрі",
    "Cells Intensity (Cell) wv4": "Інтенсивність AGP",
    "Organelles Total Intensity wv4": "Сумарна інтенсивність AGP-органел",
    "Cells Intensity (Cyto) wv5": "Інтенсивність мітохондрій",
    "Cells Intensity (Cell) wv2": "Інтенсивність ER",
    "Cells Intensity (Cell) wv3": "Інтенсивність РНК",
}
PAGE_TITLE = "Сполуки на однаковій дозі: EC20 з EC20, EC50 з EC50, EC90 з EC90"
HEAD = (
    "<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'>"
    f"<title>{PAGE_TITLE}</title>{CSS}</head><body>"
)
CONTEXT = "<p>Сполуки порівняно в межах кожної номінальної дози.</p>"


@dataclass(frozen=True)
class Plate:
    """The main plate on the scale of the pipeline's pooled profiles.

    Attributes:
        profiles: condition profiles in pooled z units, from the latest main-task run.
        features: profile features.
        trust: per feature, the trust mark and the structure from ``research.structures``.
        trusted: features independent of cell density.
        no_agp: features outside the AGP channel.
        z: the profile features per well, in pooled z units against the control mean.
        condition: condition of each well.
        percent: percent change of each condition mean against the control mean.
        count: cell count of each condition, percent of the control.
        strength: RMS of each condition profile.
        threshold: the effect strength the pipeline counts as noise.
    """

    profiles: pd.DataFrame
    features: list[str]
    trust: pd.DataFrame
    trusted: list[str]
    no_agp: list[str]
    z: pd.DataFrame
    condition: pd.Series
    percent: pd.DataFrame
    count: pd.Series
    strength: pd.Series
    threshold: float


def load_plate() -> Plate:
    """Read the pooled profiles of the latest run, the raw wells and the trust marks."""
    profiles = pd.read_csv(RUN + "profiles-pooled.csv", index_col=0)
    features = list(profiles.columns)
    trust = pd.read_csv(TRUST_TABLE).set_index("feature")
    noise = pd.read_csv(RUN + "effect-significance-pooled.csv")
    raw, plate = pd.read_csv(RAW), pd.read_csv(PLATE_MAP)
    raw = raw.assign(well_id=raw.Row + raw.Column.astype(str).str.zfill(2))
    wells = raw.merge(plate[["well_id", "condition_id"]], on="well_id").set_index("well_id")
    condition, values = wells.condition_id, wells[features].astype(float)
    control = condition.eq(CONTROL)
    inside = values - values.groupby(condition).transform("mean")
    pooled_sd = np.sqrt((inside**2).sum() / (len(values) - condition.nunique()))
    means = values.groupby(condition).mean()
    return Plate(
        profiles=profiles,
        features=features,
        trust=trust,
        trusted=[name for name in features if trust.trust[name] == TRUSTED],
        no_agp=[name for name in features if AGP_CHANNEL not in name],
        z=(values - values[control].mean()) / pooled_sd,
        condition=condition,
        percent=100 * (means / means.loc[CONTROL] - 1),
        count=100 * wells[COUNT].groupby(condition).mean() / wells.loc[control, COUNT].mean(),
        strength=np.sqrt((profiles**2).mean(axis=1)),
        threshold=float(noise.null_threshold.iloc[0]),
    )


def cosine(plate: Plate, first: str, second: str, columns: list[str]) -> float:
    """Cosine between the profiles of two conditions over a set of features."""
    a, b = plate.profiles.loc[first, columns], plate.profiles.loc[second, columns]
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def gap(plate: Plate, first: str, second: str) -> tuple[float, float, float]:
    """RMS difference of two conditions against every split of their wells in two.

    Returns:
        The difference seen, its exact permutation p, and the median difference of the splits.
    """
    wells = list(plate.z.index[plate.condition.isin([first, second])])
    block = plate.z.loc[wells, plate.features].to_numpy()
    own = [i for i, well in enumerate(wells) if plate.condition[well] == first]

    def difference(chosen: tuple[int, ...] | list[int]) -> float:
        """RMS over features of the difference between the chosen wells and the rest."""
        rest = [i for i in range(len(wells)) if i not in chosen]
        return float(np.sqrt(((block[list(chosen)].mean(0) - block[rest].mean(0)) ** 2).mean()))

    seen = difference(own)
    null = [difference(c) for c in itertools.combinations(range(len(wells)), len(own))]
    share = float(np.mean([value >= seen - TIE_TOLERANCE for value in null]))
    return seen, share, float(np.median(null))


def compare_pairs(plate: Plate) -> pd.DataFrame:
    """Every pair of compounds within every dose: likeness, difference and its p."""
    rows = []
    for dose in DOSES:
        for a, b in itertools.combinations(COMPOUNDS, 2):
            first, second = f"{a} {dose}", f"{b} {dose}"
            seen, share, null = gap(plate, first, second)
            apart = (plate.profiles.loc[first] - plate.profiles.loc[second]).abs()
            rows.append(
                {
                    "dose": dose,
                    "a": a,
                    "b": b,
                    "cosine": cosine(plate, first, second, plate.features),
                    "cosine_no_agp": cosine(plate, first, second, plate.no_agp),
                    "cosine_trusted": cosine(plate, first, second, plate.trusted),
                    "rms_difference": seen,
                    "noise_median": null,
                    "p": share,
                    "features_differ": int((apart > STRONG_SPREAD).sum()),
                    "strength_a": plate.strength[first],
                    "strength_b": plate.strength[second],
                    "count_a": plate.count[first],
                    "count_b": plate.count[second],
                }
            )
    return pd.DataFrame(rows)


def spread_table(plate: Plate, dose: str) -> pd.DataFrame:
    """Every feature at one dose, widest spread between the compounds first."""
    block = plate.profiles.loc[[f"{c} {dose}" for c in COMPOUNDS]]
    spread = (block.max() - block.min()).sort_values(ascending=False)
    table = pd.DataFrame(
        {
            "spread_z": spread,
            "trust": plate.trust.trust.reindex(spread.index),
            "structure": plate.trust.broad.reindex(spread.index),
        }
    )
    for compound in COMPOUNDS:
        table[compound + " z"] = plate.profiles.loc[f"{compound} {dose}"]
        table[compound + " %"] = plate.percent.loc[f"{compound} {dose}"]
    return table


def summarize(plate: Plate, pairs: pd.DataFrame, tops: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per dose: mean likeness and difference of the pairs, and how many features differ."""
    return pd.DataFrame(
        {
            dose: {
                "mean cosine": pairs[pairs.dose == dose].cosine.mean(),
                "mean cosine trusted": pairs[pairs.dose == dose].cosine_trusted.mean(),
                "mean rms diff": pairs[pairs.dose == dose].rms_difference.mean(),
                "features spread>3": int((tops[dose].spread_z > STRONG_SPREAD).sum()),
                "trusted spread>3": int(
                    (tops[dose].loc[plate.trusted].spread_z > STRONG_SPREAD).sum()
                ),
            }
            for dose in DOSES
        }
    )


def top_trusted(table: pd.DataFrame) -> pd.DataFrame:
    """The trusted features with the widest spread between the compounds."""
    return table[table.trust == TRUSTED].head(TOP_FEATURES)


def feature_label(name: str) -> str:
    """A feature name with the object shortened and translated."""
    for english, ukrainian in OBJECT_LABELS.items():
        name = name.replace(english, ukrainian)
    return name


def draw_figure(tops: dict[str, pd.DataFrame]) -> None:
    """Per dose, a heat map of the trusted features that differ most between the compounds."""
    figure, axes = plt.subplots(1, 3, figsize=(21, 6.4), gridspec_kw={"wspace": 0.85})
    for axis, dose in zip(axes, DOSES, strict=True):
        shown = top_trusted(tops[dose])
        cells = shown[[c + " z" for c in COMPOUNDS]].to_numpy()
        image = axis.imshow(
            cells, cmap="RdBu_r", vmin=-COLOR_LIMIT, vmax=COLOR_LIMIT, aspect="auto"
        )
        axis.set_xticks(range(len(COMPOUNDS)), COMPOUNDS, fontsize=8)
        axis.set_yticks(range(len(shown)), [feature_label(n) for n in shown.index], fontsize=7)
        axis.set_title(
            f"{dose}: {TOP_FEATURES} надійних ознак, що найбільше різнять сполуки",
            fontsize=9,
            loc="right",
        )
        for (line, column), value in np.ndenumerate(cells):
            color = "white" if abs(value) > DARK_CELL else "black"
            axis.text(
                column, line, f"{value:+.1f}", ha="center", va="center", fontsize=6.5, color=color
            )
    figure.colorbar(
        image,
        ax=axes,
        fraction=0.012,
        label="відхилення від контролю, у розкидах між реплікатами",
    )
    figure.savefig(OUT + PAGE + ".png", dpi=140, bbox_inches="tight")
    plt.close(figure)


def dose_grids(plate: Plate, pairs: pd.DataFrame, table: pd.DataFrame, dose: str) -> list[str]:
    """The three tables of one dose: the compounds, their pairs, the features that differ."""
    names = [f"{c} {dose}" for c in COMPOUNDS]
    compounds = grid(
        ["", *COMPOUNDS],
        [
            ["Клітин, % від контролю", *[number(plate.count[n], 0) for n in names]],
            [
                f"Сила ефекту (поріг шуму {number(plate.threshold, 2)})",
                *[number(plate.strength[n], 2) for n in names],
            ],
            *[
                [
                    html.escape(label),
                    *[number(plate.percent.loc[n, f], 0, True) + " %" for n in names],
                ]
                for f, label in KEY_FEATURES.items()
            ],
        ],
    )
    pair_rows = [
        [
            f"{row.a} — {row.b}",
            f"<b>{number(row.cosine, 2)}</b>",
            number(row.cosine_no_agp, 2),
            number(row.cosine_trusted, 2),
            number(row.rms_difference, 2),
            number(row.noise_median, 2),
            number(row.p, 2),
            row.features_differ,
        ]
        for row in pairs[pairs.dose == dose].itertuples()
    ]
    feature_rows = [
        [
            html.escape(name),
            html.escape(str(row.structure)),
            *[number(row[c + " %"], 0, True) for c in COMPOUNDS],
            number(row.spread_z),
        ]
        for name, row in top_trusted(table).iterrows()
    ]
    return [
        compounds,
        grid(pair_header(plate), pair_rows),
        grid(["Ознака", "Структура", *[c + ", %" for c in COMPOUNDS], "Розмах"], feature_rows),
    ]


def pair_header(plate: Plate) -> list[str]:
    """Header of the table of pairs."""
    return [
        "Пара",
        "Схожість (косинус)",
        "Без AGP",
        f"На {len(plate.trusted)} надійних",
        "Різниця профілів (RMS)",
        "Типова різниця від шуму",
        "p",
        "Ознак, що різняться сильно",
    ]


def dose_section(plate: Plate, pairs: pd.DataFrame, table: pd.DataFrame, dose: str) -> str:
    """One dose: the compounds side by side, their pairs and the features that differ most."""
    compounds, pair_grid, feature_grid = dose_grids(plate, pairs, table, dose)
    return (
        f"<h2>{dose}</h2>{compounds}<p><b>Попарно.</b></p>{pair_grid}"
        f"<p><b>{TOP_FEATURES} надійних ознак, якими сполуки на цій дозі різняться найбільше</b>"
        " (зміна середнього у % від контролю; розмах — різниця між найбільшим і найменшим"
        f" відхиленням у розкидах між реплікатами).</p>{feature_grid}"
    )


def summary_grid(plate: Plate, summary: pd.DataFrame) -> str:
    """The doses side by side."""
    features, trusted = len(plate.features), len(plate.trusted)
    lines = (
        ("Середня схожість пар (косинус)", "mean cosine"),
        (f"Те саме на {trusted} надійних ознаках", "mean cosine trusted"),
        ("Середня різниця профілів (RMS)", "mean rms diff"),
    )
    counts = (
        (f"Ознак зі {features}, що сильно різняться між сполуками", "features spread>3"),
        (f"Із них серед {trusted} надійних", "trusted spread>3"),
    )
    return grid(
        ["", *DOSES],
        [
            *[[label, *[number(summary.loc[key, d], 2) for d in DOSES]] for label, key in lines],
            *[[label, *[int(summary.loc[key, d]) for d in DOSES]] for label, key in counts],
        ],
    )


def note_values(plate: Plate, summary: pd.DataFrame) -> dict[str, Any]:
    """Everything the conclusions in the notes file may refer to."""
    top_counts = [plate.count[f"{c} {TOP_DOSE}"] for c in COMPOUNDS]
    return {
        "features": len(plate.features),
        "trusted": len(plate.trusted),
        "mean_cosine": summary.loc["mean cosine"].map(lambda v: number(v, 2)).to_dict(),
        "mean_rms": summary.loc["mean rms diff"].map(lambda v: number(v, 2)).to_dict(),
        "differ": summary.loc["features spread>3"].astype(int).to_dict(),
        "count_low": number(min(top_counts), 0),
        "count_high": number(max(top_counts), 0),
    }


def closing_section(notes: Notes, values: dict[str, Any]) -> str:
    """What follows, the limitations of the comparison and where its tables are."""
    tables = ", ".join(
        f"<code>mentor-dose-{name}.csv</code>"
        for name in ("pairs", *(f"{dose}-features" for dose in DOSES))
    )
    return f"""<h2>Що з цього випливає</h2>
{notes.text("what_follows", **values)}
<h2>Обмеження</h2>
<ul>
<li><b>Доза номінальна.</b> EC визначали в окремому тесті життєздатності.
{notes.text("limit_dose", default="", **values)}</li>
<li><b>Кожна умова стоїть у своєму рядку планшета</b>, тому різниця між двома умовами включає й
різницю між рядками. Значущість p тут означає «більше за розкид між сусідніми лунками», а не
«відтвориться на іншому планшеті».</li>
{notes.text("limit_agp", default="", **values)}
<li>Порівняння з урахуванням фактичної кількості клітин, а не номінальної дози, є в розборі про
спільну відповідь.</li>
</ul>
<p>Таблиці: {tables} (усі {values["features"]} ознак).</p>"""


def render_page(study: dict[str, Any], notes: Notes) -> str:
    """The page: tracked method text and tables, conclusions from the notes file."""
    plate, pairs, summary = study["plate"], study["pairs"], study["summary"]
    values = note_values(plate, summary)
    sections = "".join(dose_section(plate, pairs, study["tops"][d], d) for d in DOSES)
    return f"""{HEAD}
{BACK_LINK}
<h1>{PAGE_TITLE}</h1>
{notes.text("summary", **values)}
{notes.text("context", default=CONTEXT, **values)}
<img src='{PAGE}.png' alt='Ознаки, що найбільше різнять сполуки, по дозах'>
{summary_grid(plate, summary)}
<p class='low'>«Сильно різняться» — розмах між сполуками понад {STRONG_SPREAD} розкиди між
реплікатами. p — точна перестановка восьми лунок двох умов ({SPLITS} розбиттів); найменше можливе
значення {number(2 / SPLITS, 2)}.</p>
{sections}
{closing_section(notes, values)}
</body></html>"""


def main() -> None:
    """Run the study and write its tables, figure and page."""
    configure_logging()
    plate = load_plate()
    pairs = compare_pairs(plate)
    pairs.round(3).to_csv(OUT + "mentor-dose-pairs.csv", index=False)
    logger.info("%s", pairs.round(2).to_string())
    tops = {dose: spread_table(plate, dose) for dose in DOSES}
    for dose, table in tops.items():
        table.round(2).to_csv(OUT + f"mentor-dose-{dose}-features.csv", index_label="feature")
    summary = summarize(plate, pairs, tops)
    logger.info("%s", summary.round(2).to_string())
    closest = pairs.loc[pairs.groupby("dose").cosine.idxmax(), ["dose", "a", "b", "cosine"]]
    logger.info("closest pair per dose:\n%s", closest.round(2).to_string(index=False))
    draw_figure(tops)
    study = {"plate": plate, "pairs": pairs, "tops": tops, "summary": summary}
    write_text(PAGE + ".html", render_page(study, Notes(PAGE)))
    logger.info("wrote %s%s.html", OUT, PAGE)


if __name__ == "__main__":
    main()
