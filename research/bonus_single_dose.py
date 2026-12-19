"""One-off for the biologists: does one concentration of a reference compound show the pattern?

Run from the repository root after ``make reproduce``:
    uv run python -m research.bonus_single_dose
Writes runs/research/bonus-single-dose*.{csv,png,html}.

The earlier check (``research.bonus_validation``) summarized a reference compound by the median
of its two highest doses, so the four changes it reported together could come from different
concentrations. Here every dose is a profile of its own: a compound matches only if one of its
profiles shows all the changes at once. The count is repeated without the DNA total, which is
tied to nucleus area and mean DNA intensity.
"""

import html
import logging
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import fisher_exact  # noqa: E402

from cellpainting.bonus.reference import (  # noqa: E402
    ReferenceSpec,
    load_reference_spec,
    observation_values,
)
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

RUN = "runs/lincs-cpg0004-a549/moa_reference/latest/"
PROFILES = RUN + "meta/processed.parquet"
MEMBERS = RUN + "tables/moa-reference-compounds.csv"
REFERENCE = "configs/lincs_reference.yaml"
PAGE = "bonus-single-dose"
CONCENTRATION = "Metadata_mmoles_per_liter"
#: The pattern the biologists asked about: +1 rises, −1 falls, 0 stays within the threshold.
PATTERN = {"nuclear_area": 1, "dna_intensity": -1, "dna_content": 0, "cell_area": 1}
#: The quantity left out of the second count: it follows from nucleus area and mean intensity.
PROXY = "dna_content"
LABELS = {
    "nuclear_area": "площа ядра",
    "dna_intensity": "середня інтенсивність ДНК",
    "dna_content": "сумарна ДНК",
    "cell_area": "площа клітини",
}
ARROWS = {1: "↑", -1: "↓", 0: "без змін"}
#: Thresholds the count is repeated with, next to the one in the reference definition.
OTHER_THRESHOLDS = (1.5, 3.0)
ALL_DOSES = 1
LIBRARY, CONTROL = "library", "control"
BASELINES = {LIBRARY: "Уся бібліотека", CONTROL: "Контроль (DMSO), кожна лунка окремо"}
#: The two classes the question is about, drawn and listed compound by compound.
COMPARED = ("B", "C")
NO_MATCH, PARTIAL, FULL = 0, 1, 2
CELL_COLORS = ("#eef2f6", "#a9d6b3", "#2f7d43")
CELL_NAMES = ("збігу немає", "збіг без сумарної ДНК (3 ознаки)", "повний збіг (4 ознаки)")
ROW_HEIGHT = 0.27
DPI = 140
PAGE_TITLE = "Бонус: B проти C — чи збігається малюнок на одній концентрації"
HEAD = (
    "<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'>"
    f"<title>{PAGE_TITLE}</title>{CSS}</head><body>"
)
CLASS_HEADER = [
    "Клас",
    "Сполук",
    "Повний збіг, сполук",
    "Повний збіг, %",
    "Без сумарної ДНК, сполук",
    "Без сумарної ДНК, %",
]
COMPOUND_HEADER = [
    "Сполука",
    "Повний збіг на дозах, мкМ",
    "Без сумарної ДНК на дозах, мкМ",
    "Найближча доза, мкМ",
    "Що на ній не збігається",
    "За медіаною двох найвищих доз",
]
LIMITATIONS = """<h2>Обмеження</h2>
<ul>
<li>Референс знято на іншій лінії (A549, не MDA-MB-231), за 48 годин і іншим набором ознак;
переноситься лише напрямок названої величини.</li>
<li>Значення референсу — консенсус реплікатів в одиницях розкиду контролю, а не відсотки, тому
«зросла» означає «вийшла за поріг», а не «зросла на стільки ж, як у Cmpd X».</li>
<li>«Сумарна ДНК» у референсі — виміряна сумарна інтенсивність у ядрі, а на бонусному планшеті —
добуток площі на середню інтенсивність по лунці. В обох випадках вона пов'язана з двома іншими
ознаками ядра, тому рахунок без неї наведено поруч.</li>
<li>У сполуки шість доз, тобто шість спроб збігтися; фон для цього — рядки «Уся бібліотека» і
«Контроль».</li>
<li>Клас сполуки — анотація з бази; одна сполука може мати кілька механізмів. У класах 13–23
сполуки, тож одна сполука — це 4–8 відсоткових пунктів.</li>
</ul>"""


def load_profiles(spec: ReferenceSpec) -> pd.DataFrame:
    """Every reference profile: compound, dose and the quantities of the pattern."""
    frame = pd.read_parquet(PROFILES)
    values = observation_values(frame, spec)[list(PATTERN)]
    return values.assign(
        compound_id=frame.compound_id.astype(str),
        dose=pd.to_numeric(frame.dose, errors="coerce"),
        micromolar=pd.to_numeric(frame[CONCENTRATION], errors="coerce"),
    )


def load_members(spec: ReferenceSpec) -> pd.DataFrame:
    """Compounds of each class with a name that tells apart two samples of one substance."""
    members = pd.read_csv(MEMBERS)
    members = members[members.class_id.isin([item.id for item in spec.classes])].copy()
    repeated = members.duplicated(["class_id", "name"], keep=False)
    members["name"] = members.name.where(~repeated, members.name + " · " + members.compound_id)
    return members


def mark(values: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Add to each row how much of the pattern it shows at once.

    Args:
        values: rows with one column per quantity of the pattern.
        threshold: |z| from which a quantity counts as changed.
    """
    quantities = values[list(PATTERN)]
    state = np.sign(quantities).where(quantities.abs() >= threshold, 0)
    agrees = state == pd.Series(PATTERN)
    return values.assign(
        matches=agrees.sum(axis=1),
        full=agrees.all(axis=1),
        without_proxy=agrees.drop(columns=PROXY).all(axis=1),
    )


def grouped(marked: pd.DataFrame, members: pd.DataFrame, control: str) -> pd.DataFrame:
    """Marked profiles once per class of their compound, with the two baselines."""
    treated = marked[marked.compound_id != control]
    classes = treated.merge(members[["class_id", "class_label", "compound_id", "name"]])
    library = treated.assign(class_id=LIBRARY, name=treated.compound_id)
    wells = marked[marked.compound_id == control]
    # why: a control well has no dose series, so each one is a unit of its own — the noise.
    wells = wells.assign(class_id=CONTROL, name=control, compound_id=wells.index.astype(str))
    return pd.concat([classes, library, wells], ignore_index=True)


def class_summary(groups: pd.DataFrame, minimum_dose: float) -> pd.DataFrame:
    """Per class: compounds with a dose showing the whole pattern, with and without the proxy."""
    kept = groups[(groups.dose >= minimum_dose) | (groups.class_id == CONTROL)]
    units = kept.groupby(["class_id", "compound_id"], sort=False)[["full", "without_proxy"]].any()
    summary = units.groupby("class_id", sort=False).agg(
        compounds=("full", "size"), full=("full", "sum"), without_proxy=("without_proxy", "sum")
    )
    summary["full_percent"] = 100 * summary.full / summary.compounds
    summary["without_proxy_percent"] = 100 * summary.without_proxy / summary.compounds
    return summary.reset_index()


def sensitivity(profiles: pd.DataFrame, members: pd.DataFrame, spec: ReferenceSpec) -> pd.DataFrame:
    """The class summary for every threshold and both sets of doses."""
    parts = []
    for threshold in sorted({spec.threshold, *OTHER_THRESHOLDS}):
        groups = grouped(mark(profiles, threshold), members, spec.control)
        for minimum_dose in (ALL_DOSES, spec.minimum_dose):
            part = class_summary(groups, minimum_dose)
            parts.append(part.assign(threshold=threshold, minimum_dose=minimum_dose))
    return pd.concat(parts, ignore_index=True)


def micromolar(values: pd.Series) -> str:
    """Concentrations as a page prints them, lowest first."""
    return ", ".join(f"{value:.2g}".replace(".", ",") for value in sorted(values)) or "—"


def failing(row: pd.Series, threshold: float) -> str:
    """What one profile shows where the pattern wants something else."""
    parts = []
    for key, want in PATTERN.items():
        seen = int(np.sign(row[key])) if abs(row[key]) >= threshold else 0
        if seen != want:
            parts.append(f"{LABELS[key]}: {ARROWS[seen]} ({number(row[key], 1, True)})")
    return "; ".join(parts) or "—"


def compound_table(groups: pd.DataFrame, by_median: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Per class compound: doses with the pattern, and the closest dose with what it lacks."""
    median_full = by_median.set_index(["class_id", "compound_id"]).full
    rows = []
    classes = groups[~groups.class_id.isin(BASELINES)]
    for (class_id, compound_id), part in classes.groupby(["class_id", "compound_id"], sort=False):
        # why: of equally close doses the highest is shown — that is where an effect is expected.
        closest = part.sort_values(["matches", "dose"]).iloc[-1]
        rows.append(
            {
                "class_id": class_id,
                "name": part.name.iloc[0],
                "compound_id": compound_id,
                "full_doses": micromolar(part.micromolar[part.full]),
                "without_proxy_doses": micromolar(part.micromolar[part.without_proxy]),
                "closest_dose": micromolar(pd.Series([closest.micromolar])),
                "closest_fails": failing(closest, threshold),
                "full_by_median": bool(median_full.get((class_id, compound_id), False)),
            }
        )
    return pd.DataFrame(rows).sort_values(["class_id", "name"], ignore_index=True)


def class_difference(summary: pd.DataFrame, column: str) -> float:
    """Fisher's exact p for the two compared classes differing in the share of matches."""
    rows = summary.set_index("class_id").loc[list(COMPARED)]
    return float(fisher_exact([[row[column], row.compounds - row[column]] for row in rows.iloc])[1])


def draw_class(axis: Axes, part: pd.DataFrame, title: str) -> None:
    """One class as compounds by doses, each cell coloured by how much of the pattern it shows."""
    level = np.select([part.full, part.without_proxy], [FULL, PARTIAL], NO_MATCH)
    cells = part.assign(level=level).pivot(index="name", columns="micromolar", values="level")
    axis.imshow(
        cells.to_numpy(float),
        cmap=ListedColormap(CELL_COLORS),
        vmin=NO_MATCH,
        vmax=FULL,
        aspect="auto",
    )
    axis.set_xticks(range(cells.shape[1]), [micromolar(pd.Series([c])) for c in cells.columns])
    axis.set_yticks(range(cells.shape[0]), cells.index, fontsize=8)
    axis.set_xticks(np.arange(-0.5, cells.shape[1]), minor=True)
    axis.set_yticks(np.arange(-0.5, cells.shape[0]), minor=True)
    axis.grid(which="minor", color="white", lw=1.5)
    axis.tick_params(which="both", length=0)
    axis.set_xlabel("концентрація, мкМ")
    axis.set_title(title, fontsize=9)


def draw_figure(groups: pd.DataFrame, spec: ReferenceSpec) -> None:
    """The two compared classes side by side, a cell per compound and dose."""
    labels = {item.id: item.label for item in spec.classes}
    parts = [groups[groups.class_id == class_id] for class_id in COMPARED]
    height = max(part.name.nunique() for part in parts) * ROW_HEIGHT + 1.6
    figure, axes = plt.subplots(1, len(COMPARED), figsize=(12, height))
    for axis, class_id, part in zip(axes, COMPARED, parts, strict=True):
        draw_class(axis, part, f"{class_id} — {labels[class_id]}")
    handles = [Patch(color=c, label=n) for c, n in zip(CELL_COLORS, CELL_NAMES, strict=True)]
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(OUT + PAGE + ".png", dpi=DPI)
    plt.close(figure)


def class_rows(summary: pd.DataFrame, spec: ReferenceSpec) -> list[list[Any]]:
    """Lines of the table of classes and baselines."""
    labels = {item.id: f"{item.id} — {item.label}" for item in spec.classes} | BASELINES
    return [
        [
            html.escape(labels[row.class_id]),
            int(row.compounds),
            int(row.full),
            number(row.full_percent, 0),
            int(row.without_proxy),
            number(row.without_proxy_percent, 0),
        ]
        for row in summary.set_index("class_id").loc[list(labels)].reset_index().itertuples()
    ]


def compound_rows(compounds: pd.DataFrame, class_id: str) -> list[list[Any]]:
    """Lines of the table of one class's compounds."""
    return [
        [
            html.escape(row.name),
            row.full_doses,
            row.without_proxy_doses,
            row.closest_dose,
            html.escape(row.closest_fails),
            "так" if row.full_by_median else "ні",
        ]
        for row in compounds[compounds.class_id == class_id].itertuples()
    ]


def dose_rows(groups: pd.DataFrame, compounds: pd.DataFrame) -> list[list[Any]]:
    """Every dose of the compounds that matched by the median of the two highest doses."""
    earlier = compounds[compounds.full_by_median]
    rows = groups.merge(earlier[["class_id", "compound_id"]]).sort_values(["name", "dose"])
    return [
        [
            html.escape(f"{row['name']} ({row.class_id})"),
            micromolar(pd.Series([row.micromolar])),
            *[number(row[key], 1, True) for key in PATTERN],
            "<b>так</b>" if row.full else "ні",
            "так" if row.without_proxy else "ні",
        ]
        for _, row in rows.iterrows()
    ]


def sensitivity_rows(table: pd.DataFrame, spec: ReferenceSpec) -> list[list[Any]]:
    """Per threshold and set of doses: matches in each class, with and without the proxy."""
    rows = []
    classes = [item.id for item in spec.classes] + [LIBRARY]
    for (threshold, minimum_dose), part in table.groupby(["threshold", "minimum_dose"]):
        by_class = part.set_index("class_id")
        cells = [
            f"{int(by_class.full[c])} / {int(by_class.without_proxy[c])}"
            if c != LIBRARY
            else f"{number(by_class.full_percent[c], 0)} % / "
            f"{number(by_class.without_proxy_percent[c], 0)} %"
            for c in classes
        ]
        doses = "усі шість" if minimum_dose == ALL_DOSES else "дві найвищі"
        rows.append([number(threshold), doses, *cells])
    return rows


def note_values(study: dict[str, Any]) -> dict[str, Any]:
    """Everything the conclusions in the notes file may refer to."""
    summary = study["summary"].set_index("class_id")
    top = study["top_doses"].set_index("class_id")
    compounds = study["compounds"]
    by_class = {class_id: part for class_id, part in compounds.groupby("class_id")}
    return {
        "threshold": study["threshold"],
        "compounds": summary.compounds.to_dict(),
        "full": summary.full.to_dict(),
        "full_percent": summary.full_percent.to_dict(),
        "without_proxy": summary.without_proxy.to_dict(),
        "without_proxy_percent": summary.without_proxy_percent.to_dict(),
        "top_full": top.full.to_dict(),
        "top_without_proxy": top.without_proxy.to_dict(),
        "full_names": {
            c: ", ".join(part.name[part.full_doses != "—"]) or "жодної"
            for c, part in by_class.items()
        },
        "median_names": ", ".join(compounds.name[compounds.full_by_median]),
        "p_full": number(study["p_full"], 2),
        "p_without_proxy": number(study["p_without_proxy"], 3),
    }


def classes_section(study: dict[str, Any], notes: Notes, values: dict[str, Any]) -> str:
    """How many compounds of each class show the pattern at one dose."""
    spec = study["spec"]
    first, second = COMPARED
    return f"""<h2>1. Скільки сполук кожного класу дають увесь малюнок на одній дозі</h2>
<p><b>Будь-яка з шести доз (0,04–10 мкМ).</b></p>
{grid(CLASS_HEADER, class_rows(study["summary"], spec))}
<p><b>Лише дві найвищі дози (3,3 і 10 мкМ)</b> — ті самі, з яких рахувалась попередня звірка.</p>
{grid(CLASS_HEADER, class_rows(study["top_doses"], spec))}
<p>Чи різняться класи {first} і {second} часткою сполук зі збігом (точний тест Фішера, будь-яка
доза): повний збіг — p = {number(study["p_full"], 2)}; без сумарної ДНК —
p = {number(study["p_without_proxy"], 3)}.</p>
{notes.text("classes_reading", **values)}"""


def compounds_section(study: dict[str, Any], notes: Notes, values: dict[str, Any]) -> str:
    """The two compared classes compound by compound."""
    spec = study["spec"]
    labels = {item.id: item.label for item in spec.classes}
    tables = "".join(
        f"<h3>{class_id} — {html.escape(labels[class_id])}</h3>"
        + grid(COMPOUND_HEADER, compound_rows(study["compounds"], class_id))
        for class_id in COMPARED
    )
    return f"""<h2>2. Класи {" і ".join(COMPARED)} по сполуках</h2>
<img src='{PAGE}.png' alt='Збіг малюнка по сполуках і дозах'>
<p>«Найближча доза» — та, де збігається найбільше ознак із чотирьох (із рівних — вища); поруч —
що саме на ній не так і значення в одиницях референсу.</p>
{tables}
{notes.text("compounds_reading", **values)}"""


def earlier_section(study: dict[str, Any], notes: Notes, values: dict[str, Any]) -> str:
    """The compounds the earlier check reported, dose by dose."""
    header = ["Сполука", "Доза, мкМ", *LABELS.values(), "Повний збіг", "Без сумарної ДНК"]
    return f"""<h2>3. Сполуки з попередньої звірки, доза за дозою</h2>
<p>Попередня сторінка (<a href='bonus-validation.html'>чесний поріг шуму</a>) брала для кожної
сполуки медіану двох найвищих доз і вже до неї застосовувала поріг. Нижче ті сполуки, які за
таким рахунком дали повний збіг, розкладено по окремих дозах.</p>
{grid(header, dose_rows(study["groups"], study["compounds"]))}
{notes.text("earlier_reading", **values)}"""


def sensitivity_section(study: dict[str, Any], notes: Notes, values: dict[str, Any]) -> str:
    """The same count with other thresholds and sets of doses."""
    spec = study["spec"]
    header = ["Поріг |z|", "Дози", *[item.id for item in spec.classes], "Уся бібліотека"]
    return f"""<h2>4. Чи залежить відповідь від порога</h2>
<p>У клітинці — «повний збіг / без сумарної ДНК», кількість сполук класу; для бібліотеки —
частка сполук.</p>
{grid(header, sensitivity_rows(study["sensitivity"], spec))}
{notes.text("sensitivity_reading", **values)}"""


def render_page(study: dict[str, Any], notes: Notes) -> str:
    """The page: tracked method text and tables, conclusions from the notes file."""
    values = note_values(study)
    wanted = "; ".join(f"{LABELS[key]} {ARROWS[want]}" for key, want in PATTERN.items())
    return f"""{HEAD}
{BACK_LINK}
<h1>{PAGE_TITLE}</h1>
{notes.text("summary", **values)}
<p>Запит біологів 19.12: скільки референсних сполук кожного класу <b>на одній концентрації</b>
показують одночасно: {wanted}; і те саме без сумарної ДНК, бо вона випливає з площі ядра й
середньої інтенсивності.</p>
<p><b>Як пораховано.</b> Референс LINCS (A549, 48 год): у кожної сполуки шість доз, кожна доза —
окремий профіль. Величина «змінилась», якщо |z| ≥ {number(study["threshold"])} (поріг із
<code>configs/lincs_reference.yaml</code>), інакше «без змін». Сполука зараховується, якщо хоча б
один її профіль показує весь малюнок.</p>
{classes_section(study, notes, values)}
{compounds_section(study, notes, values)}
{earlier_section(study, notes, values)}
{sensitivity_section(study, notes, values)}
{LIMITATIONS}
<p>Таблиці: <a href='{PAGE}-classes.csv'>по класах</a> ·
<a href='{PAGE}-compounds.csv'>по сполуках</a> · <a href='{PAGE}-profiles.csv'>по дозах</a> ·
<a href='{PAGE}-sensitivity.csv'>інші пороги</a> · скрипт
<code>research/bonus_single_dose.py</code></p>
</body></html>"""


def compute() -> dict[str, Any]:
    """Run the study and write its tables."""
    spec = load_reference_spec(REFERENCE)
    profiles, members = load_profiles(spec), load_members(spec)
    groups = grouped(mark(profiles, spec.threshold), members, spec.control)
    summary = class_summary(groups, ALL_DOSES)
    top_doses = class_summary(groups, spec.minimum_dose)
    # why: the members table holds the median of the two highest doses — the earlier check.
    compounds = compound_table(groups, mark(members, spec.threshold), spec.threshold)
    table = sensitivity(profiles, members, spec)
    classes = groups[~groups.class_id.isin(BASELINES)].drop(columns="class_label")
    classes.round(3).to_csv(OUT + PAGE + "-profiles.csv", index=False)
    compounds.to_csv(OUT + PAGE + "-compounds.csv", index=False)
    summary.round(1).to_csv(OUT + PAGE + "-classes.csv", index=False)
    table.round(1).to_csv(OUT + PAGE + "-sensitivity.csv", index=False)
    return {
        "spec": spec,
        "threshold": spec.threshold,
        "groups": groups,
        "summary": summary,
        "top_doses": top_doses,
        "compounds": compounds,
        "sensitivity": table,
        "p_full": class_difference(summary, "full"),
        "p_without_proxy": class_difference(summary, "without_proxy"),
    }


def main() -> None:
    """Run the study and write its tables, figure and page."""
    configure_logging()
    study = compute()
    logger.info("%s", study["summary"].round(1).to_string())
    logger.info("%s", study["top_doses"].round(1).to_string())
    logger.info("Fisher: full %.3f, without proxy %.4f", study["p_full"], study["p_without_proxy"])
    draw_figure(study["groups"], study["spec"])
    write_text(PAGE + ".html", render_page(study, Notes(PAGE)))
    logger.info("wrote %s%s.html", OUT, PAGE)


if __name__ == "__main__":
    main()
