"""One-off: robustness checks of the cross-dose separability test. Writes runs/research/.

Run from the repository root:  uv run python -m research.separability_checks

Repeats the cross-dose separability check of the main task after removing what all
compounds share, and puts an interval on the headline number. A full run takes a few minutes.
"""

import html
import logging
from collections.abc import Callable
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cellpainting.analysis.null_model import empirical_p_value  # noqa: E402
from cellpainting.analysis.separability import (  # noqa: E402
    LEAVE_CONDITION,
    classify_wells,
    pair_table,
    separation_auc,
    separation_null,
    well_similarity,
)
from cellpainting.analysis.shared_axis import shared_direction  # noqa: E402
from research.common import BACK_LINK, OUT, Notes, configure_logging, write_text  # noqa: E402

logger = logging.getLogger(__name__)

RUN = "runs/enamine-4t1/compare/latest/"
RAW = "data/main-task/CP_4T1summary_by_well_raw_data_main_task.csv"
PLATE_MAP = "data/raw/plate_map_main.csv"
COUNT = "Nuclei Nuclei Count wv1"
CONTROL = "DMSO"
STRONG = ["EC50", "EC90"]
METRIC, DRAWS, SEED, ALPHA = "pearson", 2000, 42, 0.05
REPLICATES = 4
INTERVAL = (0.025, 0.975)
PROFILE_TOLERANCE = 1e-6
NO_SEPARATION = 0.5
DPI = 140
ALL_DOSES, STRONG_DOSES = "усі дози", "лише EC50 і EC90"
OWN_AXIS = "мінус спільна вісь (без своєї сполуки)"
ACCURACY_PREFIX = "accuracy "
FIGURE_READING = (
    "<p>Точка — оцінка, смуга — 95 % інтервал (бутстреп по умовах), червона риска — поріг,"
    " вище якого результат рідко виходить випадково.</p>"
)
CSS = (
    "<style>body{font:16px/1.55 -apple-system,'Segoe UI',sans-serif;max-width:1000px;"
    "margin:2rem auto;padding:0 1.2rem;color:#1c2430}h2{margin-top:2.2rem;"
    "border-bottom:2px solid #d5dbe3;padding-bottom:.3rem}table{border-collapse:collapse;"
    "font-size:.88rem;margin:.8rem 0}th,td{border:1px solid #d5dbe3;padding:.3rem .55rem;"
    "text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eef2f6}"
    "img{max-width:100%}.note{background:#fff6dc;border-left:4px solid #d9a400;"
    "padding:.5rem .9rem}.key{background:#e8f3ea;border-left:4px solid #3c8a4e;"
    "padding:.6rem 1rem}</style>"
)


@dataclass(frozen=True)
class Plate:
    """The main-task plate on the scales the checks use.

    Attributes:
        profiles: condition profiles of the latest run on the pooled scale.
        pooled: every well on the same pooled scale.
        official: every well as the official z-score against the control wells.
        treated: which wells are not controls.
        labels: condition, compound and dose of every treated well.
        log_count: logarithm of the cell count of every well.
    """

    profiles: pd.DataFrame
    pooled: pd.DataFrame
    official: pd.DataFrame
    treated: pd.Series
    labels: pd.DataFrame
    log_count: pd.Series


def load_plate() -> Plate:
    """Read the wells and put them on the pooled and the official scale.

    Raises:
        ValueError: the well-level pooled scale does not reproduce the run's profiles.
    """
    profiles = pd.read_csv(RUN + "tables/profiles-pooled.csv", index_col=0)
    raw, plate = pd.read_csv(RAW), pd.read_csv(PLATE_MAP)
    raw = raw.assign(well_id=raw.Row + raw.Column.astype(str).str.zfill(2))
    wells = raw.merge(
        plate[["well_id", "condition_id", "compound_id", "dose"]], on="well_id"
    ).set_index("well_id")
    values = wells[list(profiles.columns)].astype(float)
    control = wells.condition_id.eq(CONTROL)
    # why: the same scale as profiles-pooled.csv, but kept per well.
    residual = values - values.groupby(wells.condition_id).transform("mean")
    pooled_sd = np.sqrt((residual**2).sum() / (len(values) - wells.condition_id.nunique()))
    pooled = (values - values[control].mean()) / pooled_sd
    check = pooled.groupby(wells.condition_id).mean().loc[profiles.index]
    if not np.allclose(check, profiles, atol=PROFILE_TOLERANCE):
        raise ValueError("well-level scale does not reproduce profiles-pooled.csv")
    treated = ~control
    return Plate(
        profiles=profiles,
        pooled=pooled,
        official=(values - values[control].mean()) / values[control].std(ddof=0),
        treated=treated,
        labels=wells.loc[treated, ["condition_id", "compound_id", "dose"]],
        log_count=np.log(wells[COUNT].astype(float)),
    )


def strong_conditions(profiles: pd.DataFrame) -> list[str]:
    """Names of the conditions at the strong doses."""
    return [name for name in profiles.index if name.split()[-1] in STRONG]


def remove_direction(frame: pd.DataFrame, direction: np.ndarray) -> pd.DataFrame:
    """Subtract from every row its projection on a direction."""
    unit = direction / np.linalg.norm(direction)
    return frame - np.outer(frame.to_numpy() @ unit, unit)


def without_shared_axis(plate: Plate, frame: pd.DataFrame) -> pd.DataFrame:
    """Remove one axis from every well: the mean unit direction of the strong profiles."""
    strong = plate.profiles.loc[strong_conditions(plate.profiles)]
    return remove_direction(frame, shared_direction(strong))


def without_own_axis(plate: Plate, frame: pd.DataFrame) -> pd.DataFrame:
    """As in the pipeline: each compound loses the axis defined by the other compounds."""
    parts = []
    for compound, rows in frame.groupby(plate.labels.compound_id.loc[frame.index]):
        others = [
            name for name in strong_conditions(plate.profiles) if not name.startswith(compound)
        ]
        parts.append(remove_direction(rows, shared_direction(plate.profiles.loc[others])))
    return pd.concat(parts).loc[frame.index]


def without_first_component(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove the direction of the largest variation among the given wells."""
    centred = frame - frame.mean()
    _, _, components = np.linalg.svd(centred.to_numpy(), full_matrices=False)
    return remove_direction(centred, components[0])


def without_count(plate: Plate, frame: pd.DataFrame) -> pd.DataFrame:
    """Remove, per feature, the part explained by log cell count.

    The slope is fitted on every well of the plate (controls included) without using
    compound labels.
    """
    x = plate.log_count - plate.log_count.mean()
    slope = plate.pooled.apply(lambda column: np.polyfit(x, column, 1)[0])
    return frame - np.outer(x.loc[frame.index], slope)


def variants(plate: Plate) -> dict[str, Callable[[], pd.DataFrame]]:
    """Every way the treated wells are prepared before the test, by its name on the page."""

    def pooled() -> pd.DataFrame:
        """Treated wells on the pooled scale, untouched."""
        return plate.pooled[plate.treated]

    return {
        "офіційний z (як у пайплайні)": lambda: plate.official[plate.treated],
        "стійка шкала, без змін": pooled,
        "мінус спільна вісь (одна для всіх)": lambda: without_shared_axis(plate, pooled()),
        OWN_AXIS: lambda: without_own_axis(plate, pooled()),
        "мінус перша головна компонента": lambda: without_first_component(pooled()),
        "мінус залежність від кількості клітин": lambda: without_count(plate, pooled()),
        "мінус кількість клітин і спільна вісь": lambda: without_shared_axis(
            plate, without_count(plate, pooled())
        ),
    }


def scopes(labels: pd.DataFrame) -> dict[str, pd.Index]:
    """The sets of wells the test is run on."""
    return {ALL_DOSES: labels.index, STRONG_DOSES: labels.index[labels.dose.isin(STRONG)]}


def bootstrap(
    similarity: pd.DataFrame,
    compounds: pd.Series,
    conditions: pd.Series,
    by_condition: bool,
    generator: np.random.Generator,
) -> np.ndarray:
    """Percentile interval of the cross-dose AUC: resample conditions, or wells inside them.

    Copies of one condition (or one well) form same-condition pairs, which the statistic
    ignores, so duplicates never count as evidence.
    """
    position = pd.Series(np.arange(len(conditions)), index=conditions.to_numpy())
    names = conditions.unique()
    draws = []
    while len(draws) < DRAWS:
        if by_condition:
            chosen = generator.choice(names, len(names))
            picked = np.concatenate([position[[name]].to_numpy() for name in chosen])
        else:
            picked = np.concatenate(
                [generator.choice(position[[name]].to_numpy(), REPLICATES) for name in names]
            )
        table = pair_table(
            similarity.iloc[picked, picked], compounds.iloc[picked], conditions.iloc[picked]
        )
        if {"same compound, other dose", "other compound"} <= set(table.kind):
            draws.append(separation_auc(table))
    return np.quantile(draws, INTERVAL)


def variant_row(plate: Plate, scope: str, name: str, frame: pd.DataFrame) -> dict[str, object]:
    """The test, its null, both intervals and the classification for one variant."""
    index = frame.index
    compounds, conditions = (
        plate.labels.compound_id.loc[index],
        plate.labels.condition_id.loc[index],
    )
    similarity = well_similarity(frame, METRIC)
    auc = separation_auc(pair_table(similarity, compounds, conditions))
    null = separation_null(similarity, compounds, conditions, DRAWS, SEED)
    # why: one generator for both intervals, conditions first, so the draws are reproducible.
    generator = np.random.default_rng(SEED)
    by_condition = bootstrap(similarity, compounds, conditions, True, generator)
    by_well = bootstrap(similarity, compounds, conditions, False, generator)
    predicted = classify_wells(frame, compounds, conditions, LEAVE_CONDITION, METRIC)
    per_compound = predicted.groupby("compound_id").correct
    return {
        "scope": scope,
        "variant": name,
        "wells": len(frame),
        "conditions": conditions.nunique(),
        "auc_cross_dose": auc,
        "ci_low_conditions": by_condition[0],
        "ci_high_conditions": by_condition[1],
        "ci_low_wells": by_well[0],
        "ci_high_wells": by_well[1],
        "null_threshold": float(np.quantile(null, 1 - ALPHA)),
        "p_value": empirical_p_value(auc, null),
        "accuracy_other_doses": float(predicted.correct.mean()),
        "accuracy_chance": 1 / compounds.nunique(),
        **{f"{ACCURACY_PREFIX}{c}": float(g.mean()) for c, g in per_compound},
    }


def run_checks(plate: Plate) -> pd.DataFrame:
    """Every variant on every scope."""
    rows = []
    for scope, index in scopes(plate.labels).items():
        for name, build in variants(plate).items():
            rows.append(variant_row(plate, scope, name, build().loc[index]))
    return pd.DataFrame(rows)


def draw_checks(summary: pd.DataFrame) -> None:
    """The estimate, its interval and the chance threshold of every variant, per scope."""
    figure, panels = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for axes, (scope, block) in zip(panels, summary.groupby("scope", sort=False), strict=True):
        position = np.arange(len(block))[::-1]
        axes.axvline(NO_SEPARATION, color="#9aa3b0", lw=1, ls="--")
        axes.errorbar(
            block.auc_cross_dose,
            position,
            xerr=[
                block.auc_cross_dose - block.ci_low_conditions,
                block.ci_high_conditions - block.auc_cross_dose,
            ],
            fmt="o",
            color="#3b7dd8",
            ecolor="#9cbbe8",
            elinewidth=5,
            capsize=0,
            label="оцінка і 95 % інтервал (бутстреп по умовах)",
        )
        axes.scatter(
            block.null_threshold,
            position,
            marker="|",
            s=260,
            color="#c0392b",
            label="поріг випадковості (95 %)",
        )
        axes.set_yticks(position, block.variant, fontsize=9)
        axes.set_xlim(0.0, 1.0)
        axes.set_xlabel("частка пар, де «своя сполука, інша доза» схожіша за чужу")
        axes.set_title(f"{scope} ({int(block.conditions.iloc[0])} умов)", fontsize=11)
    handles, names = panels[0].get_legend_handles_labels()
    figure.legend(handles, names, frameon=False, fontsize=9, loc="upper center", ncol=2)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(OUT + "separability-checks.png", dpi=DPI)
    plt.close(figure)


def own_axis_auc(plate: Plate, owner: pd.Series, index: pd.Index) -> float:
    """Cross-dose AUC after each (possibly shuffled) compound loses the others' axis."""
    frame, condition = plate.pooled.loc[index], plate.labels.condition_id.loc[index]
    compound = condition.map(owner)
    parts = []
    for name, rows in frame.groupby(compound):
        others = [c for c in strong_conditions(plate.profiles) if owner[c] != name]
        parts.append(remove_direction(rows, shared_direction(plate.profiles.loc[others])))
    cleaned = pd.concat(parts).loc[index]
    similarity = np.corrcoef(cleaned.to_numpy())
    left, right = np.triu_indices(len(index), k=1)
    same_condition = condition.to_numpy()[left] == condition.to_numpy()[right]
    same_compound = compound.to_numpy()[left] == compound.to_numpy()[right]
    inside = similarity[left, right][same_compound & ~same_condition]
    outside = similarity[left, right][~same_compound]
    return float((inside[:, None] > outside[None, :]).mean())


def own_axis_null(plate: Plate) -> pd.DataFrame:
    """A null for the own-axis variant that repeats the processing with shuffled names.

    That variant removes a different direction from each compound, so wells of one compound
    are processed alike and may look alike for that reason alone. The ordinary permutation
    shuffles names after the processing and cannot see it. Here the names are shuffled first
    and the processing is repeated with the shuffled names.
    """
    labels = plate.labels
    true_owner = labels.drop_duplicates("condition_id").set_index("condition_id").compound_id
    rows = []
    for scope, index in scopes(labels).items():
        used = true_owner[labels.condition_id.loc[index].unique()]
        generator = np.random.default_rng(SEED)
        observed = own_axis_auc(plate, true_owner, index)
        null = np.empty(DRAWS)
        for draw in range(DRAWS):
            shuffled = pd.Series(generator.permutation(used.to_numpy()), index=used.index)
            # why: conditions outside the scope get a name no compound has
            owner = shuffled.reindex(true_owner.index).fillna("-")
            null[draw] = own_axis_auc(plate, owner, index)
        rows.append(
            {
                "scope": scope,
                "auc_cross_dose": observed,
                "null_median": float(np.median(null)),
                "null_threshold": float(np.quantile(null, 1 - ALPHA)),
                "p_value": empirical_p_value(observed, np.sort(null)),
            }
        )
    return pd.DataFrame(rows)


def table(header: list[str], body: list[list[object]]) -> str:
    """An HTML table; header cells are escaped, body cells are taken as written."""
    head = "".join(f"<th>{html.escape(str(cell))}</th>" for cell in header)
    lines = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in line) + "</tr>" for line in body
    )
    return f"<table><tr>{head}</tr>{lines}</table>"


def scope_table(summary: pd.DataFrame, scope: str) -> str:
    """Every variant of one scope as HTML."""
    compounds = [c for c in summary.columns if c.startswith(ACCURACY_PREFIX)]
    header = [
        "Що зроблено з даними",
        "Частка пар",
        "95 % інтервал (по умовах)",
        "95 % інтервал (по лунках)",
        "Поріг випадковості",
        "p",
        "Вгадано сполуку",
        *(c.replace(ACCURACY_PREFIX, "") for c in compounds),
    ]
    body = [
        [
            html.escape(r["variant"]),
            f"<b>{r['auc_cross_dose']:.2f}</b>",
            f"{r['ci_low_conditions']:.2f} – {r['ci_high_conditions']:.2f}",
            f"{r['ci_low_wells']:.2f} – {r['ci_high_wells']:.2f}",
            f"{r['null_threshold']:.2f}",
            f"{r['p_value']:.2f}",
            f"{100 * r['accuracy_other_doses']:.0f} %",
            *(f"{100 * r[c]:.0f} %" for c in compounds),
        ]
        for r in summary[summary.scope == scope].to_dict("records")
    ]
    return table(header, body)


def scope_size(summary: pd.DataFrame, scope: str) -> tuple[int, int]:
    """Conditions and wells of a scope."""
    first = summary[summary.scope == scope].iloc[0]
    return int(first.conditions), int(first.wells)


def tests_section(summary: pd.DataFrame, plate_wells: int, notes: Notes) -> str:
    """What was tested, both scopes and how to read the variants."""
    chance = 100 * float(summary.accuracy_chance.iloc[0])
    all_conditions, all_wells = scope_size(summary, ALL_DOSES)
    strong_conditions_count, strong_wells = scope_size(summary, STRONG_DOSES)
    return f"""<h2>Що перевіряли</h2>
<p>Той самий тест, що в основному завданні (<code>analysis/separability.py</code>): беремо всі
пари оброблених лунок і питаємо, як часто лунка тієї самої сполуки на <i>іншій дозі</i>
схожіша (кореляція Пірсона профілів) за лунку чужої сполуки. 0,5 — розрізнення немає, 1 —
повне. Порівняння саме між дозами, бо реплікати однієї умови стоять в одному рядку планшета і
схожі ще й через це. «Вгадано сполуку» — частка лунок, які найближчі до своєї сполуки, коли
їхню власну умову сховано; випадково це {chance:.0f} %.</p>
{notes.text("objections")}
<img src='separability-checks.png' alt='Частка пар з інтервалами для семи варіантів обробки'>
{notes.text("figure_reading", default=FIGURE_READING)}
<h2>Усі дози ({all_conditions} умов, {all_wells} лунок)</h2>
{scope_table(summary, ALL_DOSES)}
<h2>Лише EC50 і EC90 ({strong_conditions_count} умов, {strong_wells} лунки)</h2>
{notes.text("strong_doses")}
{scope_table(summary, STRONG_DOSES)}
<h2>Як читати варіанти</h2>
<ul>
<li><b>Спільна вісь (одна для всіх)</b> — середній напрямок профілів усіх EC50 і EC90; з
кожної лунки віднімається її проєкція на нього.</li>
<li><b>Перша головна компонента</b> — напрямок найбільшої мінливості серед оброблених
лунок.</li>
<li><b>Залежність від кількості клітин</b> — для кожної ознаки віднімається частина, що
лінійно пояснюється логарифмом кількості клітин у лунці (оцінено по всіх {plate_wells} лунках,
без назв сполук).</li>
<li><b>Спільна вісь без своєї сполуки</b> — як у пайплайні: для кожної сполуки вісь будується
з решти трьох.</li>
</ul>"""


def strict_section(strict: pd.DataFrame, values: dict[str, object], notes: Notes) -> str:
    """The own-axis variant against the null that repeats its processing."""
    heading = notes.text(
        "own_axis_heading", default="Суворий тест для варіанта «без своєї сполуки»"
    )
    body = [
        [
            html.escape(scope),
            f"{r.auc_cross_dose:.2f}",
            f"{r.null_median:.2f}",
            f"{r.null_threshold:.2f}",
            f"{r.p_value:.2f}",
        ]
        for scope, r in strict.iterrows()
    ]
    header = ["Дози", "Частка пар, справжні назви", "Медіана на переставлених", "Поріг (95 %)", "p"]
    return f"""<h2>{heading}</h2>
{notes.text("own_axis", **values)}
{table(header, body)}
{notes.text("own_axis_reading", **values)}"""


def closing_section(values: dict[str, object], notes: Notes) -> str:
    """Conclusions, limits and the files."""
    return f"""<h2>Що з цього випливає</h2>
{notes.text("conclusions", **values)}
<p class='note'><b>Обмеження.</b> Один планшет, 12 умов, технічні реплікати. Умова займає один
рядок, тому різниця між умовами не відокремлюється від різниці між рядками. На EC50 і EC90
різних перестановок назв лише 105, тож p там грубе. Третій крок завдання — порівняння сполук
на рівній силі ефекту замість рівної номінальної дози — не робився.</p>
<p>Файли: <a href='separability-checks.csv'>усі варіанти</a> ·
<a href='separability-checks-own-axis-null.csv'>суворий тест для варіанта «без своєї
сполуки»</a> · скрипт <code>research/separability_checks.py</code> (повний запуск — кілька
хвилин)</p>"""


def render_page(summary: pd.DataFrame, honest: pd.DataFrame, plate_wells: int) -> str:
    """The whole page from the two result tables."""
    notes = Notes("separability-checks")
    others = summary[summary.variant != OWN_AXIS]
    strict = honest.set_index("scope")
    values = {
        "others_auc_min": others.auc_cross_dose.min(),
        "others_auc_max": others.auc_cross_dose.max(),
        "others_p_min": others.p_value.min(),
        "official": summary[summary.scope == ALL_DOSES].iloc[0],
        "own": summary[summary.variant == OWN_AXIS].set_index("scope"),
        "strict": strict,
    }
    title = notes.text("title", default="Розрізнення сполук між дозами: перевірки стійкості")
    return f"""<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'><title>{title}</title>
{CSS}</head><body>
{BACK_LINK}
<h1>{title}</h1>
{notes.text("summary", **values)}
{tests_section(summary, plate_wells, notes)}
{strict_section(strict, values, notes)}
{closing_section(values, notes)}
</body></html>"""


def main() -> None:
    """Run the checks, draw the figure and write the page."""
    configure_logging()
    plate = load_plate()
    summary = run_checks(plate)
    summary.round(4).to_csv(OUT + "separability-checks.csv", index=False)
    draw_checks(summary)
    shown = summary.drop(columns=["wells", "conditions", "accuracy_chance"])
    logger.info("%s", shown.round(3).to_string())
    honest = own_axis_null(plate)
    honest.round(4).to_csv(OUT + "separability-checks-own-axis-null.csv", index=False)
    logger.info("%s", honest.round(3).to_string())
    write_text("separability-checks.html", render_page(summary, honest, len(plate.pooled)))


if __name__ == "__main__":
    main()
