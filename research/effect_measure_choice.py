"""One-off: do the effect measures agree, and which one do we report? Writes runs/research/.

Run from the repository root after ``make reproduce``:
    uv run python -m research.effect_measure_choice
"""

import html
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from research.common import BACK_LINK, OUT, Notes, configure_logging, write_text

logger = logging.getLogger(__name__)

RUN = "runs/enamine-4t1/compare/latest/tables/"
PAGE = "effect-measure-choice"
TITLE = "Міра відмінності від контролю: чому саме ця"
CONTROL = "DMSO"
#: Plate design: twelve treated conditions and the control, four wells each.
CONDITIONS, REPLICATES = 13, 4
P_FEATURE = 0.01
OFFICIAL, POOLED, BREADTH = "effect_rms", "effect_rms_pooled", "share_changed_percent"
#: The two doses of one compound that are set side by side under every measure.
DOSE_PAIR = ["Cmpd 3 EC50", "Cmpd 3 EC90"]
NAMES = {
    OFFICIAL: "RMS z (офіційна, warm-up)",
    "effect_median_abs": "медіана |z|",
    "effect_group_balanced": "RMS, збалансований по каналах",
    POOLED: "RMS на розкиді по реплікатах",
    BREADTH: "частка змінених ознак, %",
}
COLUMNS = list(NAMES)
CSS = (
    "<style>body{font:16px/1.55 -apple-system,'Segoe UI',sans-serif;max-width:980px;"
    "margin:2rem auto;padding:0 1.2rem;color:#1c2430}h2{margin-top:2.2rem;"
    "border-bottom:2px solid #d5dbe3;padding-bottom:.3rem}table{border-collapse:collapse;"
    "font-size:.9rem;margin:.8rem 0}th,td{border:1px solid #d5dbe3;padding:.3rem .6rem;"
    "text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eef2f6}"
    ".note{background:#fff6dc;border-left:4px solid #d9a400;padding:.5rem .9rem}"
    ".key{background:#e8f3ea;border-left:4px solid #3c8a4e;padding:.6rem 1rem}"
    ".low{color:#8a93a0}</style>"
)
PAGE_HEAD = (
    f"<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'><title>{TITLE}</title>{CSS}"
    f"</head><body>\n{BACK_LINK}\n<h1>{TITLE}</h1>"
)


@dataclass(frozen=True)
class Comparison:
    """Everything the page shows.

    Attributes:
        measures: one row per treated condition, one column per measure.
        ranks: place of each condition under each measure, ``<measure>_rank`` columns.
        agreement: Spearman correlation between the measures.
        typical: median over conditions of the leave-one-control-well-out ratio, per measure.
        worst: the largest such ratio, per measure.
        critical: two-sample t value above which a feature counts as changed.
        threshold: noise threshold of the pooled measure.
        features: number of features in a profile.
    """

    measures: pd.DataFrame
    ranks: pd.DataFrame
    agreement: pd.DataFrame
    typical: dict[str, float]
    worst: dict[str, float]
    critical: float
    threshold: float
    features: int


def compare_measures() -> Comparison:
    """Read the latest main-task tables, put the measures side by side and write the CSVs."""
    measures = pd.read_csv(RUN + "effect-measures.csv", index_col=0).drop(index=CONTROL)
    profiles = pd.read_csv(RUN + "profiles-pooled.csv", index_col=0)
    profiles = profiles.drop(index=CONTROL, errors="ignore")
    significance = pd.read_csv(RUN + "effect-significance-pooled.csv").set_index("condition_id")
    sensitivity = pd.read_csv(RUN + "control-sensitivity.csv")
    # why: a pooled z divided by sqrt(1/n + 1/n) is a two-sample t statistic with the pooled
    # degrees of freedom, so "changed" has the same meaning for every feature and condition.
    critical = stats.t.ppf(1 - P_FEATURE / 2, CONDITIONS * (REPLICATES - 1))
    changed = (profiles / np.sqrt(2 / REPLICATES)).abs() > critical
    measures[BREADTH] = 100 * changed.mean(axis=1)
    measures["above_noise_pooled"] = significance.above_noise.reindex(measures.index)
    ranks = measures[COLUMNS].rank(ascending=False).astype(int).add_suffix("_rank")
    measures.join(ranks).round(3).to_csv(OUT + "effect-measures-compared.csv")
    agreement = measures[COLUMNS].corr(method="spearman")
    agreement.round(3).to_csv(OUT + "effect-measures-rank-agreement.csv")
    ratio = {
        column: sensitivity.groupby("condition_id")[column].agg(lambda v: v.max() / v.min())
        for column in (OFFICIAL, POOLED)
    }
    return Comparison(
        measures=measures,
        ranks=ranks,
        agreement=agreement,
        # why: the pipeline reports the median over conditions; the worst one is shown too
        typical={column: float(value.median()) for column, value in ratio.items()},
        worst={column: float(value.max()) for column, value in ratio.items()},
        critical=float(critical),
        threshold=float(significance.null_threshold.iloc[0]),
        features=profiles.shape[1],
    )


def table(header: list[str], body: list[list[str]]) -> str:
    """An HTML table; header cells are escaped, body cells are taken as HTML."""
    head = "".join(f"<th>{html.escape(str(cell))}</th>" for cell in header)
    lines = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in line) + "</tr>" for line in body
    )
    return f"<table><tr>{head}</tr>{lines}</table>"


def measure_cell(row: pd.Series, column: str, ranks: pd.DataFrame) -> str:
    """A measure's value with the condition's place under that measure in brackets."""
    digits = 0 if column == BREADTH else 2
    place = int(ranks.loc[row.name, column + "_rank"])
    return f"{row[column]:.{digits}f} <span class='low'>({place})</span>"


def measures_table(result: Comparison) -> str:
    """All measures for every condition, conditions below the noise threshold marked."""
    below = " <span class='low'>· нижче шуму</span>"
    body = [
        [
            html.escape(name) + ("" if row.above_noise_pooled else below),
            *(measure_cell(row, column, result.ranks) for column in COLUMNS),
        ]
        for name, row in result.measures.iterrows()
    ]
    return table(["Умова", *(NAMES[c] for c in COLUMNS)], body)


def agreement_table(agreement: pd.DataFrame) -> str:
    """Rank correlation between every two measures."""
    body = [
        [html.escape(NAMES[row]), *(f"{agreement.loc[row, c]:.2f}" for c in COLUMNS)]
        for row in COLUMNS
    ]
    return table(["", *(NAMES[c] for c in COLUMNS)], body)


def slide_note(result: Comparison, notes: Notes) -> str:
    """The paragraph for the slide, with the numbers it quotes filled in."""
    measures = result.measures
    off_diagonal = result.agreement.where(~np.eye(len(COLUMNS), dtype=bool))
    return notes.text(
        "slide",
        typical=result.typical,
        worst=result.worst,
        freedom=CONDITIONS * (REPLICATES - 1),
        lowest_agreement=off_diagonal.min().min(),
        threshold=result.threshold,
        above_noise=int(measures.above_noise_pooled.sum()),
        conditions=len(measures),
        features=result.features,
    )


def render_page(result: Comparison, notes: Notes) -> str:
    """The page: the conclusions from the notes, then the tables they rest on."""
    measures, agreement = result.measures, result.agreement
    pair = measures.loc[DOSE_PAIR, COLUMNS]
    pair_body = [
        [html.escape(name), *(f"{row[c]:.2f}" for c in COLUMNS)] for name, row in pair.iterrows()
    ]
    pair_note = notes.text(
        "dose_pair",
        official_ratio=pair[OFFICIAL].iloc[0] / pair[OFFICIAL].iloc[1],
        pooled_ratio=pair[POOLED].iloc[0] / pair[POOLED].iloc[1],
    )
    changed_from = result.critical * np.sqrt(2 / REPLICATES)
    return f"""{PAGE_HEAD}
<h2>Абзац для слайда</h2>
{slide_note(result, notes)}
<h2>П'ять мір поруч</h2>
<p>У дужках — місце умови за цією мірою (1 — найсильніший ефект).</p>
{measures_table(result)}
<p>«Частка змінених ознак» — скільки з {result.features} ознак відрізняються від DMSO за
двовибірковим t-тестом на об'єднаному розкиді при p &lt; {P_FEATURE:g} (|z| &gt;
{changed_from:.2f}); випадково таких було б близько {100 * P_FEATURE:.0f} %. Вона каже,
наскільки <i>широка</i> зміна, а не наскільки сильна.</p>
<h2>Наскільки міри згодні між собою</h2>
<p>Рангова кореляція Спірмена між мірами по {len(measures)} умовах.</p>
{agreement_table(agreement)}
<h2>Cmpd 3: EC50 проти EC90</h2>
{table(["", *(NAMES[c] for c in COLUMNS)], pair_body)}
{pair_note}
<p class='note'><b>Обмеження.</b> Об'єднаний розкид припускає, що розкид між реплікатами
однаковий в усіх умовах; у сильних умовах він може бути більший, і тоді їхній ефект трохи
завищено. Реплікати технічні й стоять в одному рядку планшета, тому поріг шуму відповідає на
питання «більше за розкид між сусідніми лунками», а не «відтвориться на іншому планшеті».
Жодна з п'яти мір не враховує кореляцію ознак.</p>
<p>Файли: <a href='effect-measures-compared.csv'>п'ять мір і місця</a> ·
<a href='effect-measures-rank-agreement.csv'>узгодженість мір</a> ·
<a href='/files/enamine-4t1/compare/latest/tables/control-sensitivity.csv'>чутливість до
контрольної лунки</a> · <a href='/files/docs/methods.md'>методи</a> · скрипт
<code>research/effect_measure_choice.py</code></p>
</body></html>"""


def main() -> None:
    """Compare the measures, write the two tables and the page."""
    configure_logging()
    result = compare_measures()
    write_text(f"{PAGE}.html", render_page(result, Notes(PAGE)))
    logger.info("typical %s, worst %s", result.typical, result.worst)


if __name__ == "__main__":
    main()
