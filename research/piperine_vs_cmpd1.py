"""One-off: Piperine against Cmpd 1 with and without the AGP channel. Writes runs/research/.

Run from the repository root:  uv run python -m research.piperine_vs_cmpd1
Reads profiles-pooled.csv of the latest main-task run.
"""

import html
import itertools
import logging
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from cellpainting.features import parse_feature  # noqa: E402
from research.common import BACK_LINK, OUT, Notes, configure_logging, write_text  # noqa: E402

logger = logging.getLogger(__name__)

RUN = "runs/enamine-4t1/compare/latest/"
PAIR = ("Piperine", "Cmpd 1")
COMPOUNDS = ["Piperine", "Cmpd 1", "Cmpd 2", "Cmpd 3"]
DOSES = ["EC20", "EC50", "EC90"]
#: Doses at which the compounds are compared with each other in the matrices.
STRONG_DOSES = DOSES[1:]
TOP_DOSE = DOSES[-1]
CONTROL = "DMSO"
EXCLUDED_STAIN = "AGP"
CHANGED = 3.0  # |difference| in pooled z above which a feature counts as different
TOP = 20
Q_LEVEL = 0.05
Q_SHOWN_FROM = 0.001
RAW = "data/main-task/CP_4T1summary_by_well_raw_data_main_task.csv"
PLATE_MAP = "data/raw/plate_map_main.csv"
STAINS = {"DNA": "ДНК", "ER": "ER", "RNA": "РНК", "AGP": "AGP", "Mito": "мітохондрії"}
DPI = 140
HEAT_RANGE = (0.4, 1.0)
DARK_TEXT_FROM = 0.75
AXIS_MARGIN = 1.08
PAIR_COLORS = ("#3b7dd8", "#2f9e5b")
CSS = (
    "<style>body{font:16px/1.55 -apple-system,'Segoe UI',sans-serif;max-width:980px;"
    "margin:2rem auto;padding:0 1.2rem;color:#1c2430}h2{margin-top:2.2rem;"
    "border-bottom:2px solid #d5dbe3;padding-bottom:.3rem}table{border-collapse:collapse;"
    "font-size:.9rem;margin:.8rem 0}th,td{border:1px solid #d5dbe3;padding:.3rem .6rem;"
    "text-align:right}th:first-child,td:first-child,.l{text-align:left}th{background:#eef2f6}"
    "img{max-width:100%}.note{background:#fff6dc;border-left:4px solid #d9a400;"
    "padding:.5rem .9rem}.key{background:#e8f3ea;border-left:4px solid #3c8a4e;"
    "padding:.5rem .9rem}</style>"
)


@dataclass(frozen=True)
class Inputs:
    """What the study reads from the latest main-task run.

    Attributes:
        profiles: condition profiles on the pooled scale, conditions by features.
        counts: the shared-axis table, used for the cell count per condition.
        threshold: noise threshold of the pooled effect strength.
        stain: stain of every feature.
        agp: features of the excluded channel.
        rest: all other features.
    """

    profiles: pd.DataFrame
    counts: pd.DataFrame
    threshold: float
    stain: pd.Series
    agp: pd.Index
    rest: pd.Index


def cosine(a: pd.Series, b: pd.Series) -> float:
    """Cosine between two profiles."""
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def rms(a: pd.Series) -> float:
    """Root mean square of a profile."""
    return float(np.sqrt(np.mean(np.square(a))))


def load_inputs() -> Inputs:
    """Read the profiles, the noise threshold and the stain of every feature."""
    profiles = pd.read_csv(RUN + "tables/profiles-pooled.csv", index_col=0)
    significance = pd.read_csv(RUN + "tables/effect-significance-pooled.csv")
    counts = pd.read_csv(RUN + "tables/shared-axis.csv").set_index("condition_id")
    stain = pd.Series({name: parse_feature(name).stain for name in profiles.columns})
    return Inputs(
        profiles=profiles,
        counts=counts,
        threshold=float(significance.null_threshold.iloc[0]),
        stain=stain,
        agp=stain.index[stain == EXCLUDED_STAIN],
        rest=stain.index[stain != EXCLUDED_STAIN],
    )


def dose_summary(inputs: Inputs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Likeness of the pair at every dose, and the per-feature values behind it."""
    agp, rest = inputs.agp, inputs.rest
    rows, features = [], []
    for dose in DOSES:
        a, b = (inputs.profiles.loc[f"{name} {dose}"] for name in PAIR)
        diff = a - b
        percent = inputs.counts.count_percent_of_control
        rows.append(
            {
                "dose": dose,
                "cosine_all": cosine(a, b),
                "cosine_without_agp": cosine(a[rest], b[rest]),
                "cosine_agp_only": cosine(a[agp], b[agp]),
                "difference_rms_all": rms(diff),
                "difference_rms_without_agp": rms(diff[rest]),
                "difference_rms_agp_only": rms(diff[agp]),
                "features_different_without_agp": int((diff[rest].abs() > CHANGED).sum()),
                "features_different_agp": int((diff[agp].abs() > CHANGED).sum()),
                "count_percent_piperine": percent[f"{PAIR[0]} {dose}"],
                "count_percent_cmpd1": percent[f"{PAIR[1]} {dose}"],
            }
        )
        features.append(
            pd.DataFrame(
                {
                    "dose": dose,
                    "feature": a.index,
                    "stain": inputs.stain.to_numpy(),
                    "piperine_z": a.to_numpy(),
                    "cmpd1_z": b.to_numpy(),
                    "difference": diff.to_numpy(),
                }
            )
        )
    return pd.DataFrame(rows), pd.concat(features, ignore_index=True)


def all_pairs(inputs: Inputs) -> pd.DataFrame:
    """Cosine of every pair of compounds at the strong doses, with and without AGP."""
    profiles, rest = inputs.profiles, inputs.rest
    return pd.DataFrame(
        [
            {
                "dose": dose,
                "pair": f"{x} — {y}",
                "cosine_all": cosine(profiles.loc[f"{x} {dose}"], profiles.loc[f"{y} {dose}"]),
                "cosine_without_agp": cosine(
                    profiles.loc[f"{x} {dose}", rest], profiles.loc[f"{y} {dose}", rest]
                ),
            }
            for dose in STRONG_DOSES
            for x, y in itertools.combinations(COMPOUNDS, 2)
        ]
    )


def cosine_matrix(profiles: pd.DataFrame, conditions: list[str], columns: pd.Index) -> pd.DataFrame:
    """Cosine between the given conditions over the given features."""
    block = profiles.loc[conditions, columns]
    unit = block.div(np.linalg.norm(block, axis=1), axis=0)
    return pd.DataFrame(unit.to_numpy() @ unit.to_numpy().T, index=conditions, columns=conditions)


def draw_matrices(matrix_rest: pd.DataFrame, matrix_all: pd.DataFrame) -> None:
    """Two cosine heatmaps side by side: without AGP and with every feature."""
    strong = list(matrix_rest.index)
    heat, axes_pair = plt.subplots(1, 2, figsize=(13.5, 6))
    titled = (
        (matrix_rest, f"без AGP ({matrix_rest.attrs['features']} ознак)"),
        (matrix_all, f"усі ознаки ({matrix_all.attrs['features']})"),
    )
    for axes, (matrix, name) in zip(axes_pair, titled, strict=True):
        image = axes.imshow(matrix, cmap="viridis", vmin=HEAT_RANGE[0], vmax=HEAT_RANGE[1])
        axes.set_xticks(range(len(strong)), strong, rotation=60, ha="right", fontsize=8)
        axes.set_yticks(range(len(strong)), strong, fontsize=8)
        for i, j in itertools.product(range(len(strong)), repeat=2):
            value = matrix.iat[i, j]
            colour = "black" if value > DARK_TEXT_FROM else "white"
            axes.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color=colour)
        axes.axhline(len(COMPOUNDS) - 0.5, color="white", lw=2)
        axes.axvline(len(COMPOUNDS) - 0.5, color="white", lw=2)
        axes.set_title(f"Косинус між профілями, {name}", fontsize=11)
    heat.colorbar(image, ax=axes_pair, fraction=0.02, label="косинус")
    heat.savefig(OUT + "cosine-without-agp.png", dpi=DPI, bbox_inches="tight")
    plt.close(heat)


def load_wells() -> pd.DataFrame:
    """Raw per-well values with the condition of every well."""
    raw, plate = pd.read_csv(RAW), pd.read_csv(PLATE_MAP)
    raw = raw.assign(well_id=raw.Row + raw.Column.astype(str).str.zfill(2))
    return raw.merge(plate[["well_id", "condition_id"]], on="well_id")


def differential_features(inputs: Inputs) -> tuple[pd.DataFrame, int]:
    """Every non-AGP feature at the top dose, ordered by how much it separates the pair.

    Returns:
        The table and the degrees of freedom of its t-test.
    """
    profiles, rest = inputs.profiles, inputs.rest
    wells = load_wells()
    means = wells.groupby("condition_id")[list(rest)].mean()
    sizes = wells.condition_id.value_counts()
    # why: a percent change means nothing for a signed quantity such as skewness, whose control
    # mean sits near zero; it is reported only where every well of the feature is positive.
    positive = (wells[list(rest)] > 0).all()
    freedom = len(wells) - sizes.size
    first, second = f"{PAIR[0]} {TOP_DOSE}", f"{PAIR[1]} {TOP_DOSE}"
    # why: the profiles are differences of means in units of the pooled replicate SD, so their
    # difference divided by sqrt(1/n1 + 1/n2) is a two-sample t statistic with pooled variance.
    gap = (profiles.loc[first] - profiles.loc[second])[rest]
    t_value = gap / np.sqrt(1 / sizes[first] + 1 / sizes[second])
    p_value = pd.Series(2 * stats.t.sf(t_value.abs(), freedom), index=rest)
    percent = {
        name: (100 * (means.loc[name] / means.loc[CONTROL] - 1)).where(positive).to_numpy()
        for name in (first, second)
    }
    table = pd.DataFrame(
        {
            "feature": rest,
            "stain": inputs.stain[rest].to_numpy(),
            "piperine_z": profiles.loc[first, rest].to_numpy(),
            "cmpd1_z": profiles.loc[second, rest].to_numpy(),
            "difference_z": gap.to_numpy(),
            "dmso_mean": means.loc[CONTROL].to_numpy(),
            "piperine_mean": means.loc[first].to_numpy(),
            "cmpd1_mean": means.loc[second].to_numpy(),
            "piperine_percent_of_dmso": percent[first],
            "cmpd1_percent_of_dmso": percent[second],
            "t": t_value.to_numpy(),
            "p_value": p_value.to_numpy(),
            "q_value": stats.false_discovery_control(p_value.to_numpy(), method="bh"),
        }
    )
    table = table.reindex(table.difference_z.abs().sort_values(ascending=False).index)
    table.insert(0, "rank", range(1, len(table) + 1))
    return table, freedom


def draw_leading(leading: pd.DataFrame) -> None:
    """Bars of both compounds for the features that separate them most."""
    bars, axis = plt.subplots(figsize=(9, 0.36 * TOP + 1.4))
    position = np.arange(TOP)[::-1]
    first, second = (f"{name} {TOP_DOSE}" for name in PAIR)
    axis.barh(position + 0.2, leading.piperine_z, height=0.38, color=PAIR_COLORS[0], label=first)
    axis.barh(position - 0.2, leading.cmpd1_z, height=0.38, color=PAIR_COLORS[1], label=second)
    names = [
        f"{name}  [{STAINS.get(kind, kind)}]"
        for name, kind in zip(leading.feature, leading.stain, strict=True)
    ]
    axis.set_yticks(position, names, fontsize=8)
    axis.axvline(0, color="#555", lw=0.8)
    axis.set_xlabel("z відносно DMSO (розкид, об'єднаний по реплікатах)")
    axis.set_title(
        f"Топ-{TOP} ознак, що різнять {PAIR[0]} і {PAIR[1]} на {TOP_DOSE}, без AGP", fontsize=11
    )
    axis.legend(frameon=False, fontsize=9)
    bars.tight_layout()
    bars.savefig(OUT + "piperine-vs-cmpd1-ec90-differential.png", dpi=DPI)
    plt.close(bars)


def draw_scatter(inputs: Inputs, summary: pd.DataFrame) -> None:
    """One compound against the other, feature by feature, at the strong doses."""
    agp, rest = inputs.agp, inputs.rest
    figure, panels = plt.subplots(1, 2, figsize=(11, 5.2))
    for axes, dose in zip(panels, STRONG_DOSES, strict=True):
        a, b = (inputs.profiles.loc[f"{name} {dose}"] for name in PAIR)
        limit = AXIS_MARGIN * max(a.abs().max(), b.abs().max())
        axes.plot([-limit, limit], [-limit, limit], color="#9aa3b0", lw=1)
        rest_label = f"решта каналів ({len(rest)})"
        axes.scatter(a[rest], b[rest], s=22, color="#3b7dd8", alpha=0.75, label=rest_label)
        axes.scatter(a[agp], b[agp], s=30, color="#e07b1a", label=f"AGP ({len(agp)})")
        axes.set_xlim(-limit, limit)
        axes.set_ylim(-limit, limit)
        axes.set_xlabel(f"{PAIR[0]}, z")
        axes.set_ylabel(f"{PAIR[1]}, z")
        row = summary.set_index("dose").loc[dose]
        axes.set_title(
            f"{dose}: косинус {row.cosine_all:.2f} → без AGP {row.cosine_without_agp:.2f}",
            fontsize=11,
        )
        axes.axhline(0, color="#d5dbe3", lw=0.8)
        axes.axvline(0, color="#d5dbe3", lw=0.8)
        axes.legend(frameon=False, fontsize=9, loc="upper left")
    figure.tight_layout()
    figure.savefig(OUT + "piperine-vs-cmpd1.png", dpi=DPI)
    plt.close(figure)


def table(header: list[str], body: list[list[object]]) -> str:
    """An HTML table; header cells are escaped, body cells are taken as written."""
    head = "".join(f"<th>{html.escape(cell)}</th>" for cell in header)
    lines = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in line) + "</tr>" for line in body
    )
    return f"<table><tr>{head}</tr>{lines}</table>"


def summary_table(summary: pd.DataFrame) -> str:
    """The per-dose likeness of the pair as HTML."""
    header = [
        "Доза",
        "Косинус, усі ознаки",
        "Косинус без AGP",
        "Косинус лише AGP",
        "Різниця (RMS), усі",
        "Різниця без AGP",
        "Різниця лише AGP",
        "Клітин, % DMSO: Piperine / Cmpd 1",
    ]
    body = [
        [
            r.dose,
            f"{r.cosine_all:.2f}",
            f"<b>{r.cosine_without_agp:.2f}</b>",
            f"{r.cosine_agp_only:.2f}",
            f"{r.difference_rms_all:.2f}",
            f"<b>{r.difference_rms_without_agp:.2f}</b>",
            f"{r.difference_rms_agp_only:.2f}",
            f"{r.count_percent_piperine:.0f} / {r.count_percent_cmpd1:.0f}",
        ]
        for r in summary.itertuples()
    ]
    return table(header, body)


def shown_percent(value: float) -> str:
    """A percent change, or a dash where the feature has no meaningful percent."""
    return "—" if pd.isna(value) else f"{value:+.0f} %"


def leading_table(leading: pd.DataFrame) -> str:
    """The features that separate the pair most as HTML."""
    header = [
        "№",
        "Ознака",
        "Канал",
        "Piperine, z",
        "Cmpd 1, z",
        "Різниця, z",
        "Piperine, % від DMSO",
        "Cmpd 1, % від DMSO",
        "q",
    ]
    body = [
        [
            r.rank,
            html.escape(r.feature),
            STAINS.get(r.stain, r.stain),
            f"{r.piperine_z:+.1f}",
            f"{r.cmpd1_z:+.1f}",
            f"<b>{r.difference_z:+.1f}</b>",
            shown_percent(r.piperine_percent_of_dmso),
            shown_percent(r.cmpd1_percent_of_dmso),
            f"{r.q_value:.3f}" if r.q_value >= Q_SHOWN_FROM else "&lt;0,001",
        ]
        for r in leading.itertuples()
    ]
    return table(header, body)


def matrix_table(matrix: pd.DataFrame) -> str:
    """A cosine matrix as HTML."""
    body = [
        [f"<b>{html.escape(name)}</b>", *(f"{value:.2f}" for value in line)]
        for name, line in zip(matrix.index, matrix.to_numpy(), strict=True)
    ]
    return table(["", *matrix.columns], body)


def pairs_table(pairs: pd.DataFrame) -> str:
    """Every pair of compounds at the strong doses as HTML."""
    wide = pairs.pivot(index="pair", columns="dose")
    kinds = ("cosine_all", "cosine_without_agp")
    body = [
        [
            html.escape(name),
            *(f"{wide.loc[name, (kind, dose)]:.2f}" for dose in STRONG_DOSES for kind in kinds),
        ]
        for name in wide.index
    ]
    return table(["Пара", "EC50, усі", "EC50 без AGP", "EC90, усі", "EC90 без AGP"], body)


def likeness_section(inputs: Inputs, summary: pd.DataFrame, notes: Notes) -> str:
    """Opening of the page: what was done and how alike the pair is at every dose."""
    by_dose = summary.set_index("dose")
    values = {
        "ec50": by_dose.loc["EC50"],
        "ec90": by_dose.loc["EC90"],
        "threshold": inputs.threshold,
        "changed": CHANGED,
        "agp_count": len(inputs.agp),
        "rest_count": len(inputs.rest),
    }
    return f"""{notes.text("summary", **values)}
<h2>Що зроблено</h2>
<p>Профілі умов на стійкій шкалі (різниця середніх умови і DMSO, поділена на розкид між
реплікатами, об'єднаний по всіх умовах; {len(inputs.profiles.columns)} ознак без кількості
клітин). З них {len(inputs.agp)} належать каналу AGP, лишається {len(inputs.rest)}. Для кожної
дози пораховано косинус між профілями двох сполук і RMS їхньої різниці: по всіх ознаках, без
AGP і лише по AGP. Поріг шуму {inputs.threshold:.2f} — той самий, що для порівняння умови з
контролем (чотири лунки проти чотирьох).</p>
<img src='piperine-vs-cmpd1.png' alt='Piperine проти Cmpd 1 по ознаках, EC50 і EC90'>
<p>Кожна точка — ознака; на діагоналі обидві сполуки змінюють її однаково. Помаранчеві —
AGP.</p>
{summary_table(summary)}
{notes.text("doses", **values)}"""


def matrices_section(matrix_rest: pd.DataFrame, pairs: pd.DataFrame, notes: Notes) -> str:
    """Cosine between all compounds at the strong doses."""
    return f"""<h2 id='cosine'>Косинусна подібність між усіма сполуками на EC50 і EC90 без
AGP</h2>
<img src='cosine-without-agp.png'
alt='Матриці косинусної подібності без AGP і з усіма ознаками'>
<p>Ліворуч — без AGP, праворуч — з усіма ознаками, для порівняння. Білі лінії відділяють EC50
від EC90. Косинус 1 — профілі однакові за напрямом; сила ефекту на нього не впливає.</p>
{matrix_table(matrix_rest)}
<p>Ті самі пари одним списком (усі ознаки і без AGP):</p>
{pairs_table(pairs)}
{notes.text("pairs")}"""


def differential_section(
    inputs: Inputs, differential: pd.DataFrame, freedom: int, summary: pd.DataFrame, notes: Notes
) -> str:
    """The features that separate the pair at the top dose, the limits and the files."""
    leading = differential.head(TOP)
    by_stain = leading.stain.map(lambda kind: STAINS.get(kind, kind)).value_counts()
    stain_note = ", ".join(f"{name} — {count}" for name, count in by_stain.items())
    significant = int((differential.q_value < Q_LEVEL).sum())
    rest_count = len(inputs.rest)
    return f"""<h2 id='differential'>Топ-{TOP} ознак, що різнять Piperine EC90 і Cmpd 1 EC90,
без AGP</h2>
<img src='piperine-vs-cmpd1-ec90-differential.png'
alt='Топ ознак, що різнять Piperine і Cmpd 1 на EC90'>
{leading_table(leading)}
<p>Ознаки впорядковано за модулем різниці z. «% від DMSO» — зміна середнього по чотирьох
лунках відносно контролю; прочерк стоїть там, де ознака буває від'ємною (асиметрія тощо) і
відсоток не має змісту — сирі середні є у файлі. q — двовибірковий t-тест на об'єднаному
розкиді (4 лунки проти 4, {freedom} ступенів свободи) з поправкою Бенджаміні — Гохберга на
{rest_count} ознак; при q &lt; 0,05 різняться {significant} ознак із {rest_count}. За каналами
серед топ-{TOP}: {stain_note}.</p>
<p>Знак різниці: «+» — у піперину значення вище, ніж у Cmpd 1. Ознака з різницею, але з
однаковим знаком z в обох сполук, означає різну <i>силу</i> тієї самої зміни, а не протилежну
зміну.</p>
{notes.text("limits", ec90=summary.set_index("dose").loc["EC90"])}
<p>Файли: <a href='cosine-without-agp.csv'>косинус без AGP</a> ·
<a href='cosine-all-features.csv'>косинус, усі ознаки</a> ·
<a href='piperine-vs-cmpd1-ec90-differential.csv'>усі {rest_count} ознак на EC90 з різницею і
q</a> · <a href='piperine-vs-cmpd1-summary.csv'>зведення по дозах</a> ·
<a href='piperine-vs-cmpd1-features.csv'>усі ознаки</a> ·
<a href='piperine-vs-cmpd1-all-pairs.csv'>усі пари сполук</a> · скрипт
<code>research/piperine_vs_cmpd1.py</code></p>"""


def main() -> None:
    """Compute the tables, draw the figures and write the page."""
    configure_logging()
    notes = Notes("piperine-vs-cmpd1")
    inputs = load_inputs()
    summary, features = dose_summary(inputs)
    pairs = all_pairs(inputs)
    summary.round(3).to_csv(OUT + "piperine-vs-cmpd1-summary.csv", index=False)
    features.round(3).to_csv(OUT + "piperine-vs-cmpd1-features.csv", index=False)
    pairs.round(3).to_csv(OUT + "piperine-vs-cmpd1-all-pairs.csv", index=False)

    strong = [f"{compound} {dose}" for dose in STRONG_DOSES for compound in COMPOUNDS]
    matrix_rest = cosine_matrix(inputs.profiles, strong, inputs.rest)
    matrix_all = cosine_matrix(inputs.profiles, strong, inputs.profiles.columns)
    matrix_rest.round(3).to_csv(OUT + "cosine-without-agp.csv", index_label="condition_id")
    matrix_all.round(3).to_csv(OUT + "cosine-all-features.csv", index_label="condition_id")
    matrix_rest.attrs["features"] = len(inputs.rest)
    matrix_all.attrs["features"] = len(inputs.profiles.columns)
    draw_matrices(matrix_rest, matrix_all)

    differential, freedom = differential_features(inputs)
    differential.round(4).to_csv(OUT + "piperine-vs-cmpd1-ec90-differential.csv", index=False)
    draw_leading(differential.head(TOP))
    draw_scatter(inputs, summary)

    title = "Piperine і Cmpd 1 без каналу AGP"
    page = f"""<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'><title>{title}</title>
{CSS}</head><body>
{BACK_LINK}
<h1>{title}</h1>
{likeness_section(inputs, summary, notes)}
{matrices_section(matrix_rest, pairs, notes)}
{differential_section(inputs, differential, freedom, summary, notes)}
</body></html>"""
    write_text("piperine-vs-cmpd1.html", page)
    logger.info("wrote %spiperine-vs-cmpd1.html", OUT)


if __name__ == "__main__":
    main()
