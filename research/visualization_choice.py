"""One-off: which picture of the condition profiles to show, and what each one loses.

Run from the repository root:  uv run python -m research.visualization_choice
Writes runs/research/visualization-choice*.{csv,png,html}.

Every candidate is judged by the same questions: does it keep the distances between conditions,
does it show the effect strength, does it change when the random seed changes.
"""

import html
import logging
import warnings
from dataclasses import dataclass
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.spatial.distance import pdist, squareform  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from cellpainting.analysis.embedding import embed  # noqa: E402
from research.common import BACK_LINK, OUT, Notes, configure_logging, write_text  # noqa: E402

logger = logging.getLogger(__name__)

RUN = "runs/enamine-4t1/compare/latest/tables/"
RAW = "data/main-task/CP_4T1summary_by_well_raw_data_main_task.csv"
PLATE_MAP = "data/raw/plate_map_main.csv"
FIGURES = "../enamine-4t1/compare/latest/figures/"
COLORS = {"Piperine": "#3b7dd8", "Cmpd 1": "#2f9e5b", "Cmpd 2": "#e07b1a", "Cmpd 3": "#8e44ad"}
# why: the sign of a principal direction is arbitrary; this condition fixes which way is up
ORIENTATION_ANCHOR = "Piperine EC90"
SEED = 42
SEEDS = (SEED, 1, 2, 3, 4)
NEIGHBOURS = 8
NEIGHBOUR_SIZES = (4, 8, 15, 25)
NEAREST = 5
COMPOUND_CLUSTERS, DOSE_CLUSTERS = 4, 3
TWO_AXES = "дві осі: спільна відповідь і друга вісь"
ONE_NUMBER = "одне число: сила ефекту проти дози"
EMBEDDINGS = (("pca", "PCA лунок"), ("tsne", "t-SNE лунок"), ("umap", "UMAP лунок"))
DETERMINISTIC = (TWO_AXES, "PCA лунок", ONE_NUMBER)
STABILITY_COLUMNS = ["same_picture_other_seed", "same_picture_other_neighbours"]
COLUMNS = [
    ("condition_distances_kept", "Відстані між умовами збережено"),
    ("nearest_wells_kept", "Найближчі сусіди лунки збережено"),
    ("strength_shown", "Видно силу ефекту"),
    ("same_picture_other_seed", "Та сама картинка з іншим зерном"),
    ("same_picture_other_neighbours", "Та сама картинка з іншим параметром"),
]
#: Where a dose label goes when the default offset would overlap a neighbour.
LABEL_OFFSETS = {
    "Piperine EC20": (-38, 10),
    "Cmpd 1 EC20": (14, -27),
    "Cmpd 3 EC20": (8, -12),
    "Cmpd 1 EC50": (-14, 9),
    "Piperine EC50": (8, -12),
    "Cmpd 2 EC20": (8, 6),
}
DEFAULT_OFFSET = (7, 6)
CSS = (
    "<style>body{font:16px/1.55 -apple-system,'Segoe UI',sans-serif;max-width:1000px;"
    "margin:2rem auto;padding:0 1.2rem;color:#1c2430}h2{margin-top:2.2rem;"
    "border-bottom:2px solid #d5dbe3;padding-bottom:.3rem}h3{margin-top:1.6rem}"
    "table{border-collapse:collapse;font-size:.88rem;margin:.8rem 0}"
    "th,td{border:1px solid #d5dbe3;padding:.3rem .55rem;text-align:right}"
    "th:first-child,td:first-child{text-align:left}th{background:#eef2f6}"
    "img{max-width:100%;border:1px solid #d5dbe3}img.small{max-width:62%}"
    ".note{background:#fff6dc;border-left:4px solid #d9a400;padding:.5rem .9rem}"
    ".key{background:#e8f3ea;border-left:4px solid #3c8a4e;padding:.6rem 1rem}"
    ".low{color:#8a93a0}</style>"
)
TITLE = "Вибір візуалізації: яку картинку показуємо і чому"


@dataclass(frozen=True)
class Plate:
    """The main plate on the pooled scale, per well and per condition.

    Attributes:
        profiles: condition profiles in pooled z units, from the latest main-task run.
        features: profile features.
        z: the same scale kept per well.
        condition: condition of each well.
        active: conditions above the noise threshold.
        treated: every condition except the control.
        compound: compound of each treated condition.
        dose: dose of each treated condition.
        effect: effect strength of each treated condition over all features.
    """

    profiles: pd.DataFrame
    features: list[str]
    z: pd.DataFrame
    condition: pd.Series
    active: list[str]
    treated: list[str]
    compound: pd.Series
    dose: pd.Series
    effect: pd.Series


def load_plate() -> Plate:
    """Read the pooled profiles of the latest run and rebuild the same scale per well."""
    profiles = pd.read_csv(RUN + "profiles-pooled.csv", index_col=0)
    features = list(profiles.columns)
    noise = pd.read_csv(RUN + "effect-significance-pooled.csv").set_index("condition_id")
    raw, plate = pd.read_csv(RAW), pd.read_csv(PLATE_MAP)
    raw = raw.assign(well_id=raw.Row + raw.Column.astype(str).str.zfill(2))
    wells = raw.merge(plate[["well_id", "condition_id"]], on="well_id").set_index("well_id")
    condition = wells.condition_id
    values = wells[features].astype(float)
    inside = values - values.groupby(condition).transform("mean")
    pooled_sd = np.sqrt((inside**2).sum() / (len(values) - condition.nunique()))
    treated = [name for name in profiles.index if name != "DMSO"]
    return Plate(
        profiles=profiles,
        features=features,
        z=(values - values[condition.eq("DMSO")].mean()) / pooled_sd,
        condition=condition,
        active=list(noise.index[noise.above_noise]),
        treated=treated,
        compound=pd.Series({name: name.rsplit(" ", 1)[0] for name in treated}),
        dose=pd.Series({name: name.rsplit(" ", 1)[1] for name in treated}),
        effect=np.sqrt((profiles.loc[treated] ** 2).mean(axis=1)),
    )


def axes_from(profiles: pd.DataFrame, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Uncentred principal directions of condition profiles: zero stays at the control."""
    _, singular, directions = np.linalg.svd(profiles.loc[names].to_numpy(), full_matrices=False)
    return directions, singular**2 / (singular**2).sum()


def two_axes(plate: Plate) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """The two leading directions of the active profiles and every well projected on them.

    Returns:
        The directions, the share of variation each carries, and the wells' coordinates.
    """
    profiles = plate.profiles
    directions, share = axes_from(profiles, plate.active)
    directions[0] *= np.sign((profiles.loc[plate.active].to_numpy() @ directions[0]).sum())
    directions[1] *= np.sign(profiles.loc[ORIENTATION_ANCHOR].to_numpy() @ directions[1])
    scale = np.sqrt(len(plate.features))
    axis_map = pd.DataFrame(
        plate.z.to_numpy() @ directions[:2].T / scale, index=plate.z.index, columns=["a", "b"]
    )
    return directions, share, axis_map


def held_out_shares(plate: Plate, directions: np.ndarray) -> pd.DataFrame:
    """Share of each profile the axes carry when built without that profile's compound."""
    held_out = []
    for name in plate.active:
        others = [o for o in plate.active if plate.compound[o] != plate.compound[name]]
        basis, _ = axes_from(plate.profiles, others)
        profile = plate.profiles.loc[name].to_numpy()
        total = (profile**2).sum()
        held_out.append(
            {
                "condition_id": name,
                "one_axis": float((profile @ basis[0]) ** 2 / total),
                "two_axes": float(((profile @ basis[:2].T) ** 2).sum() / total),
                "in_sample_two_axes": float(((profile @ directions[:2].T) ** 2).sum() / total),
            }
        )
    return pd.DataFrame(held_out).set_index("condition_id")


def judge(plate: Plate, name: str, coordinates: Any) -> dict[str, Any]:
    """How much of the full feature-space geometry a two-dimensional picture keeps."""
    z, condition, treated = plate.z, plate.condition, plate.treated
    full_wells = squareform(pdist(z.to_numpy()))
    centres_full = z.groupby(condition).mean()
    full_conditions = pdist(centres_full.to_numpy())
    coordinates = pd.DataFrame(np.asarray(coordinates), index=z.index)
    flat = squareform(pdist(coordinates.to_numpy()))
    kept = np.mean(
        [len(nearest(full_wells[i]) & nearest(flat[i])) / NEAREST for i in range(len(z))]
    )
    centres = coordinates.groupby(condition).mean()
    from_control = np.linalg.norm(centres.loc[treated] - centres.loc["DMSO"], axis=1)
    offsets = coordinates - coordinates.groupby(condition).transform("mean")
    inside_spread = np.sqrt((offsets**2).sum(axis=1).groupby(condition).mean())
    between = pdist(centres.to_numpy()).mean()
    flat_conditions = pdist(centres.loc[centres_full.index].to_numpy())
    flat_wells = squareform(flat, checks=False)
    return {
        "picture": name,
        "condition_distances_kept": float(spearmanr(full_conditions, flat_conditions).statistic),
        "well_distances_kept": float(spearmanr(squareform(full_wells), flat_wells).statistic),
        "nearest_wells_kept": float(kept),
        "strength_shown": float(spearmanr(plate.effect[treated], from_control).statistic),
        "replicate_spread_to_condition_gap": float(inside_spread.mean() / between),
    }


def nearest(distances: np.ndarray) -> set[int]:
    """Positions of the nearest wells, the well itself left out."""
    return set(np.argsort(distances)[1 : NEAREST + 1])


def worst_agreement(plate: Plate, method: str, settings: list[dict[str, int]]) -> float:
    """Lowest rank agreement of condition distances between runs with different settings."""
    maps = [
        pdist(embed(plate.z, method, **setting).groupby(plate.condition).mean().to_numpy())
        for setting in settings
    ]
    pairs = [
        spearmanr(maps[i], maps[j]).statistic
        for i in range(len(maps))
        for j in range(i + 1, len(maps))
    ]
    return float(min(pairs))


def score_pictures(plate: Plate, axis_map: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Judge every candidate picture.

    Returns:
        The scores per picture and the embeddings that were judged.
    """
    z = plate.z
    rows = [judge(plate, TWO_AXES, axis_map)]
    embeddings = {
        method: embed(z, method, seed=SEED, neighbours=NEIGHBOURS) for method, _ in EMBEDDINGS
    }
    for method, label in EMBEDDINGS:
        record = judge(plate, label, embeddings[method])
        if method != "pca":
            seeds = [{"seed": seed, "neighbours": NEIGHBOURS} for seed in SEEDS]
            sizes = [{"seed": SEED, "neighbours": size} for size in NEIGHBOUR_SIZES]
            record["same_picture_other_seed"] = worst_agreement(plate, method, seeds)
            record["same_picture_other_neighbours"] = worst_agreement(plate, method, sizes)
        rows.append(record)
    one = pd.DataFrame({"a": np.sqrt((z**2).mean(axis=1)), "b": 0.0})
    rows.append(judge(plate, ONE_NUMBER, one))
    table = pd.DataFrame(rows).set_index("picture")
    # why: these pictures have no random seed and no neighbourhood parameter to vary
    for name in DETERMINISTIC:
        table.loc[name, STABILITY_COLUMNS] = 1.0
    return table, embeddings


def similarity_checks(plate: Plate) -> pd.DataFrame:
    """Log what clustering of the profiles groups by; return likeness against strength ratio."""
    profiles, effect, active = plate.profiles.loc[plate.treated], plate.effect, plate.active
    subsets = (
        (f"{len(plate.treated)} умов", plate.treated),
        (f"{len(active)} умов вище шуму", active),
    )
    for label, names in subsets:
        for metric in ("correlation", "cosine"):
            tree = linkage(profiles.loc[names].to_numpy(), method="average", metric=metric)
            groups = fcluster(tree, COMPOUND_CLUSTERS, criterion="maxclust")
            three = fcluster(tree, DOSE_CLUSTERS, criterion="maxclust")
            logger.info(
                "%s %s ARI compound %s ARI dose %s %s",
                label,
                metric,
                round(adjusted_rand_score(plate.compound[names], groups), 2),
                round(adjusted_rand_score(plate.dose[names], three), 2),
                dict(zip(names, groups, strict=True)),
            )
    similarity = np.corrcoef(profiles.loc[active].to_numpy())
    pairs = [
        (a, b, similarity[i, j], max(effect[a], effect[b]) / min(effect[a], effect[b]))
        for i, a in enumerate(active)
        for j, b in enumerate(active)
        if i < j
    ]
    return pd.DataFrame(pairs, columns=["a", "b", "pearson", "strength_ratio"])


def draw_compound(axis: plt.Axes, plate: Plate, axis_map: pd.DataFrame, name: str) -> None:
    """One compound on the two axes: its wells, its conditions and the line through doses."""
    colour, dose = COLORS[name], plate.dose
    centres = axis_map.groupby(plate.condition).mean()
    members = sorted(plate.compound.index[plate.compound == name], key=lambda item: dose[item])
    axis.plot(centres.a[members], centres.b[members], color=colour, lw=1.4, alpha=0.65)
    spots = axis_map[plate.condition.isin(members)]
    axis.scatter(spots.a, spots.b, s=14, color=colour, alpha=0.35, linewidths=0)
    for member in members:
        faded = member not in plate.active
        axis.scatter(
            centres.a[member],
            centres.b[member],
            s=80,
            color="white" if faded else colour,
            edgecolor=colour,
            linewidths=1.6,
            zorder=3,
        )
        axis.annotate(
            dose[member],
            (centres.a[member], centres.b[member]),
            fontsize=8.5,
            xytext=LABEL_OFFSETS.get(member, DEFAULT_OFFSET),
            textcoords="offset points",
            color="#1c2430",
        )
    axis.scatter([], [], s=80, color=colour, label=name)


def draw_figure(plate: Plate, axis_map: pd.DataFrame, share: np.ndarray, notes: Notes) -> None:
    """The chosen figure on its own: every condition and well on the two axes."""
    figure, axis = plt.subplots(figsize=(8.6, 6.2))
    for name in COLORS:
        draw_compound(axis, plate, axis_map, name)
    dmso = axis_map[plate.condition == "DMSO"]
    axis.scatter(dmso.a, dmso.b, s=26, color="black", marker="x", label="DMSO, лунки")
    axis.scatter(
        [], [], s=80, color="white", edgecolor="#6b7480", linewidths=1.6, label="умова в межах шуму"
    )
    axis.axhline(0, color="#d5dbe3", lw=0.8, zorder=0)
    axis.axvline(0, color="#d5dbe3", lw=0.8, zorder=0)
    shares = {"first": 100 * share[0], "second": 100 * share[1]}
    axis.set_xlabel(
        notes.text(
            "figure_xlabel", default="перша вісь ({first:.0f} % мінливості профілів)", **shares
        )
    )
    axis.set_ylabel(notes.text("figure_ylabel", default="друга вісь ({second:.0f} %)", **shares))
    axis.legend(frameon=False, fontsize=9, loc="lower left")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(OUT + "visualization-choice.png", dpi=150)
    plt.close(figure)


def number(value: float, digits: int = 2) -> str:
    """A number the way the page prints it: decimal comma, typographic minus."""
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def percent(value: float) -> str:
    """A share as whole percent, printed the way the page prints numbers."""
    return number(100 * value, 0)


def grid(header: list[Any], body: list[list[Any]]) -> str:
    """An HTML table from a header and lines of ready cells."""
    head = "".join(f"<th>{html.escape(str(cell))}</th>" for cell in header)
    lines = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in line) + "</tr>" for line in body
    )
    return f"<table><tr>{head}</tr>{lines}</table>"


def note_values(study: dict[str, Any], plate: Plate) -> dict[str, Any]:
    """Everything the conclusions in the notes file may refer to."""
    table, held_out, pairs, share = (
        study["table"],
        study["held_out"],
        study["pairs"],
        study["share"],
    )
    tree = linkage(
        plate.profiles.loc[plate.treated].to_numpy(), method="average", metric="correlation"
    )
    clusters = fcluster(tree, COMPOUND_CLUSTERS, criterion="maxclust")
    top = pairs.sort_values("pearson", ascending=False).iloc[0]
    pca_share = study["embeddings"]["pca"].attrs["explained"]
    values: dict[str, Any] = {}
    for key, name in zip(("chosen", "pca", "tsne", "umap", "single"), table.index, strict=True):
        values[key] = table.loc[name].map(number)
        values[key + "_percent"] = table.loc[name].map(percent)
    return {
        **values,
        "two_axes_share": percent(share[0] + share[1]),
        "held_out_median": percent(held_out.two_axes.median()),
        "held_out_min": percent(held_out.two_axes.min()),
        "held_out_max": percent(held_out.two_axes.max()),
        "cluster_agreement": number(adjusted_rand_score(plate.compound[plate.treated], clusters)),
        "strength_link": number(spearmanr(pairs.pearson, pairs.strength_ratio).statistic),
        "top_a": html.escape(top.a),
        "top_b": html.escape(top.b),
        "top_pearson": number(top.pearson),
        "top_ratio": number(top.strength_ratio, 1),
        "pca_first": percent(pca_share[0]),
        "pca_second": percent(pca_share[1]),
        "active": len(plate.active),
        "wells": len(plate.z),
        "features": len(plate.features),
    }


def chosen_section(notes: Notes, values: dict[str, Any]) -> str:
    """The first part of the page: the chosen picture and what it does and does not show."""
    construction = (
        "<p><b>Як побудовано.</b> Профілі умов, що проходять поріг шуму ({active}), розкладено на"
        " головні напрямки без центрування, щоб нуль лишився в контролі. Усі {wells} лунки"
        " спроектовано на перші два напрямки.</p>"
    )
    return f"""{notes.text("summary", **values)}
<p>Це відповідь на п'яте питання основного завдання: обрати представлення, обґрунтувати вибір і
сказати, чого воно не передає. Кожна умова описана {values["features"]} ознаками, тож будь-яка
картинка щось відкидає; питання лише в тому, що саме.</p>
<h2>1. Обране представлення</h2>
<img src='visualization-choice.png' alt='Умови на двох осях: спільна відповідь і друга вісь'>
<p><b>Як читати.</b> Велика точка — умова (середнє чотирьох лунок), малі точки — окремі лунки,
хрестики — лунки контролю DMSO. Лінія з'єднує три дози однієї сполуки. Порожні кола — умови, що
не проходять поріг шуму. Нуль — контроль.</p>
{notes.text("construction", default=construction, **values)}
<h3>Що на ній видно</h3>
{notes.text("shows", **values)}
<h3>Чому саме вона</h3>
{notes.text("why", **values)}
<h3>Чого вона не передає</h3>
{notes.text("loses", **values)}"""


def alternatives_section(notes: Notes, values: dict[str, Any]) -> str:
    """The pictures that were considered and did not become the main one."""
    pictures = (
        ("similarity", "Матриця подібності з кластеризацією", "Матриця подібності умов"),
        ("wells-pca", "PCA лунок", "PCA лунок"),
        ("wells-tsne", "t-SNE", "t-SNE лунок"),
        ("wells-umap", "UMAP", "UMAP лунок"),
        ("dose-response-pooled", "Сила ефекту проти дози", "Сила ефекту проти дози"),
        ("structures", "Теплова карта ознак по структурах", "Ознаки по структурах"),
        ("channel-effect", "Сила ефекту по каналах", "Сила ефекту по каналах"),
    )
    sources = {
        "similarity": FIGURES + "similarity-pearson-clustered.png",
        "structures": "structures.png",
    }
    parts = []
    for key, heading, alt in pictures:
        source = sources.get(key, f"{FIGURES}{key}.png")
        parts.append(
            f"<h3>{heading}</h3>\n<img class='small' src='{source}' alt='{alt}'>\n"
            + notes.text("alternative " + key, **values)
        )
    return "\n".join(parts)


def render_page(study: dict[str, Any], plate: Plate, notes: Notes) -> str:
    """The page: tracked method text and tables, conclusions from the notes file."""
    values, table = note_values(study, plate), study["table"]
    score_rows = [
        [
            ("<b>" + html.escape(name) + "</b>") if index == 0 else html.escape(name),
            *[number(table.loc[name, key]) for key, _ in COLUMNS],
        ]
        for index, name in enumerate(table.index)
    ]
    defence = grid(
        ["Питання завдання", "Картинка"],
        [
            ["1–2. Міра і залежність від дози", "сила ефекту проти дози, з порогом шуму"],
            ["3. Які структури змінюються", "теплова карта ознак по структурах"],
            ["4. Чи можна розрізнити сполуки", "матриця подібності з кластеризацією"],
            ["5. Головне представлення", "<b>умови на двох осях</b>"],
        ],
    )
    return f"""<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'>
<title>{TITLE}</title>{CSS}</head><body>
{BACK_LINK}
<h1>{TITLE}</h1>
{chosen_section(notes, values)}
<h2>2. Порівняння з іншими проєкціями</h2>
<p>Усі оцінки пораховано на тих самих {values["wells"]} лунках і {values["features"]} ознаках на
стійкій шкалі. «Збережено» — рангова кореляція між відстанями в повному просторі й на картинці
(1 — повний збіг).</p>
{grid(["Представлення", *[label for _, label in COLUMNS]], score_rows)}
<p class='low'>Зерно: п'ять запусків, найгірша пара. Параметр: розмір околу 4, 8, 15, 25,
найгірша пара. Сусіди: частка з п'яти найближчих лунок, що лишились найближчими.</p>
<h2>3. Розглянуті представлення, які не стали головними</h2>
{alternatives_section(notes, values)}
<h2>4. Що показуємо на захисті</h2>
{defence}
<h2>Обмеження цього порівняння</h2>
<ul>
<li>Міри «збережено» оцінюють геометрію, а не зрозумілість; яка картинка читається легше,
вирішує глядач.</li>
{notes.text("limit_equivalence", default="", **values)}
<li>Усе пораховано на одному планшеті з {values["wells"]} лунок; на іншому наборі співвідношення
методів може бути іншим.</li>
</ul>
<p>Скрипт: <code>research/visualization_choice.py</code>. Таблиці:
<code>visualization-choice-scores.csv</code>, <code>visualization-choice-held-out.csv</code>.</p>
</body></html>"""


def main() -> None:
    """Run the study and write its tables, figure and page."""
    configure_logging()
    # why: the embeddings warn about tiny sample sizes on every call; the scores cover that
    warnings.filterwarnings("ignore")
    plate, notes = load_plate(), Notes("visualization-choice")
    directions, share, axis_map = two_axes(plate)
    held_out = held_out_shares(plate, directions)
    held_out.round(3).to_csv(OUT + "visualization-choice-held-out.csv")
    logger.info(held_out.round(2).to_string())
    table, embeddings = score_pictures(plate, axis_map)
    table.round(3).to_csv(OUT + "visualization-choice-scores.csv")
    logger.info(table.round(2).T.to_string())
    pairs = similarity_checks(plate)
    draw_figure(plate, axis_map, share, notes)
    study = {
        "table": table,
        "held_out": held_out,
        "pairs": pairs,
        "share": share,
        "embeddings": embeddings,
    }
    write_text("visualization-choice.html", render_page(study, plate, notes))
    logger.info("wrote %svisualization-choice.html", OUT)


if __name__ == "__main__":
    main()
