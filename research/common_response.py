"""One-off: one common response, and what is left of each compound. Writes runs/research/.

Run from the repository root:  uv run python -m research.common_response

Four questions on the conditions above the noise threshold: is likeness set by effect
strength, is it cell count, who departs from the common response, and is it the plate row.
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
from matplotlib.axes import Axes  # noqa: E402

from cellpainting.features import parse_feature  # noqa: E402
from research.common import BACK_LINK, OUT, Notes, configure_logging, write_text  # noqa: E402

logger = logging.getLogger(__name__)

RUN = "runs/enamine-4t1/compare/latest/tables/"
RAW = "data/main-task/CP_4T1summary_by_well_raw_data_main_task.csv"
PLATE_MAP = "data/raw/plate_map_main.csv"
CONTROL = "DMSO"
DRAWS, SEED = 10000, 42
NULL_DRAWS, REPLICATES = 2000, 4
NULL_QUANTILE = 0.95
STAINS = {"DNA": "ДНК", "ER": "ER", "RNA": "РНК", "AGP": "AGP", "Mito": "мітохондрії"}
COLORS = {"Piperine": "#3b7dd8", "Cmpd 1": "#2f9e5b", "Cmpd 2": "#e07b1a", "Cmpd 3": "#8e44ad"}
AXES = ["axis1", "axis2", "axis3"]
#: The sign of a principal direction is arbitrary; the second one is turned so that this
#: condition is positive, which keeps the figure the same from run to run.
ORIENTATION_CONDITION = "Piperine EC90"
PAIR_PROPERTIES = ("strength_ratio", "count_ratio", "rows_apart", "same_compound")
CLOSE_STRENGTH = 1.25  # strength ratio below which two conditions count as equally strong
SMALL_REMAINDER = 1.5  # remainder RMS that splits the departures into small and large
P_SHOWN_FROM = 0.001
LABELLED_PAIRS = 3
DPI = 140
LABELS = {
    "strength_ratio": "близькість за силою ефекту",
    "count_ratio": "близькість за кількістю клітин",
    "rows_apart": "відстань між рядками планшета",
    "same_compound": "та сама сполука",
}
CSS = (
    "<style>body{font:16px/1.55 -apple-system,'Segoe UI',sans-serif;max-width:1000px;"
    "margin:2rem auto;padding:0 1.2rem;color:#1c2430}h2{margin-top:2.2rem;"
    "border-bottom:2px solid #d5dbe3;padding-bottom:.3rem}table{border-collapse:collapse;"
    "font-size:.88rem;margin:.8rem 0}th,td{border:1px solid #d5dbe3;padding:.3rem .55rem;"
    "text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eef2f6}"
    "img{max-width:100%}.note{background:#fff6dc;border-left:4px solid #d9a400;"
    "padding:.5rem .9rem}.key{background:#e8f3ea;border-left:4px solid #3c8a4e;"
    "padding:.6rem 1rem}.low{color:#8a93a0}</style>"
)
SCOPE_DEFAULT = (
    "<p>Розглядаються умови, що проходять поріг шуму ({threshold:.2f} на стійкій шкалі):"
    " їх {active_count}, з них {pair_count} пар. Схожість — косинус між профілями умов по"
    " {feature_count} ознаках.</p>"
)
AXES_DEFAULT = (
    "<p>Щоб показати всі умови на одному графіку, знайдено дві осі, спільні для всіх: перша"
    " описує {share1:.0f} % мінливості профілів, друга — {share2:.0f} %. Ці частки пораховано"
    " на тих самих профілях, з яких знайдено осі, тому вони трохи завищені.</p>"
)
LIMITS_DEFAULT = (
    "<p class='note'><b>Обмеження.</b> Один планшет, технічні реплікати, одна умова — один"
    " рядок. Осі для графіка знайдено на тих самих профілях, які на ньому показано. Поріг шуму"
    " для залишку враховує шум реплікатів і похибку кривої, але не те, що інші сполуки самі не"
    " лежать точно на одній кривій; тому «залишок більший за шум» означає лише відхилення від"
    " кривої, а не доведений власний ефект сполуки. Сила ефекту рахується з самого профілю,"
    " тому порівняння «сила проти кількості клітин» чесне лише за напрямком, не за"
    " величиною.</p>"
)


@dataclass(frozen=True)
class Inputs:
    """What the study reads from the latest main-task run.

    Attributes:
        profiles: condition profiles on the pooled scale, conditions by features.
        info: compound, dose, strength, cell count, plate row and noise flag per condition.
        active: conditions above the noise threshold.
        threshold: noise threshold of the pooled effect strength.
        stain: stain of every feature.
        plate: the plate map.
    """

    profiles: pd.DataFrame
    info: pd.DataFrame
    active: list[str]
    threshold: float
    stain: pd.Series
    plate: pd.DataFrame


@dataclass(frozen=True)
class CommonAxes:
    """Principal directions of the active profiles and where everything sits on them.

    Attributes:
        share: share of the profiles' variation carried by each direction.
        scores: position of every condition on the first three directions.
        loadings: the three directions by feature, with the feature's stain.
        energy: share of each direction's weight per stain.
        well_scores: position of every well, with its condition.
        replicate_sd: pooled spread of replicates along each direction.
    """

    share: np.ndarray
    scores: pd.DataFrame
    loadings: pd.DataFrame
    energy: pd.DataFrame
    well_scores: pd.DataFrame
    replicate_sd: pd.Series


@dataclass(frozen=True)
class Study:
    """Everything the figure and the page are drawn from."""

    inputs: Inputs
    pairs: pd.DataFrame
    drivers: pd.DataFrame
    axes: CommonAxes
    departures: pd.DataFrame
    across_doses: dict[str, float]
    count_direction: list[float]
    relations: dict[str, float]


def cosine(a: np.ndarray | pd.Series, b: np.ndarray | pd.Series) -> float:
    """Cosine between two profiles."""
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def load_inputs() -> Inputs:
    """Read the profiles and what is known about every condition."""
    profiles = pd.read_csv(RUN + "profiles-pooled.csv", index_col=0)
    axis_table = pd.read_csv(RUN + "shared-axis.csv").set_index("condition_id")
    noise = pd.read_csv(RUN + "effect-significance-pooled.csv").set_index("condition_id")
    plate = pd.read_csv(PLATE_MAP)
    info = pd.DataFrame(
        {
            "compound": axis_table.compound_id,
            "dose": axis_table.dose,
            "strength": axis_table.effect_rms,
            "count_percent": axis_table.count_percent_of_control,
            "row": plate.groupby("condition_id").row.first(),
            "above_noise": noise.above_noise,
        }
    ).loc[axis_table.index]
    return Inputs(
        profiles=profiles,
        info=info,
        active=list(info.index[info.above_noise]),
        threshold=float(noise.null_threshold.iloc[0]),
        stain=pd.Series({name: parse_feature(name).stain for name in profiles.columns}),
        plate=plate,
    )


def ratio(first: float, second: float) -> float:
    """How many times the larger of two values exceeds the smaller."""
    return max(first, second) / min(first, second)


def condition_pairs(inputs: Inputs) -> pd.DataFrame:
    """Likeness of every pair of active conditions and what could explain it."""
    info, active_profiles = inputs.info, inputs.profiles.loc[inputs.active]
    return pd.DataFrame(
        [
            {
                "a": a,
                "b": b,
                "cosine": cosine(active_profiles.loc[a], active_profiles.loc[b]),
                "same_compound": info.compound[a] == info.compound[b],
                "strength_ratio": ratio(info.strength[a], info.strength[b]),
                "count_ratio": ratio(info.count_percent[a], info.count_percent[b]),
                "rows_apart": abs(ord(info.row[a]) - ord(info.row[b])),
            }
            for a, b in itertools.combinations(inputs.active, 2)
        ]
    )


def mantel(pairs: pd.DataFrame, active: list[str], column: str) -> tuple[float, float]:
    """Spearman correlation of likeness with a pair property; conditions are shuffled whole."""
    order = {name: i for i, name in enumerate(active)}
    left, right = pairs.a.map(order).to_numpy(), pairs.b.map(order).to_numpy()
    likeness = np.zeros((len(active), len(active)))
    likeness[left, right] = likeness[right, left] = pairs.cosine.rank().to_numpy()
    other = pairs[column].astype(float).rank().to_numpy()
    observed = np.corrcoef(likeness[left, right], other)[0, 1]
    generator = np.random.default_rng(SEED)
    null = np.empty(DRAWS)
    for draw in range(DRAWS):
        shuffle = generator.permutation(len(active))
        null[draw] = np.corrcoef(likeness[shuffle[left], shuffle[right]], other)[0, 1]
    return observed, float((np.abs(null) >= abs(observed)).mean())


def likeness_drivers(pairs: pd.DataFrame, active: list[str]) -> pd.DataFrame:
    """The Mantel test for every pair property."""
    rows = []
    for column in PAIR_PROPERTIES:
        spearman, p_value = mantel(pairs, active, column)
        rows.append({"property": column, "spearman": spearman, "p_value": p_value})
    return pd.DataFrame(rows)


def load_wells(inputs: Inputs) -> tuple[pd.DataFrame, pd.Series]:
    """Per-well feature values and the condition of every well."""
    raw = pd.read_csv(RAW)
    raw = raw.assign(well_id=raw.Row + raw.Column.astype(str).str.zfill(2))
    wells = raw.merge(inputs.plate[["well_id", "condition_id"]], on="well_id").set_index("well_id")
    return wells[list(inputs.profiles.columns)].astype(float), wells.condition_id


def common_axes(
    inputs: Inputs, values: pd.DataFrame, condition: pd.Series, pooled_sd: pd.Series
) -> CommonAxes:
    """Principal directions of the active profiles, not centred: zero is the control."""
    features, info = list(inputs.profiles.columns), inputs.info
    active_profiles = inputs.profiles.loc[inputs.active].to_numpy()
    _, singular, directions = np.linalg.svd(active_profiles, full_matrices=False)
    directions[0] *= np.sign((active_profiles @ directions[0]).sum())
    directions[1] *= np.sign(inputs.profiles.loc[ORIENTATION_CONDITION].to_numpy() @ directions[1])
    scale = np.sqrt(len(features))
    leading = directions[: len(AXES)].T
    scores = pd.DataFrame(
        inputs.profiles.loc[info.index].to_numpy() @ leading / scale, index=info.index, columns=AXES
    )
    loadings = pd.DataFrame(leading, index=features, columns=AXES).assign(stain=inputs.stain)
    z = (values - values[condition.eq(CONTROL)].mean()) / pooled_sd
    well_scores = pd.DataFrame(z.to_numpy() @ leading / scale, index=z.index, columns=AXES)
    well_scores = well_scores.assign(condition_id=condition)
    around = well_scores[AXES] - well_scores.groupby("condition_id")[AXES].transform("mean")
    return CommonAxes(
        share=singular**2 / (singular**2).sum(),
        scores=scores,
        loadings=loadings,
        energy=(loadings[AXES] ** 2).groupby(inputs.stain).sum(),
        well_scores=well_scores,
        replicate_sd=np.sqrt((around**2).sum() / (len(z) - condition.nunique())),
    )


def expected_profile(
    info: pd.DataFrame, name: str, table: pd.DataFrame, strength: pd.Series
) -> np.ndarray:
    """The profile the other compounds predict for this condition at its strength.

    Per feature a curve through zero (the control) in effect strength, fitted on the other
    compounds only, so a compound is never compared with a trajectory it helped to draw.
    """
    others = info.index[info.compound != info.compound[name]]
    x = strength[others].to_numpy()
    design = np.column_stack([x, x**2])
    coefficients = np.linalg.lstsq(design, table.loc[others].to_numpy(), rcond=None)[0]
    return np.array([strength[name], strength[name] ** 2]) @ coefficients


def remainder_null(
    inputs: Inputs,
    standardized: np.ndarray,
    name: str,
    expected: np.ndarray,
    generator: np.random.Generator,
) -> np.ndarray:
    """Remainder RMS when the condition lies exactly on the curve and only noise is added.

    Every condition gets fresh replicate noise (wells drawn from the standardized replicate
    residuals, minus as many drawn for the shared control), the strengths and the curve are
    recomputed, and the remainder is measured as for the real data. The threshold therefore
    covers both the noise of the condition and the error of the curve.
    """
    truth = inputs.profiles.loc[inputs.info.index].copy()
    truth.loc[name] = expected
    null = np.empty(NULL_DRAWS)
    for draw in range(NULL_DRAWS):
        picks = generator.integers(0, len(standardized), size=(len(truth) + 1, REPLICATES))
        means = standardized[picks].mean(axis=1)
        noisy = truth + means[:-1] - means[-1]
        strength = np.sqrt((noisy**2).mean(axis=1))
        predicted = expected_profile(inputs.info, name, noisy, strength)
        null[draw] = np.sqrt(((noisy.loc[name].to_numpy() - predicted) ** 2).mean())
    return null


def departure_row(
    inputs: Inputs, name: str, remainder: np.ndarray, expected: np.ndarray, null: np.ndarray
) -> dict[str, object]:
    """How far one condition is from what the other compounds predict, against its null."""
    profile, stain = inputs.profiles.loc[name].to_numpy(), inputs.stain
    by_stain = pd.Series(remainder**2, index=inputs.profiles.columns).groupby(stain).sum()
    observed = float(np.sqrt((remainder**2).mean()))
    return {
        "condition_id": name,
        "strength": inputs.info.strength[name],
        "explained_share": 1 - (remainder**2).sum() / (profile**2).sum(),
        "direction_cosine": cosine(expected, profile),
        "remainder_rms": observed,
        "null_median": float(np.median(null)),
        "null_threshold": float(np.quantile(null, NULL_QUANTILE)),
        "p_value": float(((null >= observed).sum() + 1) / (NULL_DRAWS + 1)),
        "top_stain": by_stain.idxmax(),
        "top_stain_share": float(by_stain.max() / by_stain.sum()),
        **{
            f"rms_{key}": float(np.sqrt((remainder[stain.to_numpy() == key] ** 2).mean()))
            for key in STAINS
        },
    }


def departures_from_common(
    inputs: Inputs, standardized: np.ndarray
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Every active condition against the response of the other compounds.

    Returns:
        The table of departures and the remainder profile of every condition.
    """
    # why: one generator for all conditions, in their order, so the nulls are reproducible.
    generator = np.random.default_rng(SEED)
    rows, remainders = [], {}
    for name in inputs.active:
        expected = expected_profile(inputs.info, name, inputs.profiles, inputs.info.strength)
        remainder = inputs.profiles.loc[name].to_numpy() - expected
        remainders[name] = remainder
        null = remainder_null(inputs, standardized, name, expected, generator)
        rows.append(departure_row(inputs, name, remainder, expected, null))
    departures = pd.DataFrame(rows).set_index("condition_id")
    departures["above_noise"] = departures.remainder_rms > departures.null_threshold
    return departures, remainders


def count_as_clock(inputs: Inputs) -> list[float]:
    """Direction of each profile predicted from the others with cell loss as the clock.

    Only the direction can be compared fairly with the strength-based prediction, because
    strength is computed from the profile itself and gets the size right by construction.
    """
    info, profiles = inputs.info, inputs.profiles
    directions = []
    for name in inputs.active:
        others = info.index[info.compound != info.compound[name]]
        x = -np.log(info.count_percent[others].to_numpy() / 100)
        coefficients = np.linalg.lstsq(x[:, None], profiles.loc[others].to_numpy(), rcond=None)[0]
        predicted = coefficients[0] * -np.log(info.count_percent[name] / 100)
        directions.append(cosine(predicted, profiles.loc[name].to_numpy()))
    return directions


def axis_relations(inputs: Inputs, scores: pd.DataFrame) -> dict[str, float]:
    """How strength, cell count, plate row and the two axes go together."""
    info, active = inputs.info, inputs.active
    axis1, axis2 = pd.Series(scores.axis1[active]), pd.Series(scores.axis2[active])
    count, strength = info.count_percent[active], info.strength[active]
    return {
        "strength_count": float(
            info.loc[active, ["strength", "count_percent"]].corr(method="spearman").iloc[0, 1]
        ),
        "axis1_strength": float(np.corrcoef(scores.axis1[active], strength)[0, 1]),
        "axis1_count": float(axis1.corr(count, method="spearman")),
        "axis2_count": float(axis2.corr(count, method="spearman")),
        "axis2_strength": float(axis2.corr(strength, method="spearman")),
        "axis2_row": float(axis2.corr(info.row[active].map(ord), method="spearman")),
    }


def run_study() -> Study:
    """Compute everything and write the tables."""
    inputs = load_inputs()
    pairs = condition_pairs(inputs)
    pairs.round(3).to_csv(OUT + "common-response-pairs.csv", index=False)
    drivers = likeness_drivers(pairs, inputs.active)
    drivers.round(4).to_csv(OUT + "common-response-drivers.csv", index=False)
    values, condition = load_wells(inputs)
    inside = values - values.groupby(condition).transform("mean")
    freedom = len(values) - condition.nunique()
    pooled_sd = np.sqrt((inside**2).sum() / freedom)
    axes = common_axes(inputs, values, condition, pooled_sd)
    axes.loadings.round(4).to_csv(OUT + "common-response-axes.csv", index_label="feature")
    # why: residuals around condition means have fewer degrees of freedom than wells.
    standardized = (inside / pooled_sd).to_numpy() * np.sqrt(len(values) / freedom)
    departures, remainders = departures_from_common(inputs, standardized)
    departures.round(3).to_csv(OUT + "common-response-departures.csv")
    across_doses = {
        compound: cosine(remainders[f"{compound} EC50"], remainders[f"{compound} EC90"])
        for compound in COLORS
        if {f"{compound} EC50", f"{compound} EC90"} <= set(remainders)
    }
    inputs.info.join(axes.scores).round(3).to_csv(OUT + "common-response-conditions.csv")
    return Study(
        inputs=inputs,
        pairs=pairs,
        drivers=drivers.set_index("property"),
        axes=axes,
        departures=departures,
        across_doses=across_doses,
        count_direction=count_as_clock(inputs),
        relations=axis_relations(inputs, axes.scores),
    )


def draw_pairs(panel: Axes, pairs: pd.DataFrame, title: str) -> None:
    """Likeness of every pair against how much their strengths differ."""
    kinds = ((False, "#8a93a0", "різні сполуки"), (True, "#c0392b", "та сама сполука, інша доза"))
    for same, colour, label in kinds:
        part = pairs[pairs.same_compound == same]
        panel.scatter(
            part.strength_ratio,
            part.cosine,
            s=55 if same else 34,
            color=colour,
            label=label,
            zorder=3 if same else 2,
        )
    for row in pairs.nlargest(LABELLED_PAIRS, "cosine").itertuples():
        panel.annotate(
            f"{row.a} — {row.b}",
            (row.strength_ratio, row.cosine),
            fontsize=7.5,
            xytext=(6, 3),
            textcoords="offset points",
        )
    panel.set_xlabel("у скільки разів різниться сила ефекту двох умов")
    panel.set_ylabel("косинус між профілями")
    panel.set_title(title, fontsize=10)
    panel.legend(frameon=False, fontsize=9, loc="lower right")


def draw_axes(panel: Axes, info: pd.DataFrame, axes: CommonAxes, second_label: str) -> None:
    """Conditions and wells on the first two common axes."""
    scores, well_scores = axes.scores, axes.well_scores
    for compound, colour in COLORS.items():
        members = [name for name in info.index if info.compound[name] == compound]
        ordered = sorted(members, key=lambda name: info.dose[name])
        panel.plot(scores.axis1[ordered], scores.axis2[ordered], color=colour, lw=1.2, alpha=0.6)
        spots = well_scores[well_scores.condition_id.isin(members)]
        panel.scatter(spots.axis1, spots.axis2, s=12, color=colour, alpha=0.35)
        panel.scatter(
            scores.axis1[members],
            scores.axis2[members],
            s=70,
            color=colour,
            label=compound,
            edgecolor="white",
            zorder=3,
        )
        for name in members:
            panel.annotate(
                info.dose[name],
                (scores.axis1[name], scores.axis2[name]),
                fontsize=8,
                xytext=(6, 5),
                textcoords="offset points",
            )
    dmso = well_scores[well_scores.condition_id == CONTROL]
    panel.scatter(dmso.axis1, dmso.axis2, s=18, color="black", marker="x", label="DMSO, лунки")
    panel.axhline(0, color="#d5dbe3", lw=0.8)
    panel.set_xlabel(f"спільна вісь ({100 * axes.share[0]:.0f} % мінливості профілів)")
    panel.set_ylabel(second_label)
    panel.set_title(
        "Спільна відповідь і друга вісь: великі точки — умови, малі — лунки", fontsize=10
    )
    panel.legend(frameon=False, fontsize=9)


def draw_figure(study: Study, notes: Notes) -> None:
    """Both panels of the page's figure."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5.4))
    title = notes.text("figure_pairs_title", default="Схожість двох умов і різниця їхньої сили")
    draw_pairs(left, study.pairs, title)
    second_label = notes.text(
        "figure_second_axis_label",
        default="друга вісь ({share2:.0f} %)",
        share2=100 * study.axes.share[1],
        energy=100 * study.axes.energy.axis2,
    )
    draw_axes(right, study.inputs.info, study.axes, second_label)
    figure.tight_layout()
    figure.savefig(OUT + "common-response.png", dpi=DPI)
    plt.close(figure)


def table(header: list[str], body: list[list[object]]) -> str:
    """An HTML table; header cells are escaped, body cells are taken as written."""
    head = "".join(f"<th>{html.escape(str(cell))}</th>" for cell in header)
    lines = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in line) + "</tr>" for line in body
    )
    return f"<table><tr>{head}</tr>{lines}</table>"


def drivers_table(drivers: pd.DataFrame) -> str:
    """The Mantel tests as HTML."""
    body = [
        [LABELS[name], f"{row.spearman:+.2f}", f"{row.p_value:.2f}"]
        for name, row in drivers.iterrows()
    ]
    return table(["Властивість пари умов", "Зв'язок зі схожістю (Спірмен)", "p"], body)


def close_table(close: pd.DataFrame) -> str:
    """The pairs of nearly equal strength as HTML."""
    header = [
        "Пара умов близької сили (різниця до 25 %)",
        "Косинус",
        "Сила різниться у",
        "Клітин різниться у",
    ]
    body = [
        [
            html.escape(f"{r.a} — {r.b}")
            + (" <span class='low'>· одна сполука</span>" if r.same_compound else ""),
            f"<b>{r.cosine:.2f}</b>",
            f"{r.strength_ratio:.2f}",
            f"{r.count_ratio:.2f}",
        ]
        for r in close.itertuples()
    ]
    return table(header, body)


def axes_table(info: pd.DataFrame, scores: pd.DataFrame) -> str:
    """Every condition on the two axes as HTML."""
    header = ["Умова", "Сила ефекту", "Клітин, % DMSO", "Рядок", "Спільна вісь", "Друга вісь"]
    body = [
        [
            html.escape(name) + ("" if r.above_noise else " <span class='low'>· нижче шуму</span>"),
            f"{r.strength:.2f}",
            f"{r.count_percent:.0f}",
            r.row,
            f"{scores.axis1[name]:.2f}",
            f"<b>{scores.axis2[name]:+.2f}</b>",
        ]
        for name, r in info.iterrows()
    ]
    return table(header, body)


def departure_table(departures: pd.DataFrame) -> str:
    """The departures from the common response as HTML."""
    header = [
        "Умова",
        "Сила ефекту",
        "Пояснює спільна відповідь",
        "Залишок (RMS)",
        "Поріг шуму для залишку",
        "p",
        "Де залишок найбільший",
        *(STAINS[k] for k in STAINS),
    ]
    body = [
        [
            html.escape(name),
            f"{r.strength:.2f}",
            f"{100 * r.explained_share:.0f} %",
            f"<b>{r.remainder_rms:.2f}</b>",
            f"{r.null_threshold:.2f}",
            "&lt;0,001" if r.p_value < P_SHOWN_FROM else f"{r.p_value:.3f}",
            f"{STAINS[r.top_stain]} ({100 * r.top_stain_share:.0f} %)",
            *(f"{r['rms_' + k]:.1f}" for k in STAINS),
        ]
        for name, r in departures.iterrows()
    ]
    return table(header, body)


def close_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Pairs of nearly equal strength, the most alike first."""
    return pairs[pairs.strength_ratio < CLOSE_STRENGTH].sort_values("cosine", ascending=False)


def departure_values(study: Study) -> dict[str, object]:
    """What the notes may say about the departures."""
    departures, info = study.departures, study.inputs.info
    strong = departures[departures.above_noise]
    small = strong[strong.remainder_rms < SMALL_REMAINDER]
    big = strong[strong.remainder_rms >= SMALL_REMAINDER]
    strongest = info.strength.idxmax()
    return {
        "departures": departures,
        "departure_count": len(departures),
        "strong_count": len(strong),
        "small_names": ", ".join(small.index),
        "small_rms_min": small.remainder_rms.min(),
        "small_rms_max": small.remainder_rms.max(),
        "small_unexplained_min": 100 * (1 - small.explained_share.max()),
        "small_unexplained_max": 100 * (1 - small.explained_share.min()),
        "small_threshold_min": small.null_threshold.min(),
        "small_threshold_max": small.null_threshold.max(),
        "big_rms_min": big.remainder_rms.min(),
        "big_rms_max": big.remainder_rms.max(),
        "big_threshold_min": big.null_threshold.min(),
        "big_threshold_max": big.null_threshold.max(),
        "strongest_other": info.strength[info.compound != info.compound[strongest]].max(),
        "explained": 100 * departures.explained_share,
        "typical": 100 * float(departures.explained_share.median()),
        "explained_min": 100 * departures.explained_share.min(),
        "explained_max": 100 * departures.explained_share.max(),
        "direction_median": departures.direction_cosine.median(),
    }


def note_values(study: Study) -> dict[str, object]:
    """Every computed value the notes of the page may refer to."""
    pairs, axes = study.pairs, study.axes
    close = close_pairs(pairs)
    return {
        **departure_values(study),
        "threshold": study.inputs.threshold,
        "feature_count": len(study.inputs.profiles.columns),
        "active_count": len(study.inputs.active),
        "pair_count": len(pairs),
        "draws": DRAWS,
        "d": study.drivers,
        "same_median": pairs[pairs.same_compound].cosine.median(),
        "different_median": pairs[~pairs.same_compound].cosine.median(),
        "close_min": close.cosine.min(),
        "close_max": close.cosine.max(),
        "relations": study.relations,
        "count_direction_median": np.median(study.count_direction),
        "info": study.inputs.info,
        "share1": 100 * axes.share[0],
        "share2": 100 * axes.share[1],
        "energy": 100 * axes.energy.axis2,
        "scores": axes.scores,
        "replicate_sd": axes.replicate_sd,
        "across_doses": study.across_doses,
    }


def likeness_sections(study: Study, values: dict[str, object], notes: Notes) -> str:
    """Questions 1 and 2: effect strength and cell count as drivers of likeness."""
    first = notes.text("strength_heading", default="1. Чи визначає схожість сила ефекту?")
    second = notes.text("count_heading", default="2. Сила ефекту чи кількість клітин?")
    return f"""{notes.text("summary", **values)}
{notes.text("scope", default=SCOPE_DEFAULT, **values)}
<img src='common-response.png'
alt='Схожість пар проти різниці сили; умови на спільній і другій осях'>
<h2>{first}</h2>
{notes.text("strength_intro", **values)}
{drivers_table(study.drivers)}
{notes.text("drivers_reading", **values)}
{close_table(close_pairs(study.pairs))}
{notes.text("close_reading", **values)}
<h2>{second}</h2>
{notes.text("count_or_strength", **values)}"""


def departure_sections(study: Study, values: dict[str, object], notes: Notes) -> str:
    """Question 3: who departs from the common response, and along which axis."""
    return f"""<h2>3. Хто відхиляється від спільної відповіді</h2>
<p>Для кожної умови профіль, очікуваний при її силі ефекту, побудовано лише з трьох
<i>інших</i> сполук (крива через нуль для кожної ознаки). Залишок — те, чого спільна відповідь
не пояснює. Поріг шуму для залишку пораховано окремо для кожної умови симуляцією
({NULL_DRAWS} разів): умову ставлять точно на криву, усім умовам додають шум реплікатів, криву
будують заново. {notes.text("departure_threshold_note", default="", **values)}</p>
{departure_table(study.departures)}
{notes.text("departures", **values)}
<h3>Друга вісь: куди саме відхиляються</h3>
{notes.text("axes_reading", default=AXES_DEFAULT, **values)}
{axes_table(study.inputs.info, study.axes.scores)}
{notes.text("second_axis", **values)}"""


def closing_sections(study: Study, values: dict[str, object], notes: Notes) -> str:
    """Question 4, what can be claimed, the limits and the files."""
    plate = notes.text("plate_heading", default="4. Чи це планшет, а не сполуки?")
    return f"""<h2>{plate}</h2>
{notes.text("plate", **values)}
<h2>Що з цього можна стверджувати</h2>
{notes.text("conclusions", **values)}
{notes.text("limits", default=LIMITS_DEFAULT, **values)}
<p>Файли: <a href='common-response-pairs.csv'>{len(study.pairs)} пар</a> ·
<a href='common-response-drivers.csv'>що пояснює схожість</a> ·
<a href='common-response-conditions.csv'>умови на осях</a> ·
<a href='common-response-departures.csv'>залишки</a> ·
<a href='common-response-axes.csv'>склад осей по ознаках</a> · скрипт
<code>research/common_response.py</code></p>"""


def main() -> None:
    """Compute the tables, draw the figure and write the page."""
    configure_logging()
    notes = Notes("common-response")
    study = run_study()
    draw_figure(study, notes)
    values = note_values(study)
    title = "Спільна відповідь і що лишається від кожної сполуки"
    page = f"""<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'><title>{title}</title>
{CSS}</head><body>
{BACK_LINK}
<h1>{title}</h1>
{likeness_sections(study, values, notes)}
{departure_sections(study, values, notes)}
{closing_sections(study, values, notes)}
</body></html>"""
    write_text("common-response.html", page)
    logger.info("wrote %scommon-response.html", OUT)


if __name__ == "__main__":
    main()
