"""Figures a workflow asks for by name.

Unlike :mod:`cellpainting.reporting.plots`, which draws the same QC and PCA
for every run, these need to be told what a condition, a channel and a dose
are. A workflow builds them and hands the paths back in its result; the
report embeds whatever it is given and still knows nothing about the task.

The colours come from :mod:`cellpainting.reporting.branding`, so the channel
bands here, the report accents and the logo stay one palette.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402

from cellpainting.exceptions import EvaluationError  # noqa: E402
from cellpainting.reporting.artifacts import RunDir  # noqa: E402
from cellpainting.reporting.branding import CHANNELS  # noqa: E402

logger = logging.getLogger(__name__)

HEATMAP_COLORMAP = "RdBu_r"
#: Colour range of a z-score heatmap, as a percentile of |z|: one extreme
#: feature must not flatten everything else into white.
COLOR_PERCENTILE = 98
MIN_COLOR_RANGE = 0.5
ROW_HEIGHT = 0.34
UNKNOWN_GROUP_COLOUR = "#9aa3b0"
CONTROL_COLOUR = "#6b7280"
#: One colour per compound, taken from the channel palette so figures match the report.
COMPOUND_COLOURS: tuple[str, ...] = (*CHANNELS.values(), "#8E5BD0", "#14A3A8")
#: Marker area per dose rank: a stronger dose is a larger point.
DOSE_SIZES: tuple[int, ...] = (30, 70, 120)
PAIR_COLOURS: tuple[str, ...] = ("#9aa3b0", CHANNELS["DNA"], CHANNELS["Mito"])


def profile_heatmap(
    profiles: pd.DataFrame,
    groups: dict[str, list[str]],
    run: RunDir,
    title: str,
    name: str = "morphological profiles",
) -> list[Path]:
    """The fingerprint plot: conditions by features, blocked by channel.

    Features are ordered so that each channel forms one contiguous block,
    with a coloured band naming it. Red is above the control, blue below, and
    the scale is symmetric so that direction reads at a glance.

    Args:
        profiles: conditions by features, z-scored.
        groups: group name to the features it contains, as parsed from the
            feature names.
        run: the run directory to write into.
        title: the run title used in the figure heading.
        name: the file name stem.

    Returns:
        A single-element list with the figure path, or an empty list when
        there is nothing to draw.
    """
    ordered, spans = _order_by_group(profiles, groups)
    if ordered.empty:
        return []
    limit = _colour_limit(ordered)
    height = max(2.5, ROW_HEIGHT * len(ordered) + 1.6)
    figure, axes = plt.subplots(figsize=(10, height))
    image = axes.imshow(
        ordered.to_numpy(dtype=float),
        aspect="auto",
        cmap=HEATMAP_COLORMAP,
        vmin=-limit,
        vmax=limit,
        interpolation="nearest",
    )
    axes.set_yticks(range(len(ordered)), ordered.index)
    axes.set_xticks([])
    axes.set_xlabel(f"{ordered.shape[1]} ознак, згрупованих по каналах")
    _draw_group_bands(axes, spans, len(ordered))
    figure.colorbar(image, ax=axes, label="z-score vs DMSO", shrink=0.8)
    return [_save(figure, axes, run, title, name, pad=16.0)]


def channel_heatmap(
    group_effects: pd.DataFrame, run: RunDir, title: str, name: str = "channel effect"
) -> list[Path]:
    """Effect strength per condition and channel, as a compact heatmap.

    Each cell is an RMS, never a mean of signed z-scores: averaging opposite
    directions would hide a strong effect by cancelling it out.
    """
    if group_effects.empty:
        return []
    group_effects = group_effects[_channel_order(list(group_effects.columns))]
    height = max(2.5, ROW_HEIGHT * len(group_effects) + 1.6)
    figure, axes = plt.subplots(figsize=(1.3 * len(group_effects.columns) + 4, height))
    values = group_effects.to_numpy(dtype=float)
    image = axes.imshow(values, aspect="auto", cmap="magma_r", interpolation="nearest")
    axes.set_xticks(range(len(group_effects.columns)), group_effects.columns)
    axes.set_yticks(range(len(group_effects)), group_effects.index)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axes.text(
                column,
                row,
                f"{values[row, column]:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color=_label_colour(values[row, column], values),
            )
    figure.colorbar(image, ax=axes, label="RMS z у каналі", shrink=0.8)
    return [_save(figure, axes, run, title, name)]


def dose_response_figure(
    effects: pd.Series,
    compounds: pd.Series,
    doses: pd.Series,
    run: RunDir,
    title: str,
    name: str = "dose response",
) -> list[Path]:
    """Effect strength against dose, one line per compound.

    Three concentrations are three points: they are plotted as points joined
    for readability, and nothing is fitted or extrapolated between them.

    Raises:
        EvaluationError: the three series are not aligned.
    """
    from cellpainting.analysis.dose_response import sort_doses

    if not len(effects) == len(compounds) == len(doses):
        raise EvaluationError("Effects, compounds and doses must be aligned")
    frame = pd.DataFrame(
        {
            "effect": effects.to_numpy(dtype=float),
            "compound_id": compounds.to_numpy(),
            "dose": doses.to_numpy(),
        }
    )
    if frame.empty:
        return []
    order = sort_doses(list(frame.dose.unique()))
    positions = {dose: index for index, dose in enumerate(order)}
    figure, axes = plt.subplots(figsize=(7, 4.5))
    for compound, rows in frame.groupby("compound_id", sort=True):
        ranked = rows.assign(x=rows.dose.map(positions)).sort_values("x")
        axes.plot(ranked.x, ranked.effect, marker="o", label=str(compound))
    axes.set_xticks(range(len(order)), order)
    axes.set_xlabel("Концентрація")
    axes.set_ylabel("Сила ефекту (RMS z)")
    axes.set_ylim(bottom=0)
    axes.grid(axis="y", alpha=0.25)
    axes.legend(frameon=False, fontsize=8)
    return [_save(figure, axes, run, title, name)]


def _channel_order(columns: list[str]) -> list[str]:
    """Channels in palette order, anything else after them."""
    known = [name for name in CHANNELS if name in columns]
    return known + [name for name in columns if name not in known]


def column_effect_figure(
    effect: pd.DataFrame, run: RunDir, title: str, name: str = "plate column effect"
) -> list[Path]:
    """Offset strength per plate column against the permutation threshold.

    The bar is what the column does to every condition alike; the line is
    what shuffling the column labels produces. A bar above the line is the
    plate, not the compound.
    """
    if effect.empty:
        return []
    figure, axes = plt.subplots(figsize=(6, 4))
    colours = ["#E05555" if flag else "#9aa3b0" for flag in effect.stands_out]
    axes.bar([str(column) for column in effect.column], effect.offset_rms, color=colours)
    threshold = float(effect.null_threshold.iloc[0])
    if np.isfinite(threshold):
        axes.axhline(threshold, color="black", lw=1, ls="--", label="поріг перестановочного нуля")
        axes.set_ylim(0, max(threshold, float(effect.offset_rms.max())) * 1.3)
        axes.legend(frameon=False, fontsize=8, loc="upper left")
    axes.set_xlabel("Колонка планшета")
    axes.set_ylabel("RMS відхилення всередині умови")
    axes.grid(axis="y", alpha=0.25)
    return [_save(figure, axes, run, title, name)]


def similarity_clustermap(
    matrix: pd.DataFrame, run: RunDir, title: str, metric: str = "pearson"
) -> list[Path]:
    """The similarity matrix with conditions reordered by hierarchical clustering.

    Average linkage on ``1 - similarity`` (or on the distance itself for
    Euclidean). The tree only reorders rows: where a branch is cut, and so how
    many clusters there "are", is a choice this figure does not make.
    """
    if len(matrix) < 3:
        return []
    values = matrix.to_numpy(dtype=float)
    distance = values.copy() if metric == "euclidean" else 1.0 - values
    distance = np.clip((distance + distance.T) / 2.0, 0.0, None)
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance, checks=False), method="average")
    side = max(5.5, 0.42 * len(matrix) + 2.5)
    figure, axes = plt.subplots(figsize=(side + 1.5, side))
    # why: an inset keeps the tree glued to the rows and lets tight_layout work.
    tree_axes = axes.inset_axes([-0.2, 0.0, 0.19, 1.0])
    order = dendrogram(tree, orientation="left", ax=tree_axes, no_labels=True, color_threshold=0)[
        "leaves"
    ][::-1]
    tree_axes.axis("off")
    ordered = matrix.iloc[order, order]
    diverging = metric != "euclidean"
    image = axes.imshow(
        ordered.to_numpy(dtype=float),
        cmap=HEATMAP_COLORMAP if diverging else "magma",
        vmin=-1 if diverging else None,
        vmax=1 if diverging else None,
        interpolation="nearest",
        aspect="auto",
    )
    axes.set_xticks(range(len(ordered)), ordered.columns, rotation=90, fontsize=7)
    axes.set_yticks(range(len(ordered)), ordered.index, fontsize=7)
    axes.yaxis.tick_right()
    figure.colorbar(image, ax=axes, label=metric, shrink=0.7, pad=0.22)
    return [_save(figure, axes, run, title, f"similarity {metric} clustered")]


def embedding_figure(
    coordinates: pd.DataFrame,
    compounds: pd.Series,
    doses: pd.Series,
    run: RunDir,
    title: str,
    name: str,
    control: str = "DMSO",
) -> list[Path]:
    """Wells in two dimensions: colour is the compound, size is the dose.

    Raises:
        EvaluationError: the labels are not aligned with the coordinates.
    """
    from cellpainting.analysis.dose_response import sort_doses

    if not len(coordinates) == len(compounds) == len(doses):
        raise EvaluationError("Compounds and doses must be aligned with the coordinates")
    compound = pd.Series(compounds.to_numpy())
    dose = pd.Series(doses.to_numpy())
    treated_doses = sort_doses(list(dose[compound.ne(control)].unique()))
    sizes = {
        label: DOSE_SIZES[min(rank, len(DOSE_SIZES) - 1)]
        for rank, label in enumerate(treated_doses)
    }
    figure, axes = plt.subplots(figsize=(7.5, 5.5))
    points = coordinates.to_numpy(dtype=float)
    names = [control] * bool(compound.eq(control).any()) + sorted(set(compound) - {control})
    palette = iter(COMPOUND_COLOURS * (1 + len(names) // len(COMPOUND_COLOURS)))
    handles = []
    for label in names:
        rows = compound.eq(label).to_numpy()
        colour = CONTROL_COLOUR if label == control else next(palette)
        axes.scatter(
            points[rows, 0],
            points[rows, 1],
            s=[sizes.get(value, DOSE_SIZES[0]) for value in dose[rows]],
            color=colour,
            marker="x" if label == control else "o",
            alpha=0.85,
            linewidths=1.2 if label == control else 0.4,
            edgecolors=None if label == control else "white",
        )
        handles.append(Patch(color=colour, label=str(label)))
    handles += [
        Line2D([], [], ls="", marker="o", color="#444", markersize=np.sqrt(size), label=label)
        for label, size in sizes.items()
    ]
    explained = coordinates.attrs.get("explained") or []
    labels = [
        f"{axis} ({share:.0%})" if share is not None else axis
        for axis, share in zip(coordinates.columns, [*explained, None, None], strict=False)
    ]
    axes.set_xlabel(labels[0])
    axes.set_ylabel(labels[1])
    axes.legend(
        handles=handles, frameon=False, fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left"
    )
    return [_save(figure, axes, run, title, name)]


def pair_similarity_figure(
    pairs: pd.DataFrame, run: RunDir, title: str, name: str = "well pair similarity"
) -> list[Path]:
    """How alike two wells are, by how they are related.

    Three distributions: replicates of one condition, different doses of one
    compound, and different compounds. The compounds are distinguishable to
    the extent that the middle one sits above the last.
    """
    from cellpainting.analysis.separability import PAIR_KINDS

    order = [kind for kind in PAIR_KINDS if (pairs.kind == kind).any()]
    if not order:
        return []
    figure, axes = plt.subplots(figsize=(7, 4.2))
    generator = np.random.default_rng(0)
    for position, kind in enumerate(order):
        values = pairs.loc[pairs.kind == kind, "similarity"].to_numpy(dtype=float)
        colour = PAIR_COLOURS[position % len(PAIR_COLOURS)]
        jitter = generator.uniform(-0.16, 0.16, size=values.size)
        axes.scatter(np.full(values.size, position) + jitter, values, s=7, alpha=0.35, color=colour)
        axes.boxplot(
            values,
            positions=[position],
            widths=0.5,
            showfliers=False,
            medianprops={"color": "black"},
        )
    axes.set_xticks(
        range(len(order)), [f"{kind}\n(n={int((pairs.kind == kind).sum())})" for kind in order]
    )
    axes.set_ylabel("Подібність двох лунок")
    axes.grid(axis="y", alpha=0.25)
    return [_save(figure, axes, run, title, name)]


def shared_axis_figure(
    summary: pd.DataFrame, run: RunDir, title: str, name: str = "shared axis"
) -> list[Path]:
    """How much of every profile is the response the compounds share.

    A stacked bar per condition on the squared scale, where the two parts add
    up exactly: grey is the projection on the shared axis, the compound's
    colour is what is left. The share is printed above the bar.
    """
    if summary.empty:
        return []
    palette = _compound_palette(summary.compound_id)
    shared, residual = np.square(summary.shared_rms), np.square(summary.residual_rms)
    positions = np.arange(len(summary))
    figure, axes = plt.subplots(figsize=(max(7.0, 0.62 * len(summary)), 4.6))
    axes.bar(positions, shared, color=UNKNOWN_GROUP_COLOUR)
    axes.bar(positions, residual, bottom=shared, color=summary.compound_id.map(palette).tolist())
    for position, row in zip(positions, summary.itertuples(), strict=True):
        axes.text(
            position,
            row.effect_rms**2,
            f"{row.shared_fraction:.0%}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes.set_xticks(positions, summary.condition_id, rotation=60, ha="right", fontsize=8)
    axes.set_ylabel("Енергія профілю (середній z², об'єднаний розкид)")
    handles = [Patch(color=UNKNOWN_GROUP_COLOUR, label="спільна вісь")] + [
        Patch(color=colour, label=f"власний залишок: {compound}")
        for compound, colour in palette.items()
    ]
    axes.legend(handles=handles, frameon=False, fontsize=8)
    return [_save(figure, axes, run, title, name)]


def shared_axis_count_figure(
    summary: pd.DataFrame, run: RunDir, title: str, name: str = "shared axis vs cell count"
) -> list[Path]:
    """The size of the shared response against the cells that are left.

    One line per compound through its doses; the x axis runs from a full well
    to an empty one, so a shared axis that follows cell loss climbs to the right.
    """
    from cellpainting.analysis.dose_response import sort_doses

    if summary.empty:
        return []
    palette = _compound_palette(summary.compound_id)
    figure, axes = plt.subplots(figsize=(7, 4.5))
    for compound, rows in summary.groupby("compound_id", sort=False):
        order = sort_doses(list(rows.dose))
        ranked = rows.set_index("dose").loc[order]
        axes.plot(
            ranked.count_percent_of_control,
            ranked.shared_rms,
            marker="o",
            color=palette[compound],
            label=str(compound),
        )
        for dose, row in ranked.iterrows():
            axes.annotate(
                str(dose),
                (row.count_percent_of_control, row.shared_rms),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7,
                color=palette[compound],
            )
    axes.invert_xaxis()
    axes.set_xlabel("Клітин, % від контролю")
    axes.set_ylabel("Величина по спільній осі (RMS z)")
    axes.grid(alpha=0.25)
    axes.legend(frameon=False, fontsize=8)
    return [_save(figure, axes, run, title, name)]


def well_strip_figure(
    wells: pd.DataFrame, run: RunDir, title: str, name: str = "derived quantities"
) -> list[Path]:
    """Every well of every condition, one panel per quantity.

    With three replicates a bar would hide the only thing worth seeing: where
    the individual wells sit against the spread of the control wells.

    Args:
        wells: long table with ``label``, ``condition_id`` and
            ``percent_of_control`` — the change of one well in percent.
        run: the run directory.
        title: dataset title.
        name: figure name.
    """
    labels = list(dict.fromkeys(wells.label))
    if not labels:
        return []
    conditions = list(dict.fromkeys(wells.condition_id))
    figure, panels = plt.subplots(
        1, len(labels), figsize=(3.6 * len(labels), 4.0), sharey=True, squeeze=False
    )
    for axes, label in zip(panels[0], labels, strict=True):
        rows = wells[wells.label == label]
        for position, condition in enumerate(conditions):
            values = rows.loc[rows.condition_id == condition, "percent_of_control"].to_numpy()
            spread = np.linspace(-0.15, 0.15, values.size) if values.size > 1 else np.zeros(1)
            colour = CONTROL_COLOUR if position == 0 else COMPOUND_COLOURS[0]
            axes.scatter(position + spread, values, s=26, color=colour, zorder=3)
            axes.hlines(values.mean(), position - 0.28, position + 0.28, color="black", lw=1.4)
        axes.axhline(0, color=UNKNOWN_GROUP_COLOUR, lw=0.8)
        axes.set_xticks(range(len(conditions)), conditions, rotation=45, ha="right", fontsize=8)
        axes.set_title(label, fontsize=9)
    panels[0][0].set_ylabel("% від середнього контролю")
    figure.suptitle(f"{title} | {name}", fontsize=10)
    destination = run.figure_path(name)
    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)
    logger.info("wrote figure %s", destination)
    return [destination]


def _compound_palette(compounds: pd.Series) -> dict[object, str]:
    """One colour per compound, in order of first appearance."""
    return {
        compound: COMPOUND_COLOURS[index % len(COMPOUND_COLOURS)]
        for index, compound in enumerate(dict.fromkeys(compounds))
    }


def _order_by_group(
    profiles: pd.DataFrame, groups: dict[str, list[str]]
) -> tuple[pd.DataFrame, list[tuple[str, int, int]]]:
    """Reorder the columns into channel blocks and report where each starts."""
    ordered_groups = _channel_order(list(groups))
    columns: list[str] = []
    spans: list[tuple[str, int, int]] = []
    for group in ordered_groups:
        present = [feature for feature in groups[group] if feature in profiles.columns]
        if not present:
            continue
        spans.append((group, len(columns), len(columns) + len(present)))
        columns += present
    return profiles[columns], spans


def _colour_limit(values: pd.DataFrame) -> float:
    """A symmetric colour range that one outlier cannot blow out."""
    magnitudes = np.abs(values.to_numpy(dtype=float))
    finite = magnitudes[np.isfinite(magnitudes)]
    limit = float(np.percentile(finite, COLOR_PERCENTILE)) if finite.size else MIN_COLOR_RANGE
    return max(limit, MIN_COLOR_RANGE)


def _draw_group_bands(axes, spans: list[tuple[str, int, int]], rows: int) -> None:
    """A coloured band above the heatmap, one per channel, with a legend."""
    handles = []
    for group, start, stop in spans:
        colour = CHANNELS.get(group, UNKNOWN_GROUP_COLOUR)
        axes.axvspan(
            start - 0.5, stop - 0.5, ymin=1.0, ymax=1.03, color=colour, clip_on=False, lw=0
        )
        if start:
            axes.axvline(start - 0.5, color="white", lw=0.8)
        handles.append(Patch(color=colour, label=f"{group} ({stop - start})"))
    axes.set_ylim(rows - 0.5, -0.5)
    axes.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=min(len(handles), 5),
        frameon=False,
        fontsize=8,
    )


def _label_colour(value: float, values: np.ndarray) -> str:
    """Readable text on a dark or light cell."""
    finite = values[np.isfinite(values)]
    ceiling = float(finite.max()) if finite.size else 1.0
    return "white" if ceiling and value > 0.6 * ceiling else "black"


def _save(figure, axes, run: RunDir, title: str, name: str, pad: float = 6.0) -> Path:
    """Title, lay out and write one figure.

    ``pad`` leaves room for the channel band a heatmap draws above its axes.
    """
    axes.set_title(f"{title} | {name}", fontsize=10, pad=pad)
    destination = run.figure_path(name)
    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)
    logger.info("wrote figure %s", destination)
    return destination
