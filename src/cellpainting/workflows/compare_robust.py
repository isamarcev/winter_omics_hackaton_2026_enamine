"""The part of the comparison that deviates from the warm-up recipe, and says so.

Not a workflow of its own: ``compare`` calls :func:`robust_extension` after
the official numbers are written. Everything here is an addition next to
those numbers, never a replacement, so a reader can always put the two side
by side:

``profiles-pooled.csv``, ``effect_rms_pooled`` in ``effect-measures.csv``
    Spread pooled over the replicates of every condition, because four
    control wells give an unstable scale.
``effect-significance-pooled.csv``
    A null from replicate residuals: the control bootstrap ignores the noise
    of the control mean.
``control-sensitivity.csv``
    One control well left out at a time, to show which scale depends on a
    single well.
``shared-axis*.csv``
    The response the compounds share, and what is left of each without it.

The cell count is left out of these profiles: it is reported on its own, and
keeping it out lets the shared axis be compared with cell loss without the
count sitting on both sides of the comparison.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from cellpainting.analysis.dose_response import direction_consistency, dose_response, sort_doses
from cellpainting.analysis.null_model import effect_significance
from cellpainting.analysis.pooled_scale import (
    control_sensitivity,
    pooled_profiles,
    residual_null,
)
from cellpainting.analysis.shared_axis import group_medians, split_on_shared_axis
from cellpainting.contracts import ProfileTable
from cellpainting.exceptions import EvaluationError
from cellpainting.features import count_feature as find_count_feature
from cellpainting.features import group_by
from cellpainting.preprocessing.pipeline import FittedPreprocessor
from cellpainting.profiling.effect import rms_effect
from cellpainting.reporting.figures import (
    dose_response_figure,
    shared_axis_count_figure,
    shared_axis_figure,
)
from cellpainting.workflows.base import WorkflowContext

logger = logging.getLogger(__name__)

PERCENT = 100.0
FEATURE_GROUPING = "group"


@dataclass(frozen=True)
class RobustExtension:
    """What the extension hands back to the comparison.

    Attributes:
        effects: pooled effect strength per condition, indexed like the profiles.
        metrics: headline numbers to merge into ``metrics.json``.
        notes: a paragraph for the report.
        figures: figures already written.
    """

    effects: pd.Series
    metrics: dict[str, object]
    notes: str
    figures: list[Path] = field(default_factory=list)


def robust_extension(
    context: WorkflowContext,
    table: ProfileTable,
    preprocessor: FittedPreprocessor,
    annotations: pd.DataFrame,
) -> RobustExtension:
    """Compute and write the pooled-scale effect, its null and the shared axis.

    Args:
        context: the run being executed.
        table: well-level profiles.
        preprocessor: the fitted warm-up preprocessing; only its feature list
            and fill values are used.
        annotations: compound and dose per condition, in profile order.
    """
    warmup, settings = context.config.warmup, context.config.analysis
    conditions = table.frame[warmup.condition]
    values = _raw_values(table, preprocessor, warmup.count_feature)
    profiles = pooled_profiles(values, conditions, warmup.control_condition)
    effects = profiles.apply(rms_effect, axis=1).rename("effect_rms_pooled")
    null = residual_null(
        values, conditions, warmup.control_condition, settings.null_draws, context.config.seed
    )
    significance = effect_significance(effects, null, settings.alpha)
    sensitivity = _sensitivity(values, conditions, warmup)
    treated = annotations.compound_id.ne(warmup.control_condition).to_numpy()
    compounds, doses = annotations.compound_id[treated], annotations.dose[treated]
    response = dose_response(effects[treated], compounds, doses)

    run = context.run
    # why: a frame assembled column by column is fragmented; the copy defragments it.
    run.table("profiles-pooled.csv", profiles.copy().reset_index(names="condition_id"))
    run.table("effect-significance-pooled.csv", significance)
    run.table("dose-response-pooled.csv", response)
    if sensitivity is not None:
        run.table("control-sensitivity.csv", sensitivity)
    figures = dose_response_figure(
        effects[treated], compounds, doses, run, context.config.source, "dose response pooled"
    )
    axis = _shared_axis(context, table, profiles.loc[treated], compounds, doses)
    return RobustExtension(
        effects=effects,
        metrics={**_metrics(effects, significance, response, sensitivity), **axis["metrics"]},
        notes=_notes(significance, response, sensitivity) + axis["notes"],
        figures=figures + axis["figures"],
    )


def _raw_values(
    table: ProfileTable, preprocessor: FittedPreprocessor, count_name: str | None
) -> pd.DataFrame:
    """The selected features on their measurement scale, without the cell count."""
    count = count_name or find_count_feature(table.features)
    features = [name for name in preprocessor.features if name != count]
    fill = preprocessor.normalizer.fill[features]
    values = table.frame[features].astype(float).fillna(fill)
    # why: a left-out control well is reported by name, not by row number.
    return values.set_axis(table.frame.well_id.astype(str)) if table.has("well_id") else values


def _sensitivity(values: pd.DataFrame, conditions: pd.Series, warmup) -> pd.DataFrame | None:
    """Leave-one-control-out effects, or nothing when the plate has too few controls."""
    try:
        return control_sensitivity(values, conditions, warmup.control_condition, warmup.ddof)
    except EvaluationError as error:
        logger.info("skipping the control sensitivity check: %s", error)
        return None


def _spread_ratio(sensitivity: pd.DataFrame, column: str) -> float:
    """Median over conditions of largest / smallest effect across left-out wells."""
    grouped = sensitivity.groupby("condition_id", sort=False)[column]
    return float((grouped.max() / grouped.min()).median())


def _metrics(
    effects: pd.Series,
    significance: pd.DataFrame,
    response: pd.DataFrame,
    sensitivity: pd.DataFrame | None,
) -> dict[str, object]:
    """Headline numbers of the pooled scale."""
    metrics: dict[str, object] = {
        "effect_rms_pooled": effects.round(3).to_dict(),
        "conditions_above_noise_pooled": int(significance.above_noise.sum()),
        "null_threshold_pooled": round(float(significance.null_threshold.iloc[0]), 3),
        "monotonic_pooled": response.set_index("compound_id").monotonic.to_dict(),
    }
    if sensitivity is not None:
        metrics["control_leave_one_out_ratio"] = round(_spread_ratio(sensitivity, "effect_rms"), 2)
        metrics["control_leave_one_out_ratio_pooled"] = round(
            _spread_ratio(sensitivity, "effect_rms_pooled"), 2
        )
    return metrics


def _notes(
    significance: pd.DataFrame, response: pd.DataFrame, sensitivity: pd.DataFrame | None
) -> str:
    """The deviation from the warm-up scale, stated with its reason."""
    weak = significance.loc[~significance.above_noise, "condition_id"].tolist()
    broken = response.loc[~response.monotonic, "compound_id"].tolist()
    stability = (
        ""
        if sensitivity is None
        else (
            " Без однієї контрольної лунки офіційна сила ефекту змінюється в "
            f"{_spread_ratio(sensitivity, 'effect_rms'):.1f} раза (медіана по умовах), "
            f"на об'єднаному розкиді — в {_spread_ratio(sensitivity, 'effect_rms_pooled'):.2f}."
        )
    )
    return (
        " Відхилення від warm-up: поруч з офіційним z-score пораховано профіль на розкиді, "
        "об'єднаному по реплікатах усіх умов (effect_rms_pooled), бо чотири лунки DMSO дають "
        "нестійкий масштаб." + stability + " Поріг шуму для цієї міри побудований із залишків "
        "реплікатів і враховує шум контрольного середнього: "
        f"{float(significance.null_threshold.iloc[0]):.2f}; нижче порога: "
        f"{', '.join(map(str, weak)) or 'жодної умови'}. "
        f"Немонотонна залежність від дози на цій шкалі: {', '.join(map(str, broken)) or 'немає'}."
        " Припущення: шум між лунками однаковий в усіх умовах."
    )


def _axis_mask(compounds: pd.Series, doses: pd.Series, skip: int) -> pd.Series:
    """Which conditions may define a shared axis: all but the weakest doses of a compound."""
    ranks = pd.Series(0, index=compounds.index)
    for _, rows in doses.groupby(compounds.to_numpy(), sort=False):
        order = sort_doses(list(rows))
        ranks.loc[rows.index] = rows.map(order.index)
    return ranks.ge(skip)


def _shared_axis(
    context: WorkflowContext,
    table: ProfileTable,
    profiles: pd.DataFrame,
    compounds: pd.Series,
    doses: pd.Series,
) -> dict[str, object]:
    """Split the pooled profiles into the shared response and each compound's remainder."""
    settings, warmup = context.config.analysis, context.config.warmup
    mask = _axis_mask(compounds, doses, settings.shared_axis_skip_doses)
    if compounds[mask.to_numpy()].nunique() < 2:
        logger.info("fewer than two compounds with a usable dose; skipping the shared axis")
        return {"metrics": {}, "notes": "", "figures": []}
    summary, residuals = split_on_shared_axis(profiles, compounds, mask)
    # why: the summary is ordered by compound, the annotations by condition.
    by_condition = pd.DataFrame(
        {"dose": doses.to_numpy(), "defines_axis": mask.to_numpy()}, index=profiles.index
    ).reindex(summary.condition_id)
    summary.insert(2, "dose", by_condition.dose.to_numpy())
    summary.insert(3, "defines_axis", by_condition.defines_axis.to_numpy())
    counts = _count_percent(table, warmup).reindex(summary.condition_id).to_numpy()
    summary.insert(4, "count_percent_of_control", counts)

    run, title = context.run, context.config.source
    run.table("shared-axis.csv", summary)
    _write_residuals(context, residuals, compounds, doses)
    strong = summary[summary.defines_axis]
    correlation = float(
        np.corrcoef(summary.shared_rms, np.log(summary.count_percent_of_control))[0, 1]
    )
    return {
        "metrics": {
            "shared_fraction_min": round(float(strong.shared_fraction.min()), 3),
            "shared_fraction_max": round(float(strong.shared_fraction.max()), 3),
            "shared_axis_count_correlation": round(correlation, 3),
        },
        "notes": (
            " Спільна вісь (оцінена для кожної сполуки лише з інших сполук) пояснює "
            f"{strong.shared_fraction.min():.0%}–{strong.shared_fraction.max():.0%} профілю на "
            "дозах, що її визначають; її величина корелює з логарифмом кількості клітин "
            f"(r = {correlation:+.2f}). Це опис, а не виміряна токсичність; залишки різних "
            "сполук пораховані відносно різних осей."
        ),
        "figures": shared_axis_figure(summary, run, title)
        + shared_axis_count_figure(summary, run, title),
    }


def _write_residuals(
    context: WorkflowContext, residuals: pd.DataFrame, compounds: pd.Series, doses: pd.Series
) -> None:
    """Each compound's remainder: per feature, per feature group, and across doses."""
    run = context.run
    run.table("shared-axis-residuals.csv", residuals.reset_index(names="condition_id"))
    groups = group_medians(residuals, group_by(list(residuals.columns), FEATURE_GROUPING))
    run.table("shared-axis-residual-groups.csv", groups.reset_index(names="feature_group"))
    run.table(
        "shared-axis-residual-direction.csv", direction_consistency(residuals, compounds, doses)
    )


def _count_percent(table: ProfileTable, warmup) -> pd.Series:
    """Mean cell count of every condition as a percentage of the control."""
    feature = warmup.count_feature or find_count_feature(table.features)
    if feature is None:
        raise EvaluationError("No cell-count feature; name it in warmup.count_feature")
    means = table.frame.groupby(warmup.condition, sort=False)[feature].mean()
    return PERCENT * means / means[warmup.control_condition]
