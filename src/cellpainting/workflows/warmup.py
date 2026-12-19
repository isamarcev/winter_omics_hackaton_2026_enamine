"""The official warm-up: six steps, no deviations.

This workflow exists to be boring. It reproduces the organizers' recipe and
nothing else, because warm-up is pass/fail and a clever variant here costs the
whole submission. Every improvement we believe in belongs to the main
analysis, where a deviation can be argued for.

Outputs, with the names the organizers asked for:

``warmup_metrics.csv``
    13 conditions by cell count, effect strength and reproducibility.
``condition_profiles.csv``
    13 morphological profiles — the median z-score of four replicates.
``normalized_wells.csv``
    52 wells by selected features, z-scored against DMSO.
``feature_selection.csv``
    every input feature with the reason it was kept or dropped.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import pandas as pd

from cellpainting.config import WarmupConfig
from cellpainting.contracts import ProfileTable
from cellpainting.exceptions import WorkflowError
from cellpainting.features import count_feature as find_count_feature
from cellpainting.features import group_by
from cellpainting.preprocessing.normalize import Normalizer
from cellpainting.preprocessing.pipeline import FittedPreprocessor
from cellpainting.profiling.cell_count import cell_count_summary
from cellpainting.profiling.effect import effect_table
from cellpainting.profiling.reproducibility import condition_reproducibility
from cellpainting.profiling.selection import selection_report, warmup_selection
from cellpainting.reporting.figures import dose_response_figure, profile_heatmap
from cellpainting.workflows.base import WorkflowContext, WorkflowResult, register_workflow

logger = logging.getLogger(__name__)

#: Columns of ``warmup_metrics.csv``, in the order the organizers list them.
METRIC_COLUMNS: list[str] = [
    "condition_id",
    "compound_id",
    "dose",
    "wells",
    "mean_count",
    "cv_percent",
    "count_percent_of_control",
    "effect_rms",
    "reproducibility",
    "has_signal",
]


@register_workflow("warmup")
def run(context: WorkflowContext) -> WorkflowResult:
    """Run the six warm-up steps and write the four required tables."""
    settings = context.config.warmup
    table = context.table
    counts = _cell_counts(table, settings)
    preprocessor = fit_warmup_preprocessor(table, settings, context.config.preprocessing)
    processed = preprocessor.apply(table)

    conditions = _condition_labels(table, settings)
    profiles = processed.groupby(conditions, sort=False).median()
    groups = group_by(preprocessor.features, settings.group_by)
    effects = effect_table(profiles, groups)
    agreement = condition_reproducibility(processed, conditions)

    metrics_table = _assemble(table, counts, profiles, effects, agreement, settings)
    _write_tables(context, metrics_table, profiles, processed, table, preprocessor)
    return WorkflowResult(
        metrics=_metrics(metrics_table, preprocessor, settings),
        processed=processed,
        preprocessor=preprocessor,
        notes=_notes(metrics_table, settings),
        figures=_figures(context, profiles, metrics_table, groups),
    )


def _figures(
    context: WorkflowContext,
    profiles: pd.DataFrame,
    metrics_table: pd.DataFrame,
    groups: dict[str, list[str]],
) -> list:
    """The fingerprint heatmap, and the dose series when doses are annotated."""
    run, title = context.run, context.config.source
    figures = profile_heatmap(profiles, groups, run, title)
    control = context.config.warmup.control_condition
    treated = metrics_table.loc[metrics_table.condition_id.ne(control)]
    if {"compound_id", "dose"} <= set(treated.columns) and not treated.empty:
        figures += dose_response_figure(
            treated.effect_rms, treated.compound_id, treated.dose, run, title
        )
    return figures


def fit_warmup_preprocessor(
    table: ProfileTable, settings: WarmupConfig, preprocessing
) -> FittedPreprocessor:
    """Steps 2 and 3: official feature selection, then z-score against DMSO.

    Args:
        table: well-level profiles, all 52 wells.
        settings: the warm-up recipe.
        preprocessing: the preprocessing section, used only for its
            normalization labels.

    Returns:
        A preprocessor whose selection follows the official rules and whose
        normalizer is a plain z-score fitted on the control wells.
    """
    control = _control_mask(table, settings)
    selection = warmup_selection(
        table.feature_matrix,
        control,
        cv_threshold=settings.cv_threshold,
        correlation=settings.correlation,
        correlation_scope=settings.correlation_scope,
        ddof=settings.ddof,
    )
    normalization = replace(
        preprocessing.normalization, strategy="standard", scope="controls", ddof=settings.ddof
    )
    normalizer = Normalizer(normalization).fit(table.subset(control), selection.kept)
    return FittedPreprocessor(selection, normalizer)


def _control_mask(table: ProfileTable, settings: WarmupConfig) -> pd.Series:
    """The DMSO wells, found by condition name.

    Raises:
        WorkflowError: the table has no condition column or no control wells.
    """
    conditions = _condition_labels(table, settings)
    control = conditions.eq(settings.control_condition)
    if not control.any():
        raise WorkflowError(
            f"No wells with {settings.condition} == {settings.control_condition!r}. "
            "Attach the plate map with schema.plate_map, or set warmup.control_condition."
        )
    return control


def _condition_labels(table: ProfileTable, settings: WarmupConfig) -> pd.Series:
    """The condition of every well."""
    if not table.has(settings.condition):
        raise WorkflowError(
            f"The table has no {settings.condition!r} column; attach a plate map first"
        )
    return table.frame[settings.condition]


def _cell_counts(table: ProfileTable, settings: WarmupConfig) -> pd.DataFrame:
    """Step 1, on the raw counts — before any normalization."""
    feature = settings.count_feature or find_count_feature(table.features)
    if feature is None:
        raise WorkflowError("No nuclei-count feature found; name it in warmup.count_feature")
    logger.info("counting cells by %r", feature)
    return cell_count_summary(
        table.frame,
        feature,
        condition=settings.condition,
        control=settings.control_condition,
        ddof=settings.ddof,
    )


def _assemble(
    table: ProfileTable,
    counts: pd.DataFrame,
    profiles: pd.DataFrame,
    effects: pd.DataFrame,
    agreement: pd.DataFrame,
    settings: WarmupConfig,
) -> pd.DataFrame:
    """Join the six steps into the one table the organizers asked for."""
    annotations = _annotations(table, settings)
    merged = (
        counts.rename(columns={settings.condition: "condition_id"})
        .merge(effects.reset_index(names="condition_id"), on="condition_id", how="left")
        .merge(agreement, on="condition_id", how="left", suffixes=("", "_agreement"))
        .merge(annotations, on="condition_id", how="left")
    )
    merged["has_signal"] = merged.reproducibility.ge(settings.reproducibility_threshold)
    ordered = [column for column in METRIC_COLUMNS if column in merged.columns]
    rest = [column for column in merged.columns if column not in ordered]
    is_control = merged.condition_id.eq(settings.control_condition)
    rows = pd.concat([merged[is_control], merged[~is_control]], ignore_index=True)
    return rows[ordered + rest]


def _annotations(table: ProfileTable, settings: WarmupConfig) -> pd.DataFrame:
    """Compound and dose per condition, when the plate map supplied them."""
    columns = [column for column in ("compound_id", "dose") if table.has(column)]
    frame = table.frame[[settings.condition] + columns].drop_duplicates()
    return frame.rename(columns={settings.condition: "condition_id"})


def _write_tables(
    context: WorkflowContext,
    metrics_table: pd.DataFrame,
    profiles: pd.DataFrame,
    processed: pd.DataFrame,
    table: ProfileTable,
    preprocessor: FittedPreprocessor,
) -> None:
    """Write the four deliverables under the names the organizers use."""
    run = context.run
    run.table("warmup_metrics.csv", metrics_table)
    run.table("condition_profiles.csv", profiles.reset_index(names="condition_id"))
    run.table(
        "normalized_wells.csv",
        table.frame[_identifier_columns(table)].join(processed),
    )
    run.table("feature_selection.csv", selection_report(table.features, preprocessor.selection))


def _identifier_columns(table: ProfileTable) -> list[str]:
    """The identifiers worth carrying next to the normalized wells."""
    wanted = ["sample_id", "plate_id", "well_id", "compound_id", "dose", "condition_id"]
    return [column for column in wanted if table.has(column)]


def _metrics(
    metrics_table: pd.DataFrame, preprocessor: FittedPreprocessor, settings: WarmupConfig
) -> dict:
    """The numbers the run report shows."""
    indexed = metrics_table.set_index("condition_id")
    return {
        "conditions": int(len(metrics_table)),
        "features_kept": len(preprocessor.features),
        "conditions_with_signal": int(metrics_table.has_signal.sum()),
        "reproducibility_threshold": settings.reproducibility_threshold,
        "effect_strength": indexed.effect_rms.round(3).to_dict(),
        "reproducibility": indexed.reproducibility.round(3).to_dict(),
        "count_percent_of_control": indexed.count_percent_of_control.round(1).to_dict(),
        "selection": preprocessor.selection.summary(),
    }


def _notes(metrics_table: pd.DataFrame, settings: WarmupConfig) -> str:
    """One sentence a biologist can read without the table."""
    weak = metrics_table.loc[~metrics_table.has_signal, "condition_id"].tolist()
    weak_note = (
        f" Нижча відтворюваність (< {settings.reproducibility_threshold}): {', '.join(weak)}."
        if weak
        else " Усі умови відтворювані."
    )
    return f"Офіційний warm-up: {len(metrics_table)} умов, жодної лунки не виключено." + weak_note
