"""Compare the four compounds — the main task, one artifact per question.

The profiles are the warm-up profiles: deviating from the official recipe
*and* from the official preprocessing at the same time would make every
difference unattributable. What this workflow adds are the five answers.

| Question | Artifact |
|---|---|
| 1. How different is a condition from the control? | ``effect-measures.csv`` |
| 2. Does the effect follow the dose? | ``dose-response.csv``, ``dose-direction.csv`` |
| 3. What changes? | ``group-effects.csv``, ``top-features.csv`` |
| 4. Can the compounds be told apart? | ``similarity-*.csv``, ``nearest-conditions.csv`` |
| 4, per well: how reliably? | ``separability*.csv`` |
| 5. What does the picture show? | ``embedding-*.csv`` and the figures drawn from them |
| — the trap | ``count-dependence.csv``, ``density-sensitivity.csv`` |

The declared deviations from the warm-up recipe — a pooled scale with its own
null, and the shared axis — are computed in
:mod:`cellpainting.workflows.compare_robust` and written next to these.
"""

from __future__ import annotations

import logging

import pandas as pd

from cellpainting.analysis.density import (
    compare_rankings,
    count_dependence,
    density_independent_features,
    within_condition_dependence,
)
from cellpainting.analysis.dose_response import direction_consistency, dose_response
from cellpainting.analysis.embedding import embed
from cellpainting.analysis.null_model import (
    bootstrap_null,
    effect_significance,
    reproducibility_null,
)
from cellpainting.analysis.plate_position import (
    column_driven_features,
    column_effect,
    column_offsets,
    variance_share,
)
from cellpainting.analysis.separability import (
    LEAVE_CONDITION,
    LEAVE_WELL,
    classify_wells,
    confusion,
    pair_summary,
    pair_table,
    separability_summary,
    separation_null,
    well_similarity,
)
from cellpainting.analysis.similarity import nearest_conditions, similarity_matrix, top_features
from cellpainting.contracts import ProfileTable
from cellpainting.exceptions import WorkflowError
from cellpainting.features import count_feature as find_count_feature
from cellpainting.features import group_by
from cellpainting.profiling.effect import effect_table, group_effects
from cellpainting.reporting.figures import (
    channel_heatmap,
    column_effect_figure,
    dose_response_figure,
    embedding_figure,
    pair_similarity_figure,
    profile_heatmap,
    similarity_clustermap,
)
from cellpainting.workflows.base import WorkflowContext, WorkflowResult, register_workflow
from cellpainting.workflows.compare_robust import robust_extension
from cellpainting.workflows.warmup import fit_warmup_preprocessor

logger = logging.getLogger(__name__)


@register_workflow("compare")
def run(context: WorkflowContext) -> WorkflowResult:
    """Answer the five questions of the main task on the warm-up profiles."""
    warmup, analysis = context.config.warmup, context.config.analysis
    table = context.table
    preprocessor = fit_warmup_preprocessor(table, warmup, context.config.preprocessing)
    processed = preprocessor.apply(table)
    conditions = table.frame[warmup.condition]
    profiles = processed.groupby(conditions, sort=False).median()
    groups = group_by(preprocessor.features, warmup.group_by)

    annotations = _annotations(table, profiles, warmup.condition)
    # why: the deviation from the warm-up scale lives next to the official
    # numbers, in its own columns and files, so the two can be compared.
    robust = robust_extension(context, table, preprocessor, annotations)
    effects = effect_table(profiles, groups).join(robust.effects)
    sensitivity = _density_sensitivity(context, table, processed, conditions, effects)
    significance = _significance(context, processed, conditions, effects)
    position = _column_effect(context, table, processed, conditions)
    separability = _separability(context, table, processed, conditions)

    _write(context, profiles, effects, annotations, groups, sensitivity)
    context.run.table("effect-significance.csv", significance)
    _write_position(context, position)
    _write_separability(context, separability)
    figures = _figures(context, profiles, effects, annotations, groups, position)
    figures += _similarity_figures(context, profiles, separability)
    figures += _embedding_figures(context, table, processed)
    metrics = _metrics(effects, sensitivity, significance, position, analysis)
    return WorkflowResult(
        metrics={**metrics, **robust.metrics, **_separability_metrics(separability)},
        processed=processed,
        preprocessor=preprocessor,
        notes=_notes(sensitivity, significance, position)
        + robust.notes
        + _separability_note(separability),
        figures=figures + robust.figures,
    )


def _separability(
    context: WorkflowContext,
    table: ProfileTable,
    processed: pd.DataFrame,
    conditions: pd.Series,
) -> dict[str, pd.DataFrame] | None:
    """Question 4 on wells: are the compounds distinguishable, and how surely?

    Needs at least two compounds with at least two doses each — otherwise
    there is no other dose to recognize a compound from, and nothing is run.
    """
    settings, warmup = context.config.analysis, context.config.warmup
    treated = conditions.ne(warmup.control_condition).to_numpy()
    compounds = table.frame.compound_id[treated]
    labels = conditions[treated]
    doses = labels.groupby(compounds.to_numpy()).nunique()
    if len(doses) < 2 or doses.min() < 2:
        logger.info("fewer than two compounds with two doses; skipping the separability check")
        return None
    metric = settings.similarity_metrics[0]
    wells = processed.loc[treated]
    similarity = well_similarity(wells, metric)
    pairs = pair_table(similarity, compounds, labels)
    null = separation_null(similarity, compounds, labels, settings.null_draws, context.config.seed)
    predictions = {
        scheme: classify_wells(wells, compounds, labels, scheme, metric)
        for scheme in (LEAVE_CONDITION, LEAVE_WELL)
    }
    return {
        "pairs": pairs,
        "by_compound": pair_summary(pairs),
        "summary": separability_summary(pairs, null, predictions, settings.alpha),
        **predictions,
    }


def _write_separability(
    context: WorkflowContext, separability: dict[str, pd.DataFrame] | None
) -> None:
    """The verdict, the per-compound margins and one confusion matrix per scheme."""
    if not separability:
        return
    run = context.run
    run.table("separability.csv", separability["summary"])
    run.table("separability-pairs.csv", separability["by_compound"])
    for scheme in (LEAVE_CONDITION, LEAVE_WELL):
        predictions = separability[scheme]
        run.table(f"separability-predictions-{scheme}.csv", predictions)
        run.table(
            f"separability-confusion-{scheme}.csv",
            confusion(predictions).reset_index(names="compound_id"),
        )


def _separability_metrics(separability: dict[str, pd.DataFrame] | None) -> dict:
    """Headline numbers of the well-level check."""
    if not separability:
        return {}
    summary = separability["summary"].iloc[0]
    return {
        "separability_auc_cross_dose": round(float(summary.auc_cross_dose), 3),
        "separability_p_value": round(float(summary.p_value), 4),
        "accuracy_leave_one_condition_out": round(float(summary[f"accuracy_{LEAVE_CONDITION}"]), 3),
        "accuracy_leave_one_well_out": round(float(summary[f"accuracy_{LEAVE_WELL}"]), 3),
        "accuracy_chance": round(float(summary.accuracy_chance), 3),
    }


def _separability_note(separability: dict[str, pd.DataFrame] | None) -> str:
    """What the well-level check does and does not show."""
    if not separability:
        return ""
    summary = separability["summary"].iloc[0]
    return (
        " Розрізнення сполук на рівні лунок: лунка з іншої дози тієї самої сполуки схожіша, "
        f"ніж лунка іншої сполуки, у {summary.auc_cross_dose:.0%} пар "
        f"(перестановочний p = {summary.p_value:.3f}); сполуку впізнано за іншими її дозами "
        f"у {summary[f'accuracy_{LEAVE_CONDITION}']:.0%} лунок за випадкових "
        f"{summary.accuracy_chance:.0%}. Точність із вилученням однієї лунки "
        f"({summary[f'accuracy_{LEAVE_WELL}']:.0%}) завищена: реплікати стоять в одному рядку "
        "планшета, тому впізнається і сполука, і рядок."
    )


def _similarity_figures(
    context: WorkflowContext,
    profiles: pd.DataFrame,
    separability: dict[str, pd.DataFrame] | None,
) -> list:
    """The clustered similarity matrix per metric, and the pair distributions."""
    run, title = context.run, context.config.source
    figures: list = []
    for metric in context.config.analysis.similarity_metrics:
        figures += similarity_clustermap(similarity_matrix(profiles, metric), run, title, metric)
    if separability:
        figures += pair_similarity_figure(separability["pairs"], run, title)
    return figures


def _embedding_figures(
    context: WorkflowContext, table: ProfileTable, processed: pd.DataFrame
) -> list:
    """Every configured two-dimensional map of the wells, with its coordinates."""
    settings, run = context.config.analysis, context.run
    identifiers = [name for name in ("well_id", "condition_id") if table.has(name)]
    figures: list = []
    for method in settings.embeddings:
        coordinates = embed(processed, method, context.config.seed, settings.embedding_neighbours)
        run.table(f"embedding-{method}.csv", table.frame[identifiers].join(coordinates))
        figures += embedding_figure(
            coordinates,
            table.frame.compound_id,
            table.frame.dose,
            run,
            context.config.source,
            f"wells {method}",
            context.config.warmup.control_condition,
        )
    return figures


def _figures(
    context: WorkflowContext,
    profiles: pd.DataFrame,
    effects: pd.DataFrame,
    annotations: pd.DataFrame,
    groups: dict[str, list[str]],
    position: dict[str, pd.DataFrame] | None,
) -> list:
    """One picture per question that has one."""
    run, title = context.run, context.config.source
    treated = annotations.compound_id.ne(context.config.warmup.control_condition)
    figures = (
        profile_heatmap(profiles, groups, run, title)
        + channel_heatmap(group_effects(profiles, groups), run, title)
        + dose_response_figure(
            effects.effect_rms[treated.to_numpy()],
            annotations.compound_id[treated],
            annotations.dose[treated],
            run,
            title,
        )
    )
    if position:
        figures += column_effect_figure(position["columns"], run, title)
    return figures


def _column_effect(
    context: WorkflowContext,
    table: ProfileTable,
    processed: pd.DataFrame,
    conditions: pd.Series,
) -> dict[str, pd.DataFrame] | None:
    """The spatial effect this design lets us estimate, or nothing.

    Rows are confounded with compounds by construction, so only the columns
    are measurable — and only when the table says which column a well is in.
    """
    columns = _well_columns(table)
    if columns is None:
        logger.info("no plate column annotation; skipping the position check")
        return None
    settings = context.config.analysis
    offsets = column_offsets(processed, conditions, columns)
    return {
        "columns": column_effect(
            processed,
            conditions,
            columns,
            draws=settings.null_draws,
            seed=context.config.seed,
            alpha=settings.alpha,
        ),
        "features": column_driven_features(offsets),
        "share": pd.DataFrame(
            {"column_variance_share": [variance_share(processed, conditions, columns)]}
        ),
    }


def _well_columns(table: ProfileTable) -> pd.Series | None:
    """The plate column of every well, from the annotation or the well id."""
    if table.has("column"):
        return table.frame["column"]
    if not table.has("well_id"):
        return None
    digits = table.frame.well_id.astype(str).str.extract(r"(\d+)", expand=False)
    return None if digits.isna().any() else digits.astype(int)


def _write_position(context: WorkflowContext, position: dict[str, pd.DataFrame] | None) -> None:
    """Two tables: what each column does, and which features follow it."""
    if not position:
        return
    context.run.table("column-effect.csv", position["columns"])
    context.run.table("column-driven-features.csv", position["features"])


def _annotations(table: ProfileTable, profiles: pd.DataFrame, condition: str) -> pd.DataFrame:
    """Compound and dose for every profile row, in profile order.

    Raises:
        WorkflowError: the plate annotation needed for a dose series is absent.
    """
    missing = [name for name in ("compound_id", "dose") if not table.has(name)]
    if missing:
        raise WorkflowError(
            f"The dose analysis needs {missing}; attach the plate map with schema.plate_map"
        )
    unique = table.frame[[condition, "compound_id", "dose"]].drop_duplicates()
    return unique.set_index(condition).reindex(profiles.index)


def _significance(
    context: WorkflowContext,
    processed: pd.DataFrame,
    conditions: pd.Series,
    effects: pd.DataFrame,
) -> pd.DataFrame:
    """Is an effect larger than what the control wells produce on their own?"""
    settings, warmup = context.config.analysis, context.config.warmup
    control = conditions.eq(warmup.control_condition)
    controls = processed.loc[control.to_numpy()]
    replicates = int(conditions.value_counts().drop(index=warmup.control_condition).max())
    null = bootstrap_null(controls, replicates, draws=settings.null_draws, seed=context.config.seed)
    agreement = reproducibility_null(controls)
    significance = effect_significance(effects.effect_rms, null, settings.alpha)
    significance["control_reproducibility_median"] = agreement["median"]
    significance["control_reproducibility_max"] = agreement["max"]
    return significance


def _density_sensitivity(
    context: WorkflowContext,
    table: ProfileTable,
    processed: pd.DataFrame,
    conditions: pd.Series,
    effects: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Pipeline C: the same comparison without density-driven features."""
    settings = context.config.analysis
    feature = context.config.warmup.count_feature or find_count_feature(table.features)
    if feature is None:
        raise WorkflowError("No cell-count feature; name it in warmup.count_feature")
    counts = table.frame[feature]
    within = within_condition_dependence(processed, counts, conditions)
    # why: the across-well correlation is kept as a description; the decision is the
    # within-condition test, where the treatment cannot stand in for the density.
    dependence = count_dependence(processed, counts, settings.density_method).merge(
        within, on="feature"
    )
    kept = density_independent_features(within, settings.density_alpha)
    reduced = processed[kept].groupby(conditions, sort=False).median()
    reduced_effects = effect_table(reduced)
    return {
        "dependence": dependence,
        "ranking": compare_rankings(effects.effect_rms, reduced_effects.effect_rms),
        "features_kept": pd.DataFrame({"feature": kept}),
    }


def _write(
    context: WorkflowContext,
    profiles: pd.DataFrame,
    effects: pd.DataFrame,
    annotations: pd.DataFrame,
    groups: dict[str, list[str]],
    sensitivity: dict[str, pd.DataFrame],
) -> None:
    """One file per question, named after the question."""
    run, settings = context.run, context.config.analysis
    run.table("effect-measures.csv", effects.reset_index(names="condition_id"))
    run.table(
        "group-effects.csv", group_effects(profiles, groups).reset_index(names="condition_id")
    )
    run.table("top-features.csv", top_features(profiles, settings.top_features))
    for metric in settings.similarity_metrics:
        matrix = similarity_matrix(profiles, metric)
        run.table(f"similarity-{metric}.csv", matrix.reset_index(names="condition_id"))
        if metric == settings.similarity_metrics[0]:
            run.table("nearest-conditions.csv", nearest_conditions(matrix, settings.neighbours))
    treated = annotations.compound_id.ne(context.config.warmup.control_condition)
    run.table(
        "dose-response.csv",
        dose_response(
            effects.effect_rms[treated.to_numpy()],
            annotations.compound_id[treated],
            annotations.dose[treated],
        ),
    )
    run.table(
        "dose-direction.csv",
        direction_consistency(
            profiles.loc[treated.to_numpy()],
            annotations.compound_id[treated],
            annotations.dose[treated],
        ),
    )
    run.table("count-dependence.csv", sensitivity["dependence"])
    run.table("density-sensitivity.csv", sensitivity["ranking"])


def _metrics(
    effects: pd.DataFrame,
    sensitivity: dict[str, pd.DataFrame],
    significance: pd.DataFrame,
    position: dict[str, pd.DataFrame] | None,
    analysis,
) -> dict:
    """Headline numbers for the report."""
    ranking = sensitivity["ranking"]
    spatial = (
        {
            "column_variance_share": round(
                float(position["share"].column_variance_share.iloc[0]), 3
            ),
            "columns_standing_out": int(position["columns"].stands_out.sum()),
        }
        if position
        else {}
    )
    return {
        **spatial,
        "conditions": int(len(effects)),
        "conditions_above_noise": int(significance.above_noise.sum()),
        "null_threshold": round(float(significance.null_threshold.iloc[0]), 3),
        "alpha": analysis.alpha,
        "density_independent_features": int(len(sensitivity["features_kept"])),
        "density_alpha": analysis.density_alpha,
        "max_rank_shift": int(ranking.rank_shift.abs().max()),
        "effect_rms": effects.effect_rms.round(3).to_dict(),
        "effect_group_balanced": effects.get("effect_group_balanced", pd.Series(dtype=float))
        .round(3)
        .to_dict(),
    }


def _notes(
    sensitivity: dict[str, pd.DataFrame],
    significance: pd.DataFrame,
    position: dict[str, pd.DataFrame] | None,
) -> str:
    """What these checks do and do not license us to say."""
    shift = int(sensitivity["ranking"].rank_shift.abs().max())
    weak = significance.loc[~significance.above_noise, "condition_id"].tolist()
    noise = (
        f" Не відрізняються від контрольного шуму: {', '.join(weak)}."
        if weak
        else " Усі умови перевищують контрольний шум."
    )
    verdict = (
        "ранжування умов не змінилося"
        if shift == 0
        else f"ранжування зсунулося максимум на {shift} позицій"
    )
    return (
        f"Аналіз чутливості до щільності: без ознак, залежних від кількості клітин, {verdict}. "
        "Це не причинне відокремлення впливу щільності: разом із залежними ознаками "
        "вилучається й частина справжнього ефекту, а профіль усе одно описує лише "
        "клітини, що вижили."
        + noise
        + " Нульовий розподіл побудований на тих самих контрольних лунках, на яких "
        "рахувався z-score, тому він оптимістичний: це підлога, а не довірчий інтервал."
        + _position_note(position)
    )


def _position_note(position: dict[str, pd.DataFrame] | None) -> str:
    """The measurable half of the plate effect, and the half that is not."""
    if not position:
        return ""
    columns = position["columns"]
    share = float(position["share"].column_variance_share.iloc[0])
    standing = columns.loc[columns.stands_out, "column"].tolist()
    found = (
        f"виділяються колонки {', '.join(map(str, standing))}"
        if standing
        else "жодна колонка не виділяється на тлі перестановочного нуля"
    )
    return (
        f" Просторовий ефект: {found}; на колонку припадає {share:.1%} варіації всередині умов. "
        "Ефект рядка цим дизайном не оцінюється взагалі — кожна умова займає свій рядок, "
        "тому рядок і сполука нерозрізненні, і це оцінка знизу, а не вимір усього "
        "просторового ефекту."
    )
