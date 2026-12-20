"""Bonus: which mechanism of action is compound X consistent with?

The answer is produced by elimination and shows its working: every class is
confronted with the same observations, and the output says what supported it,
what contradicted it and what could not be measured at all. On 19 features
most of the evidence is unavailable, and a ranking that hides that would be
worse than no ranking.

Written for the bonus plate, but nothing in it is specific to that plate: the
same workflow describes any condition against a declared set of expectations.
"""

from __future__ import annotations

import logging

import pandas as pd

from cellpainting.analysis.dose_response import DOSE_ORDER, sort_doses
from cellpainting.bonus.derived import (
    DerivedSpec,
    derived_values,
    load_derived_spec,
    match_reference,
    read_reference_directions,
    reference_agreement,
    summarize_changes,
    well_changes,
)
from cellpainting.bonus.moa_evidence import (
    EvidenceBook,
    evidence_matrix,
    load_evidence_book,
    rank_classes,
    read_observations,
)
from cellpainting.bonus.reference import CONTROL, LIBRARY
from cellpainting.exceptions import WorkflowError
from cellpainting.features import count_feature as find_count_feature
from cellpainting.profiling.cell_count import cell_count_summary
from cellpainting.reporting.figures import well_strip_figure
from cellpainting.workflows.base import WorkflowContext, WorkflowResult, register_workflow
from cellpainting.workflows.warmup import fit_warmup_preprocessor

logger = logging.getLogger(__name__)


@register_workflow("moa")
def run(context: WorkflowContext) -> WorkflowResult:
    """Rank the candidate mechanisms for every treated condition."""
    warmup, bonus = context.config.warmup, context.config.bonus
    table = context.table
    book = load_evidence_book(bonus.classes)
    preprocessor = fit_warmup_preprocessor(table, warmup, context.config.preprocessing)
    processed = preprocessor.apply(table)
    conditions = table.frame[warmup.condition]
    profiles = processed.groupby(conditions, sort=False).median()

    treated = _treated_conditions(table, profiles, warmup, bonus)
    observations, evidence, rankings = _per_condition(profiles.loc[treated], book)
    consensus = _consensus(rankings)
    counts = cell_count_summary(
        table.frame,
        warmup.count_feature or _count_feature(table),
        condition=warmup.condition,
        control=warmup.control_condition,
        ddof=warmup.ddof,
    )

    for name, frame in (
        ("moa-observations.csv", observations),
        ("moa-evidence.csv", evidence),
        ("moa-ranking.csv", rankings),
        ("moa-consensus.csv", consensus),
        ("cell-count.csv", counts),
    ):
        context.run.table(name, frame)

    derived = _derived(context, treated)
    return WorkflowResult(
        metrics={
            **_metrics(consensus, observations, counts, book),
            **_top_dose_metrics(rankings, table, warmup.condition),
            **derived["metrics"],
        },
        processed=processed,
        preprocessor=preprocessor,
        notes=_notes(consensus, observations) + derived["notes"],
        sidecars={"moa_classes": bonus.classes, "reference_directions": derived["reference"]},
        figures=derived["figures"],
    )


def _derived(context: WorkflowContext, treated: list[str]) -> dict:
    """Derived quantities per well and, when a reference is named, their match to it.

    Nothing here feeds the ranking above: the ranking is argued from the
    declared expectations, this is the same question asked of a public dataset.
    """
    warmup, bonus = context.config.warmup, context.config.bonus
    spec = load_derived_spec(bonus.classes)
    frame = context.table.frame
    values = derived_values(frame, spec)
    empty = {"metrics": {}, "notes": "", "figures": [], "reference": None}
    if values.empty:
        return empty
    conditions = frame[warmup.condition]
    keep = conditions.isin([warmup.control_condition, *treated]).to_numpy()
    values, conditions = values[keep], conditions[keep]
    summary = summarize_changes(values, conditions, warmup.control_condition, spec)
    context.run.table("moa-derived.csv", summary)
    wells = well_changes(values, conditions, warmup.control_condition)
    labels = {quantity.id: quantity.label for quantity in spec.quantities}
    shown = wells[wells.quantity.isin(_reference_ids(spec))].assign(
        label=lambda rows: rows.quantity.map(labels)
    )
    figures = well_strip_figure(shown, context.run, context.config.source)
    if not bonus.reference_directions:
        return {**empty, "figures": figures}
    return {**_reference_match(context, summary, spec), "figures": figures}


def _reference_ids(spec: DerivedSpec) -> list[str]:
    """The quantities that have a counterpart in the reference."""
    return [quantity.id for quantity in spec.quantities if quantity.reference]


def _reference_match(context: WorkflowContext, summary: pd.DataFrame, spec: DerivedSpec) -> dict:
    """Compare the observed directions with the class directions of the reference run."""
    path = context.config.bonus.reference_directions
    directions = read_reference_directions(path)
    classes = directions[~directions.class_id.isin([LIBRARY, CONTROL])]
    control = context.config.warmup.control_condition
    # why: the control is unchanged by construction; matching it to classes that
    # change nothing would look like evidence.
    comparable = summary[
        summary.quantity.isin(_reference_ids(spec)) & summary.condition_id.ne(control)
    ]
    matches = match_reference(comparable, classes, spec)
    agreement = reference_agreement(matches)
    changed = comparable[comparable.state.ne("unchanged")].groupby("condition_id").size()
    agreement["changed_observations"] = (
        agreement.condition_id.map(changed).fillna(0).astype(int).to_numpy()
    )
    context.run.table("moa-reference-match.csv", matches)
    context.run.table("moa-reference-agreement.csv", agreement)
    active = changed.index.tolist()
    scores = {
        condition: rows.set_index("class_id").score.astype(int).to_dict()
        for condition, rows in agreement.groupby("condition_id", sort=False)
        if condition in active
    }
    listed = "; ".join(
        f"{condition}: " + ", ".join(f"{key} {value:+d}" for key, value in ranked.items())
        for condition, ranked in scores.items()
    )
    return {
        "metrics": {"reference_agreement": scores},
        "notes": (
            " Звірка похідних величин із референсом (збіг напрямку +1, протилежний −1), лише "
            f"умови, де щось вийшло за поріг |z| ≥ {spec.threshold:g}: {listed or 'таких немає'}."
            " Це сумісність за кількома залежними ознаками на іншій лінії клітин, а не "
            "ймовірність класу."
        ),
        "reference": path,
    }


def _treated_conditions(table, profiles: pd.DataFrame, warmup, bonus) -> list[str]:
    """The conditions to explain: everything but the control, or one compound.

    Raises:
        WorkflowError: the filter leaves nothing to explain.
    """
    treated = [name for name in profiles.index if name != warmup.control_condition]
    if bonus.compound:
        if not table.has("compound_id"):
            raise WorkflowError("bonus.compound needs a compound_id column")
        wanted = set(table.frame.loc[table.frame.compound_id.eq(bonus.compound), warmup.condition])
        treated = [name for name in treated if name in wanted]
    if not treated:
        raise WorkflowError("No treated condition to explain; check bonus.compound")
    return treated


def _per_condition(
    profiles: pd.DataFrame, book: EvidenceBook
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Observations, evidence and ranking for every condition, stacked."""
    observations, evidence, rankings = [], [], []
    for condition, profile in profiles.iterrows():
        seen = read_observations(profile, book)
        verdicts = evidence_matrix(seen, book)
        ranked = rank_classes(verdicts)
        for frame in (seen, verdicts, ranked):
            frame.insert(0, "condition_id", condition)
        observations.append(seen)
        evidence.append(verdicts)
        rankings.append(ranked)
    return (
        pd.concat(observations, ignore_index=True),
        pd.concat(evidence, ignore_index=True),
        pd.concat(rankings, ignore_index=True),
    )


def _consensus(rankings: pd.DataFrame) -> pd.DataFrame:
    """Sum the per-dose scores into one ranking across concentrations.

    A class that only wins at a single dose is weaker evidence than one that
    wins at all of them, and this is where that shows.
    """
    grouped = rankings.groupby(["class_id", "class_label"], sort=False).agg(
        score=("score", "sum"),
        supporting=("supporting", "sum"),
        contradicting=("contradicting", "sum"),
        unavailable=("unavailable", "sum"),
        best_rank=("rank", "min"),
        conditions=("condition_id", "nunique"),
    )
    ordered = grouped.sort_values(["score", "best_rank"], ascending=[False, True]).reset_index()
    ordered["rank"] = range(1, len(ordered) + 1)
    return ordered


def _count_feature(table) -> str:
    """The nuclei count column, or a readable failure."""
    feature = find_count_feature(table.features)
    if feature is None:
        raise WorkflowError("No cell-count feature; name it in warmup.count_feature")
    return feature


def _metrics(
    consensus: pd.DataFrame, observations: pd.DataFrame, counts: pd.DataFrame, book: EvidenceBook
) -> dict:
    """Headline numbers: the leader, the margin, and how much was measurable."""
    leader = consensus.iloc[0]
    margin = float(leader.score - consensus.iloc[1].score) if len(consensus) > 1 else 0.0
    measurable = observations.state.ne("unavailable").mean() if len(observations) else 0.0
    return {
        "leading_class": f"{leader.class_id} — {leader.class_label}",
        "leading_score": float(leader.score),
        "margin_over_second": margin,
        "classes": int(len(consensus)),
        "observation_thresholds": observations.groupby("observation", sort=False)
        .threshold.first()
        .round(3)
        .to_dict(),
        "measurable_observations": round(float(measurable), 3),
        "min_count_percent_of_control": float(counts.count_percent_of_control.min()),
        "score": consensus.set_index("class_id").score.to_dict(),
    }


def _top_dose_metrics(rankings: pd.DataFrame, table, condition: str) -> dict:
    """Class scores of the one condition at the strongest dose, when there is exactly one.

    The sum over doses counts "nothing changed" at an inactive dose against
    every class that expects a change, so the strongest dose is the number to
    read the conclusion from.
    """
    if not table.has("dose"):
        return {}
    doses = table.frame.drop_duplicates(condition).set_index(condition).dose
    doses = doses[doses.index.isin(rankings.condition_id)]
    known = [dose for dose in sort_doses(doses.tolist()) if dose in DOSE_ORDER]
    top = doses.index[doses.eq(known[-1])] if known else []
    if len(top) != 1:
        return {}
    scores = rankings[rankings.condition_id.eq(top[0])].set_index("class_id").score
    ordered = scores.sort_values(ascending=False)
    margin = float(ordered.iloc[0] - ordered.iloc[1]) if len(ordered) > 1 else 0.0
    return {
        "top_dose_condition": str(top[0]),
        "top_dose_score": scores.to_dict(),
        "top_dose_margin": margin,
    }


def _notes(consensus: pd.DataFrame, observations: pd.DataFrame) -> str:
    """A sentence that states the conclusion and its weakness together."""
    leader = consensus.iloc[0]
    margin = float(leader.score - consensus.iloc[1].score) if len(consensus) > 1 else 0.0
    unavailable = int((observations.state == "unavailable").sum())
    close = (
        " Відрив від наступного класу нульовий: за цими даними вони нерозрізненні."
        if margin <= 0
        else f" Відрив від наступного класу: {margin:.1f}."
    )
    return (
        f"Найбільше доказів за клас {leader.class_id}: {leader.class_label}."
        + close
        + f" Недоступних спостережень: {unavailable} — відсутність ознаки не є доказом "
        "проти гіпотези."
    )
