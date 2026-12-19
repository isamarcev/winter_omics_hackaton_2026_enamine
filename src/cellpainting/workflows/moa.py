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

from cellpainting.bonus.moa_evidence import (
    EvidenceBook,
    evidence_matrix,
    load_evidence_book,
    rank_classes,
    read_observations,
)
from cellpainting.exceptions import WorkflowError
from cellpainting.features import count_feature as find_count_feature
from cellpainting.profiling.cell_count import cell_count_summary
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

    return WorkflowResult(
        metrics=_metrics(consensus, observations, counts, book),
        processed=processed,
        preprocessor=preprocessor,
        notes=_notes(consensus, observations),
        sidecars={"moa_classes": bonus.classes},
    )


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
        "observation_threshold": book.threshold,
        "measurable_observations": round(float(measurable), 3),
        "min_count_percent_of_control": float(counts.count_percent_of_control.min()),
        "score": consensus.set_index("class_id").score.to_dict(),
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
