"""How much of the phenotype is just fewer cells? — the organizers' trap.

A strong compound changes the cell count as well as the cells, and features
that depend on density move with it. This module measures that dependence and
offers a sensitivity analysis: recompute the effect without the features most
tied to the count, and see whether the conclusions survive.

What this is not: a causal separation. Dropping density-correlated features
removes some of the count's influence and some real biology with it, and the
surviving profile still describes only the cells that survived. The honest
claim is "the ranking holds without these features", never "this is the
count-free effect".
"""

from __future__ import annotations

import logging

import pandas as pd

from cellpainting.exceptions import EvaluationError

logger = logging.getLogger(__name__)


def count_dependence(
    processed: pd.DataFrame, counts: pd.Series, method: str = "spearman"
) -> pd.DataFrame:
    """Correlate every feature with the cell count across wells.

    Args:
        processed: wells by features, normalized.
        counts: the cell count of each well, aligned with ``processed``.
        method: ``spearman`` (monotone, the default) or ``pearson``.

    Returns:
        One row per feature with the correlation and its absolute value,
        sorted by the strongest dependence first.

    Raises:
        EvaluationError: the counts are not aligned with the profiles.
    """
    if len(processed) != len(counts):
        raise EvaluationError("Cell counts are not aligned with the profiles")
    aligned = pd.Series(counts.to_numpy(dtype=float), index=processed.index)
    correlation = processed.corrwith(aligned, method=method)
    frame = pd.DataFrame(
        {"feature": correlation.index, "correlation": correlation.to_numpy()}
    ).fillna({"correlation": 0.0})
    frame["abs_correlation"] = frame.correlation.abs()
    return frame.sort_values("abs_correlation", ascending=False, ignore_index=True)


def density_independent_features(dependence: pd.DataFrame, threshold: float = 0.8) -> list[str]:
    """Features whose dependence on the cell count stays below the threshold.

    Args:
        dependence: the table from :func:`count_dependence`.
        threshold: absolute correlation above which a feature is set aside.

    Returns:
        The surviving feature names, strongest-dependence first removed.

    Raises:
        EvaluationError: nothing survives, which makes the comparison empty.
    """
    kept = dependence.loc[dependence.abs_correlation < threshold, "feature"].tolist()
    if not kept:
        raise EvaluationError(
            f"Every feature correlates with the cell count above {threshold}; "
            "raise analysis.density_threshold or report the full profile only"
        )
    logger.info("%d of %d features are below the density threshold", len(kept), len(dependence))
    return kept


def compare_rankings(full: pd.Series, reduced: pd.Series) -> pd.DataFrame:
    """Put two effect-strength rankings side by side.

    Args:
        full: effect strength per condition, all features (pipeline A).
        reduced: effect strength per condition, density-independent features
            only (pipeline C).

    Returns:
        One row per condition with both values, both ranks and the shift in
        rank between them.
    """
    shared = full.index.intersection(reduced.index)
    if shared.empty:
        raise EvaluationError("The two rankings share no condition")
    frame = pd.DataFrame(
        {"effect_full": full.loc[shared], "effect_density_independent": reduced.loc[shared]}
    )
    frame["rank_full"] = frame.effect_full.rank(ascending=False).astype(int)
    frame["rank_reduced"] = frame.effect_density_independent.rank(ascending=False).astype(int)
    frame["rank_shift"] = frame.rank_reduced - frame.rank_full
    return frame.sort_values("rank_full").reset_index(names="condition_id")
