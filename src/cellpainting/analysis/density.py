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

import numpy as np
import pandas as pd
from scipy import stats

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


def within_condition_dependence(
    processed: pd.DataFrame, counts: pd.Series, conditions: pd.Series
) -> pd.DataFrame:
    """Test whether each feature follows the cell count between wells treated alike.

    Across conditions the count falls because of the compounds, so a plain
    correlation cannot tell "depends on density" from "changed by the same
    treatment". Inside a condition the treatment is the same: every well has
    the mean of its own condition removed, and what is left is the
    well-to-well link with the number of cells.

    Args:
        processed: wells by features, on any per-feature linear scale.
        counts: the cell count of each well, aligned with ``processed``.
        conditions: the condition of each well, aligned with ``processed``.

    Returns:
        One row per feature: the within-condition correlation with the log
        count and its two-sided p-value, strongest link first.

    Raises:
        EvaluationError: misaligned inputs, a non-positive count, or too few
            replicates for the count to vary inside a condition.
    """
    if not len(processed) == len(counts) == len(conditions):
        raise EvaluationError("Counts and conditions are not aligned with the profiles")
    labels = conditions.to_numpy()
    values = counts.to_numpy(dtype=float)
    if np.any(values <= 0):
        raise EvaluationError("The within-condition density test needs positive cell counts")
    log_count = pd.Series(np.log(values), index=processed.index)
    inside_count = log_count - log_count.groupby(labels).transform("mean")
    inside = processed - processed.groupby(labels).transform("mean")
    freedom = len(processed) - len(set(labels)) - 1
    if freedom < 1 or float(inside_count.abs().max()) == 0.0:
        raise EvaluationError("The cell count does not vary inside the conditions")
    correlation = inside.corrwith(inside_count).fillna(0.0).clip(-1.0, 1.0)
    with np.errstate(divide="ignore"):
        t_value = correlation * np.sqrt(freedom / (1 - correlation**2))
    frame = pd.DataFrame(
        {
            "feature": correlation.index,
            "within_condition_r": correlation.to_numpy(),
            "within_condition_p": 2 * stats.t.sf(np.abs(t_value.to_numpy()), freedom),
        }
    )
    return frame.sort_values("within_condition_p", ignore_index=True)


def density_independent_features(dependence: pd.DataFrame, alpha: float = 0.01) -> list[str]:
    """Features with no significant link to the cell count inside the conditions.

    Args:
        dependence: the table from :func:`within_condition_dependence`.
        alpha: significance level below which a feature is set aside.

    Returns:
        The surviving feature names.

    Raises:
        EvaluationError: nothing survives, which makes the comparison empty.
    """
    kept = dependence.loc[dependence.within_condition_p >= alpha, "feature"].tolist()
    if not kept:
        raise EvaluationError(
            "Every feature follows the cell count inside the conditions; "
            "report the full profile only"
        )
    logger.info("%d of %d features do not follow the cell count", len(kept), len(dependence))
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
