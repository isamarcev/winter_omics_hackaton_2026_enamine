"""The part of the spatial effect this design lets us measure.

Each condition occupies one whole row of the plate, so a row effect and a
compound effect are the same thing in these data: no computation separates
them, and subtracting a row would subtract the biology with it. That is an
honest limitation, and it stays one.

The columns are different. Columns 2–5 carry a replicate of *every*
condition, so a systematic difference between them cannot be a compound
effect — it is the plate: an edge, a gradient, the order the wells were
pipetted in. This module estimates it.

The estimate is a **lower bound** on the spatial effect of the plate, not a
measure of it: whatever the rows add is invisible here. A small column effect
does not license "there is no plate effect", only "the part we can see is
small".
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from cellpainting.analysis.null_model import empirical_p_value
from cellpainting.exceptions import EvaluationError
from cellpainting.profiling.effect import rms_effect

logger = logging.getLogger(__name__)


def column_offsets(
    processed: pd.DataFrame, conditions: pd.Series, columns: pd.Series
) -> pd.DataFrame:
    """How far each plate column sits from its own condition, on average.

    Every well is compared with the median profile of its condition, which
    removes the compound; what is left is averaged per column across all
    conditions, which removes the compound-specific noise too. A column that
    behaves like the others ends up near zero on every feature.

    Args:
        processed: wells by features, normalized.
        conditions: the condition of each well, aligned with ``processed``.
        columns: the plate column of each well, aligned with ``processed``.

    Returns:
        Columns by features: the mean within-condition deviation.

    Raises:
        EvaluationError: the three inputs are not aligned.
    """
    if not len(processed) == len(conditions) == len(columns):
        raise EvaluationError("Conditions and columns must be aligned with the profiles")
    labels = pd.Series(conditions.to_numpy(), index=processed.index)
    residuals = processed - processed.groupby(labels, sort=False).transform("median")
    return residuals.groupby(pd.Series(columns.to_numpy(), index=processed.index)).mean()


def column_effect(
    processed: pd.DataFrame,
    conditions: pd.Series,
    columns: pd.Series,
    draws: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Per-column offset strength, against a null that shuffles the columns.

    The null keeps every well and every condition exactly where they are and
    only permutes the column labels **inside each condition**. If the column
    numbers carry no information, the observed offsets look like that null.

    Args:
        processed: wells by features, normalized.
        conditions: the condition of each well.
        columns: the plate column of each well.
        draws: permutations to run.
        seed: random seed.
        alpha: the quantile used as the threshold.

    Returns:
        One row per column: wells, offset strength, the null threshold, an
        empirical p-value and whether the column stands out.
    """
    observed = column_offsets(processed, conditions, columns)
    strengths = observed.apply(rms_effect, axis=1)
    null = _permutation_null(processed, conditions, columns, draws, seed)
    threshold = float(np.quantile(null, 1 - alpha)) if null.size else float("nan")
    frame = pd.DataFrame(
        {
            "column": strengths.index,
            "wells": pd.Series(columns.to_numpy())
            .value_counts()
            .reindex(strengths.index)
            .to_numpy(),
            "offset_rms": strengths.to_numpy(),
            "null_threshold": threshold,
            "p_value": [empirical_p_value(value, null) for value in strengths],
        }
    )
    frame["stands_out"] = frame.p_value < alpha
    logger.info(
        "column effect: strongest %.3f against a null threshold of %.3f",
        float(strengths.max()),
        threshold,
    )
    return frame


def _permutation_null(
    processed: pd.DataFrame,
    conditions: pd.Series,
    columns: pd.Series,
    draws: int,
    seed: int,
) -> np.ndarray:
    """Offset strengths when the column labels are shuffled within conditions."""
    if draws < 1:
        raise EvaluationError("draws must be positive")
    rng = np.random.default_rng(seed)
    labels = pd.Series(conditions.to_numpy(), index=processed.index)
    positions = pd.Series(columns.to_numpy(), index=processed.index)
    strengths: list[float] = []
    for _ in range(draws):
        shuffled = positions.groupby(labels, sort=False).transform(
            lambda group: rng.permutation(group.to_numpy())
        )
        offsets = column_offsets(processed, labels, shuffled)
        strengths += offsets.apply(rms_effect, axis=1).tolist()
    return np.sort(np.array(strengths, dtype=float))


def column_driven_features(offsets: pd.DataFrame, count: int = 15) -> pd.DataFrame:
    """The features that differ most between plate columns.

    A feature at the top of this list moves with position on the plate, so a
    compound-specific claim about it is weaker than the z-score suggests.
    """
    if count < 1:
        raise EvaluationError("count must be positive")
    spread = offsets.max() - offsets.min()
    ranked = spread.sort_values(ascending=False).head(count)
    return pd.DataFrame(
        {
            "feature": ranked.index,
            "column_range": ranked.to_numpy(),
            "max_abs_offset": offsets[ranked.index].abs().max().to_numpy(),
        }
    )


def variance_share(processed: pd.DataFrame, conditions: pd.Series, columns: pd.Series) -> float:
    """Share of the within-condition variation that the columns explain.

    Returns:
        A number between 0 and 1: how much of what is left after removing the
        condition is accounted for by the plate column. Zero within-condition
        variation gives 0.0 rather than an error — that happens only on a
        degenerate table.
    """
    labels = pd.Series(conditions.to_numpy(), index=processed.index)
    residuals = processed - processed.groupby(labels, sort=False).transform("median")
    total = float(np.nansum(np.square(residuals.to_numpy(dtype=float))))
    if total == 0:
        return 0.0
    offsets = column_offsets(processed, conditions, columns)
    explained = offsets.reindex(pd.Series(columns.to_numpy(), index=processed.index))
    return float(np.nansum(np.square(explained.to_numpy(dtype=float))) / total)
