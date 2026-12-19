"""Do the replicates of a condition agree? — warm-up step 6.

For every condition, correlate each pair of replicate wells and take the
median. With four replicates that is six pairs. A low value is a result and
not a reason to drop a well: it says this condition has no reproducible
morphological signal, which is itself worth reporting.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from cellpainting.exceptions import EvaluationError

#: The organizers' threshold for calling a signal reproducible.
SIGNAL_THRESHOLD = 0.8


def replicate_correlations(values: pd.DataFrame) -> list[float]:
    """Pearson correlation of every pair of replicate profiles.

    Args:
        values: replicates by features, normalized.

    Returns:
        One correlation per pair, in pair order; an empty list for a single
        replicate. A pair whose correlation is undefined (a constant profile)
        contributes ``nan``.
    """
    rows = [values.iloc[index] for index in range(len(values))]
    return [float(left.corr(right)) for left, right in itertools.combinations(rows, 2)]


def condition_reproducibility(processed: pd.DataFrame, condition: pd.Series) -> pd.DataFrame:
    """Median pairwise replicate correlation for every condition.

    Args:
        processed: wells by features, normalized, aligned with ``condition``.
        condition: the condition label of each well.

    Returns:
        One row per condition with ``replicates``, ``reproducibility``,
        ``reproducibility_min`` and ``has_signal``.

    Raises:
        EvaluationError: the features and the labels are not aligned.
    """
    if len(processed) != len(condition):
        raise EvaluationError("Condition labels are not aligned with the profiles")
    records = []
    for name, rows in processed.groupby(condition.to_numpy(), sort=False):
        correlations = replicate_correlations(rows)
        median = float(np.nanmedian(correlations)) if correlations else float("nan")
        records.append(
            {
                "condition_id": name,
                "replicates": len(rows),
                "pairs": len(correlations),
                "reproducibility": median,
                "reproducibility_min": (
                    float(np.nanmin(correlations)) if correlations else float("nan")
                ),
                "has_signal": bool(median >= SIGNAL_THRESHOLD),
            }
        )
    return pd.DataFrame(records)
