"""Cell count per condition — warm-up step 1.

A drop in count is a result in its own right and the first thing to look at,
because every morphology feature downstream is measured on whatever cells
survived. What caused the drop — death, arrested division, detachment — this
number cannot say.
"""

from __future__ import annotations

import pandas as pd

from cellpainting.exceptions import EvaluationError

PERCENT = 100.0


def cell_count_summary(
    frame: pd.DataFrame,
    count_feature: str,
    condition: str = "condition_id",
    control: str = "DMSO",
    ddof: int = 0,
) -> pd.DataFrame:
    """Mean count, coefficient of variation and percentage of control.

    Args:
        frame: one row per well, with the count feature and a condition column.
        count_feature: the nuclei count column (``Nuclei Count wv1``).
        condition: the column naming the experimental condition.
        control: the condition used as 100 %.
        ddof: delta degrees of freedom for the standard deviation.

    Returns:
        One row per condition: ``wells``, ``mean_count``, ``sd_count``,
        ``cv_percent`` and ``count_percent_of_control``.

    Raises:
        EvaluationError: the count column or the control condition is absent.
    """
    if count_feature not in frame.columns:
        raise EvaluationError(f"No cell-count column {count_feature!r} in the table")
    if condition not in frame.columns:
        raise EvaluationError(f"No condition column {condition!r} in the table")
    grouped = frame.groupby(condition, sort=False)[count_feature]
    summary = pd.DataFrame(
        {
            "wells": grouped.size(),
            "mean_count": grouped.mean(),
            "sd_count": grouped.std(ddof=ddof),
        }
    )
    if control not in summary.index:
        raise EvaluationError(f"Control condition {control!r} is absent from {condition}")
    summary["cv_percent"] = summary.sd_count / summary.mean_count * PERCENT
    reference = summary.loc[control, "mean_count"]
    if not reference:
        raise EvaluationError("The control condition has a mean cell count of zero")
    summary["count_percent_of_control"] = summary.mean_count / reference * PERCENT
    return summary.reset_index()
