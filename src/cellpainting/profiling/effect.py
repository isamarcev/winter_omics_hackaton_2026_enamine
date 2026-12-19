"""How far a condition sits from the control — warm-up step 5 and its variants.

The official measure is the root mean square of the z-scores. It says how
large the deviation is and nothing about its direction, which is why the
analysis also carries the profile itself.

Two variants live here as declared alternatives, not as replacements: a
median absolute z-score, which one extreme feature cannot inflate, and a
group-balanced RMS, which stops a channel from dominating simply by
contributing more columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cellpainting.exceptions import EvaluationError


def rms_effect(profile: pd.Series) -> float:
    """Root mean square of a z-score profile — the official effect strength.

    Args:
        profile: z-scores of one condition, one value per feature.

    Returns:
        ``sqrt(mean(z**2))`` over the features that are present.

    Raises:
        EvaluationError: the profile has no usable value.
    """
    values = profile.dropna().to_numpy(dtype=float)
    if values.size == 0:
        raise EvaluationError("Effect strength needs at least one feature")
    return float(np.sqrt(np.mean(np.square(values))))


def median_absolute_effect(profile: pd.Series) -> float:
    """Median of |z| — a robust alternative to :func:`rms_effect`."""
    values = profile.dropna().abs()
    if values.empty:
        raise EvaluationError("Effect strength needs at least one feature")
    return float(values.median())


def group_balanced_rms(profile: pd.Series, groups: dict[str, list[str]]) -> float:
    """RMS computed per feature group, then averaged with equal weights.

    Forty mitochondrial features and ten DNA features do not make the
    mitochondria four times as important; this makes that assumption explicit.

    Args:
        profile: z-scores of one condition.
        groups: group name to the features it contains.

    Returns:
        The mean of the per-group RMS values over groups that have data.

    Raises:
        EvaluationError: no group has a usable feature.
    """
    scores = [
        rms_effect(profile[present])
        for features in groups.values()
        if (present := [name for name in features if name in profile.index])
        and profile[present].notna().any()
    ]
    if not scores:
        raise EvaluationError("No feature group has usable values")
    return float(np.mean(scores))


def effect_table(
    profiles: pd.DataFrame, groups: dict[str, list[str]] | None = None
) -> pd.DataFrame:
    """Every effect measure for every condition profile.

    Args:
        profiles: conditions by features, already z-scored.
        groups: optional feature grouping for the balanced measure.

    Returns:
        One row per condition, indexed as ``profiles`` is.
    """
    table = pd.DataFrame(
        {
            "effect_rms": profiles.apply(rms_effect, axis=1),
            "effect_median_abs": profiles.apply(median_absolute_effect, axis=1),
        }
    )
    if groups:
        table["effect_group_balanced"] = profiles.apply(
            lambda row: group_balanced_rms(row, groups), axis=1
        )
    return table


def group_effects(profiles: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    """Per-group effect strength: conditions by feature group.

    This is the table to read when asking which cellular structure moved. An
    average of signed z-scores would hide a strong effect by cancelling
    opposite directions, so each cell is an RMS.
    """
    columns = {}
    for name, features in groups.items():
        present = [feature for feature in features if feature in profiles.columns]
        if present:
            columns[name] = profiles[present].apply(rms_effect, axis=1)
    if not columns:
        raise EvaluationError("None of the grouped features are in the profiles")
    return pd.DataFrame(columns)
