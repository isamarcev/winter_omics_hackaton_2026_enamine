"""A second scale for the same effect: the spread inside every condition.

The official z-score divides by the spread of the control wells alone. With
four DMSO wells that spread is itself a noisy number: a feature whose four
control values happen to sit close together turns a modest change into a huge
z-score, and a handful of such features decide the effect strength.

Replicates of *any* condition say how much a feature wobbles between wells
that were treated alike. Pooling their deviations from their own condition
mean estimates the same well-to-well noise from every well of the plate, and
no single control well can move it much.

The null that goes with it is built from those same deviations, and it is
honest about one thing the control bootstrap is not: the control mean a
condition is compared with is itself an average of a few noisy wells.

What this assumes, and it is an assumption: the well-to-well noise is the
same in every condition. Sparse wells are noisier, so for low doses the
pooled spread — and with it the threshold — errs on the cautious side.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd

from cellpainting.exceptions import EvaluationError
from cellpainting.profiling.effect import rms_effect

logger = logging.getLogger(__name__)

DEFAULT_DRAWS = 2000


def within_condition_residuals(values: pd.DataFrame, conditions: pd.Series) -> pd.DataFrame:
    """Each well minus the mean of its own condition.

    Args:
        values: wells by features, on the raw measurement scale.
        conditions: the condition of every well, aligned with ``values``.

    Returns:
        Residuals of the same shape as ``values``.

    Raises:
        EvaluationError: the inputs are not aligned.
    """
    if len(values) != len(conditions):
        raise EvaluationError("Values and conditions must be aligned")
    labels = conditions.to_numpy()
    return values - values.groupby(labels, sort=False).transform("mean")


def pooled_within_sd(values: pd.DataFrame, conditions: pd.Series) -> pd.Series:
    """Standard deviation between replicates, pooled over every condition.

    Returns:
        One value per feature: ``sqrt(sum of squared residuals / (wells - conditions))``.

    Raises:
        EvaluationError: no condition has a second replicate, or a feature
            does not vary between replicates at all.
    """
    residuals = within_condition_residuals(values, conditions)
    freedom = len(values) - conditions.nunique()
    if freedom < 1:
        raise EvaluationError("A pooled spread needs at least one condition with two replicates")
    spread = np.sqrt(np.square(residuals).sum() / freedom)
    constant = spread.index[spread.le(0)].tolist()
    if constant:
        raise EvaluationError(f"No variation between replicates for: {constant[:5]}")
    return spread


def pooled_profiles(values: pd.DataFrame, conditions: pd.Series, control: str) -> pd.DataFrame:
    """Condition mean minus control mean, in units of the pooled spread.

    Args:
        values: wells by features, on the raw measurement scale.
        conditions: the condition of every well.
        control: the condition every other one is compared with.

    Returns:
        Conditions by features, in order of first appearance. The control row
        is zero by construction.

    Raises:
        EvaluationError: the control condition is absent.
    """
    means = values.groupby(conditions.to_numpy(), sort=False).mean()
    if control not in means.index:
        raise EvaluationError(f"No wells of the control condition {control!r}")
    return (means - means.loc[control]) / pooled_within_sd(values, conditions)


def residual_null(
    values: pd.DataFrame,
    conditions: pd.Series,
    control: str,
    draws: int = DEFAULT_DRAWS,
    seed: int = 42,
    statistic: Callable[[pd.Series], float] = rms_effect,
) -> np.ndarray:
    """Effect strengths of fake comparisons in which nothing was treated.

    Each draw builds a fake condition and a fake control out of replicate
    residuals — whole wells, so correlated features stay correlated — and
    measures the difference of their means exactly as
    :func:`pooled_profiles` does.

    Args:
        values: wells by features, on the raw measurement scale.
        conditions: the condition of every well.
        control: the control condition; its size sets the fake control's size.
        draws: how many fake comparisons to build.
        seed: random seed.
        statistic: the effect measure applied to each fake profile.

    Returns:
        One effect strength per draw, sorted ascending.

    Raises:
        EvaluationError: ``draws`` is not positive or the control is absent.
    """
    if draws < 1:
        raise EvaluationError("draws must be positive")
    sizes = conditions.value_counts()
    if control not in sizes.index:
        raise EvaluationError(f"No wells of the control condition {control!r}")
    noise = _standardized_noise(values, conditions)
    treated_size = int(sizes.drop(index=control).max()) if len(sizes) > 1 else int(sizes[control])
    rng = np.random.default_rng(seed)
    fake_condition = noise[rng.integers(0, len(noise), size=(draws, treated_size))].mean(axis=1)
    fake_control = noise[rng.integers(0, len(noise), size=(draws, int(sizes[control])))].mean(
        axis=1
    )
    columns = pd.Index(values.columns)
    effects = np.array(
        [statistic(pd.Series(row, index=columns)) for row in fake_condition - fake_control]
    )
    logger.info("residual null: %d draws, 95th percentile %.3f", draws, np.percentile(effects, 95))
    return np.sort(effects)


def _standardized_noise(values: pd.DataFrame, conditions: pd.Series) -> np.ndarray:
    """Replicate residuals in pooled-spread units, one row per well.

    Wells that are the only one of their condition carry no residual and are
    left out.
    """
    labels = pd.Series(conditions.to_numpy(), index=values.index)
    sizes = labels.map(labels.value_counts())
    residuals = within_condition_residuals(values, labels)
    replicated = sizes.gt(1).to_numpy()
    # why: subtracting a mean of n wells shrinks the residual variance by (n - 1) / n;
    # undoing that puts every well back on the scale of the pooled spread.
    inflation = np.sqrt(sizes[replicated] / (sizes[replicated] - 1)).to_numpy()[:, None]
    scaled = residuals.loc[replicated] / pooled_within_sd(values, labels)
    return scaled.to_numpy(dtype=float) * inflation


def control_sensitivity(
    values: pd.DataFrame, conditions: pd.Series, control: str, ddof: int = 0
) -> pd.DataFrame:
    """How much each scale moves when one control well is left out.

    The official scale is refitted on the remaining control wells and the
    pooled one on the remaining plate; a measure worth reporting should not
    depend on which single DMSO well happens to be on the plate.

    Args:
        values: wells by features, on the raw measurement scale.
        conditions: the condition of every well.
        control: the control condition.
        ddof: delta degrees of freedom of the official control spread.

    Returns:
        One row per left-out control well and treated condition, with the
        effect strength on both scales.

    Raises:
        EvaluationError: fewer than three control wells, so nothing can be left out.
    """
    labels = pd.Series(conditions.to_numpy(), index=values.index)
    controls = labels.index[labels.eq(control)]
    if len(controls) < 3:
        raise EvaluationError("Leaving a control well out needs at least three of them")
    records = []
    for dropped in controls:
        kept, kept_labels = values.drop(index=dropped), labels.drop(index=dropped)
        reference = kept.loc[kept_labels.eq(control)]
        # why: three wells can agree exactly on a feature; it then has no scale
        # and drops out of the effect instead of turning it infinite.
        scale = reference.std(ddof=ddof).replace(0, np.nan)
        official = ((kept - reference.mean()) / scale).groupby(kept_labels.to_numpy(), sort=False)
        pooled = pooled_profiles(kept, kept_labels, control)
        for condition, profile in official.median().drop(index=control).iterrows():
            records.append(
                {
                    "dropped_control": dropped,
                    "condition_id": condition,
                    "effect_rms": rms_effect(profile),
                    "effect_rms_pooled": rms_effect(pooled.loc[condition]),
                }
            )
    return pd.DataFrame(records)
