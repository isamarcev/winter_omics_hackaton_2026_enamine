"""How big is an effect that is only noise?

Without this, every effect strength is a number without a yardstick: 1.7 is
larger than 0.2, and nothing says whether that difference means anything.
The yardstick is built from the control wells themselves — draw fake
"conditions" out of DMSO, profile them exactly as a real condition is
profiled, and look at the effect strengths that come out. An observed effect
below that distribution is indistinguishable from the noise of the assay.

Two honest caveats, both repeated in ``docs/methods.md``:

* The z-scores were centred and scaled on these same control wells, so a
  bootstrap over them understates the true spread. The null is optimistic:
  it is a floor, not a confidence interval.
* Four control wells are four control wells. Resampling cannot create
  information that the plate does not contain, and the resulting quantiles
  are themselves uncertain. Use the null to reject weak effects, never to
  certify strong ones.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd

from cellpainting.exceptions import EvaluationError
from cellpainting.profiling.effect import rms_effect
from cellpainting.profiling.reproducibility import replicate_correlations

logger = logging.getLogger(__name__)

DEFAULT_DRAWS = 2000
DEFAULT_ALPHA = 0.05


def bootstrap_null(
    controls: pd.DataFrame,
    replicates: int,
    draws: int = DEFAULT_DRAWS,
    seed: int = 42,
    statistic: Callable[[pd.Series], float] = rms_effect,
) -> np.ndarray:
    """Effect strengths of fake conditions drawn from the control wells.

    Each draw takes ``replicates`` control wells with replacement, collapses
    them with the median — the same way a real condition profile is built —
    and measures the effect. Sampling with replacement is not a nicety here:
    with four controls, sampling without it would return the same four wells
    every time.

    Args:
        controls: control wells by features, already normalized.
        replicates: how many wells a real condition has.
        draws: how many fake conditions to build.
        seed: random seed.
        statistic: the effect measure to apply to each fake profile.

    Returns:
        One effect strength per draw, sorted ascending.

    Raises:
        EvaluationError: there are no control wells, or the arguments are not
            positive.
    """
    if controls.empty:
        raise EvaluationError("The null distribution needs control wells")
    if min(replicates, draws) < 1:
        raise EvaluationError("replicates and draws must be positive")
    rng = np.random.default_rng(seed)
    values = controls.to_numpy(dtype=float)
    columns = pd.Index(controls.columns)
    sampled = rng.integers(0, len(values), size=(draws, replicates))
    medians = np.nanmedian(values[sampled], axis=1)
    effects = np.array(
        [statistic(pd.Series(profile, index=columns)) for profile in medians], dtype=float
    )
    logger.info(
        "null from %d control wells: %d draws, 95th percentile %.3f",
        len(controls),
        draws,
        float(np.percentile(effects, 95)),
    )
    return np.sort(effects)


def empirical_p_value(observed: float, null: np.ndarray) -> float:
    """Share of the null at least as extreme as the observation.

    The +1 in both parts is the standard correction: a draw can never prove
    that a p-value is exactly zero, only that it is below ``1 / (draws + 1)``.
    """
    if null.size == 0:
        raise EvaluationError("An empirical p-value needs a non-empty null")
    return float((1 + np.sum(null >= observed)) / (1 + null.size))


def effect_significance(
    effects: pd.Series, null: np.ndarray, alpha: float = DEFAULT_ALPHA
) -> pd.DataFrame:
    """Compare each observed effect with the control null.

    Args:
        effects: effect strength per condition.
        null: the distribution from :func:`bootstrap_null`.
        alpha: the quantile used as the threshold, 0.05 by default.

    Returns:
        One row per condition: the observed effect, the null threshold, the
        empirical p-value and whether the effect clears the noise.
    """
    if not 0.0 < alpha < 1.0:
        raise EvaluationError("alpha must be between 0 and 1")
    threshold = float(np.quantile(null, 1 - alpha))
    frame = pd.DataFrame(
        {
            "condition_id": effects.index,
            "effect": effects.to_numpy(dtype=float),
            "null_threshold": threshold,
            "null_median": float(np.median(null)),
            "p_value": [empirical_p_value(value, null) for value in effects],
        }
    )
    frame["above_noise"] = frame.p_value < alpha
    return frame.reset_index(drop=True)


def reproducibility_null(controls: pd.DataFrame) -> dict[str, float]:
    """What replicate agreement looks like when there is nothing to agree on.

    The control wells are replicates of no treatment, so the correlations
    between them are the reproducibility of noise. A condition whose
    replicates agree no better than DMSO wells agree with each other has no
    reproducible signal, whatever the 0.8 threshold says.

    Returns:
        The median, the maximum and the number of control pairs.
    """
    correlations = replicate_correlations(controls)
    if not correlations:
        raise EvaluationError("The reproducibility null needs at least two control wells")
    finite = [value for value in correlations if np.isfinite(value)]
    if not finite:
        raise EvaluationError("Control correlations are undefined; check for constant profiles")
    return {
        "pairs": float(len(finite)),
        "median": float(np.median(finite)),
        "max": float(np.max(finite)),
    }
