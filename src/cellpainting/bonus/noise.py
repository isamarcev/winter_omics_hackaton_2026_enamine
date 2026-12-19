"""How large an observation gets when nothing was done to the cells.

A fixed threshold on a median z-score is a guess about the noise. The control
wells measure it: a few of them pose as a treated condition, the rest serve as
its control, and the observation is read exactly as for a real condition.
Whatever such a condition shows is noise by construction, so a quantile of
those values is a threshold that belongs to this plate and to each
observation separately — an observation built from one feature is noisier
than a median over three.

What it does not cover: anything that differs between control and treated
wells for reasons other than the compound, such as plate position.
"""

from __future__ import annotations

import itertools
import logging
import math

import numpy as np
import pandas as pd

from cellpainting.bonus.moa_evidence import EvidenceBook
from cellpainting.exceptions import EvaluationError

logger = logging.getLogger(__name__)

#: Controls that must remain as the reference once some pose as a condition.
MIN_REFERENCE_WELLS = 2
#: Above this many ways to choose the posing wells they are sampled, not enumerated.
MAX_DRAWS = 5000


def observation_noise(
    values: pd.DataFrame,
    book: EvidenceBook,
    replicates: int,
    alpha: float = 0.05,
    ddof: int = 0,
    seed: int = 0,
) -> pd.DataFrame:
    """Noise threshold of every measurable observation, from the control wells alone.

    Args:
        values: control wells by features, on the measurement scale.
        book: the declared observations.
        replicates: wells in a treated condition; as many controls pose as one.
        alpha: the threshold is the ``1 - alpha`` quantile of the absolute values.
        ddof: delta degrees of freedom of the control spread, as in the profile.
        seed: used only when the choices are too many to enumerate.

    Returns:
        One row per observation with at least one feature: the threshold and
        how many control-only conditions it was estimated from.

    Raises:
        EvaluationError: too few control wells to pose as a condition and
            still leave a reference.
    """
    if replicates < 1 or len(values) < replicates + MIN_REFERENCE_WELLS:
        raise EvaluationError(
            f"{len(values)} control wells cannot pose as a condition of {replicates} "
            f"and leave {MIN_REFERENCE_WELLS} as a reference"
        )
    members = {
        observation.id: features
        for observation in book.observations
        if (features := observation.matches(list(values.columns)))
    }
    matrix = values.to_numpy(dtype=float)
    columns = {
        key: [values.columns.get_loc(name) for name in names] for key, names in members.items()
    }
    draws = [
        _posed_observations(matrix, list(posing), columns, ddof)
        for posing in _choices(len(values), replicates, seed)
    ]
    noise = pd.DataFrame(draws).abs()
    return pd.DataFrame(
        {
            "observation": list(members),
            "noise_threshold": noise.quantile(1 - alpha).reindex(list(members)).to_numpy(),
            "control_conditions": len(noise),
        }
    )


def _choices(wells: int, size: int, seed: int) -> list[tuple[int, ...]]:
    """Every way to pick the posing wells, or a random sample when there are too many."""
    if math.comb(wells, size) <= MAX_DRAWS:
        return list(itertools.combinations(range(wells), size))
    generator = np.random.default_rng(seed)
    return [tuple(generator.choice(wells, size=size, replace=False)) for _ in range(MAX_DRAWS)]


def _posed_observations(
    matrix: np.ndarray, posing: list[int], columns: dict[str, list[int]], ddof: int
) -> dict[str, float]:
    """Median z of each observation for control wells read against the other controls."""
    rest = np.delete(matrix, posing, axis=0)
    spread = rest.std(axis=0, ddof=ddof)
    spread[spread == 0] = np.nan
    profile = np.nanmedian((matrix[posing] - rest.mean(axis=0)) / spread, axis=0)
    return {key: float(np.nanmedian(profile[index])) for key, index in columns.items()}
