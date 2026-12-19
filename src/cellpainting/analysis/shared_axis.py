"""What the compounds have in common, and what is left of each without it.

When several compounds produce the same broad phenotype, their profiles
correlate and the compounds look alike — but that says they share a
response, not that they do nothing of their own. Here each condition profile
is split into its projection on a shared direction and the remainder.

The shared direction of a compound is estimated from the *other* compounds
only, so a compound never defines the axis it is measured against. The price
is that every compound has its own axis: remainders of different compounds
are not on a common footing and must not be compared feature by feature.

This is a description. The shared axis is not a measured "toxicity": cell
loss may cause the morphology change or follow from it, and nothing here
tells those apart.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cellpainting.exceptions import EvaluationError


def shared_direction(profiles: pd.DataFrame) -> np.ndarray:
    """The mean direction of several profiles, as a unit vector.

    Every profile is scaled to unit length first, so a strong condition
    counts as much as a weak one: the axis is about direction, not size.

    Raises:
        EvaluationError: no profile, a zero profile, or directions that cancel out.
    """
    values = profiles.to_numpy(dtype=float)
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    if values.size == 0 or np.any(lengths == 0):
        raise EvaluationError("A shared direction needs non-zero profiles")
    mean = (values / lengths).mean(axis=0)
    length = float(np.linalg.norm(mean))
    if length == 0:
        raise EvaluationError("The profiles point in opposing directions; there is no shared axis")
    return mean / length


def split_on_shared_axis(
    profiles: pd.DataFrame, compounds: pd.Series, defines_axis: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split every profile into a shared part and a remainder.

    Args:
        profiles: treated conditions by features.
        compounds: the compound of each profile row, aligned with it.
        defines_axis: whether a row may be used to estimate an axis — the
            workflow leaves out doses too weak to have a direction.

    Returns:
        ``(summary, residuals)``. The summary has one row per condition: total
        effect, the part along the shared axis, the remainder (all as RMS over
        features) and the share of the squared profile the axis accounts for.
        The residuals are conditions by features.

    Raises:
        EvaluationError: the inputs are not aligned, or a compound has no
            other compound to take an axis from.
    """
    if not len(profiles) == len(compounds) == len(defines_axis):
        raise EvaluationError("Profiles, compounds and the axis mask must be aligned")
    owners, usable = compounds.to_numpy(), defines_axis.to_numpy(dtype=bool)
    records, residuals = [], {}
    for compound in pd.unique(owners):
        others = profiles.loc[(owners != compound) & usable]
        if others.empty:
            raise EvaluationError(f"No other compound to take a shared axis from for {compound!r}")
        axis = shared_direction(others)
        for condition, profile in profiles.loc[owners == compound].iterrows():
            values = profile.to_numpy(dtype=float)
            along = float(values @ axis)
            residual = values - along * axis
            residuals[condition] = residual
            records.append(_summary_row(condition, compound, values, along, residual))
    frame = pd.DataFrame.from_dict(residuals, orient="index", columns=profiles.columns)
    return pd.DataFrame(records), frame.loc[profiles.index]


def _summary_row(
    condition: object, compound: object, values: np.ndarray, along: float, residual: np.ndarray
) -> dict[str, object]:
    """The sizes of one split, all on the RMS scale of an effect strength."""
    features = values.size
    energy = float(np.square(values).sum())
    return {
        "condition_id": condition,
        "compound_id": compound,
        "effect_rms": float(np.sqrt(energy / features)),
        "shared_rms": abs(along) / float(np.sqrt(features)),
        "residual_rms": float(np.sqrt(np.square(residual).mean())),
        "shared_fraction": along**2 / energy if energy else float("nan"),
    }


def group_medians(residuals: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    """Median residual per feature group — where a compound's own trace sits.

    Returns:
        Feature groups by conditions, strongest group first.
    """
    medians = {
        name: residuals[present].median(axis=1)
        for name, features in groups.items()
        if (present := [feature for feature in features if feature in residuals.columns])
    }
    if not medians:
        raise EvaluationError("None of the grouped features are in the residuals")
    table = pd.DataFrame(medians).T
    return table.loc[table.abs().max(axis=1).sort_values(ascending=False).index]
