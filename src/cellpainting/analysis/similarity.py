"""Are two conditions the same phenotype? — question 4.

Pearson asks whether the pattern of change is the same, cosine asks whether
the direction is, Euclidean asks how far apart the profiles are. They
disagree in useful ways: two conditions can point the same way and be very
different in magnitude, which is what a dose series looks like.

A high similarity is not evidence of a shared molecular target. It says the
cells ended up looking alike.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cellpainting.exceptions import EvaluationError

METRICS: frozenset[str] = frozenset({"pearson", "cosine", "euclidean"})


def similarity_matrix(profiles: pd.DataFrame, metric: str = "pearson") -> pd.DataFrame:
    """Compare every condition profile with every other.

    Args:
        profiles: conditions by features, already normalized.
        metric: ``pearson``, ``cosine`` or ``euclidean``.

    Returns:
        A square frame indexed and labelled by condition.

    Raises:
        EvaluationError: the metric is unknown or the profiles are empty.
    """
    if metric not in METRICS:
        raise EvaluationError(f"similarity metric must be one of {sorted(METRICS)}")
    if profiles.empty:
        raise EvaluationError("No profiles to compare")
    values = profiles.fillna(0.0).to_numpy(dtype=float)
    if metric == "pearson":
        matrix = np.corrcoef(values)
    elif metric == "cosine":
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        matrix = (values / np.where(norms == 0, 1.0, norms)) @ (
            values / np.where(norms == 0, 1.0, norms)
        ).T
    else:
        difference = values[:, None, :] - values[None, :, :]
        matrix = np.linalg.norm(difference, axis=2)
    matrix = np.atleast_2d(np.nan_to_num(matrix, nan=0.0))
    return pd.DataFrame(matrix, index=profiles.index, columns=profiles.index)


def nearest_conditions(matrix: pd.DataFrame, k: int = 1) -> pd.DataFrame:
    """For each condition, the most similar other conditions.

    Args:
        matrix: a similarity matrix from :func:`similarity_matrix`.
        k: how many neighbours to report.

    Returns:
        One row per condition and rank, with the neighbour and the score.
    """
    records = []
    for condition in matrix.index:
        others = matrix.loc[condition].drop(index=condition)
        for rank, (neighbour, score) in enumerate(
            others.sort_values(ascending=False).head(k).items(), start=1
        ):
            records.append(
                {
                    "condition_id": condition,
                    "rank": rank,
                    "neighbour": neighbour,
                    "similarity": float(score),
                }
            )
    return pd.DataFrame(records)


def top_features(profiles: pd.DataFrame, count: int = 10) -> pd.DataFrame:
    """The features that move most, per condition, with their direction.

    This is the table a biologist reads: a signed z-score says which way the
    measurement went, which an effect strength deliberately throws away.
    """
    if count < 1:
        raise EvaluationError("top_features needs a positive count")
    records = []
    for condition, profile in profiles.iterrows():
        ranked = profile.reindex(profile.abs().sort_values(ascending=False).index).head(count)
        for rank, (feature, value) in enumerate(ranked.items(), start=1):
            records.append(
                {
                    "condition_id": condition,
                    "rank": rank,
                    "feature": feature,
                    "z": float(value),
                    "direction": "up" if value > 0 else "down",
                }
            )
    return pd.DataFrame(records)
