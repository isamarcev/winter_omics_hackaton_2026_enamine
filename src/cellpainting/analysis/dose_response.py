"""Does the effect grow with the dose? — question 2.

Two things are asked of a dose series, and they are not the same question:
does the effect get *stronger* (magnitude), and does it stay the *same kind*
of effect (direction). A compound whose EC90 profile points elsewhere than
its EC20 profile is doing something different at the top dose, not more of
the same.

With three concentrations there is no honest curve to fit. These functions
report the points, their order and the direction, and nothing is extrapolated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cellpainting.exceptions import EvaluationError

#: Dose labels from weakest to strongest; unknown labels sort after these.
DOSE_ORDER: tuple[str, ...] = ("control", "EC20", "EC50", "EC80", "EC90")


def sort_doses(doses: list[str]) -> list[str]:
    """Order dose labels by strength, keeping unknown ones at the end."""
    known = [dose for dose in DOSE_ORDER if dose in doses]
    return known + sorted(set(doses) - set(known))


def dose_response(effects: pd.Series, compounds: pd.Series, doses: pd.Series) -> pd.DataFrame:
    """Effect strength per compound and dose, with a monotonicity verdict.

    Args:
        effects: effect strength of each condition.
        compounds: the compound of each condition, aligned with ``effects``.
        doses: the dose of each condition, aligned with ``effects``.

    Returns:
        One row per compound: the effect at each dose it has, whether the
        series is monotonically increasing, and the span between the weakest
        and strongest dose.

    Raises:
        EvaluationError: the three series are not aligned.
    """
    if not len(effects) == len(compounds) == len(doses):
        raise EvaluationError("Effects, compounds and doses must be aligned")
    frame = pd.DataFrame(
        {
            "effect": effects.to_numpy(),
            "compound_id": compounds.to_numpy(),
            "dose": doses.to_numpy(),
        }
    )
    records = []
    for compound, rows in frame.groupby("compound_id", sort=False):
        ordered = rows.set_index("dose").effect.reindex(sort_doses(list(rows.dose)))
        values = ordered.to_numpy(dtype=float)
        record = {
            "compound_id": compound,
            "doses": len(values),
            "monotonic": bool(np.all(np.diff(values) > 0)),
            "span": float(values[-1] - values[0]) if len(values) > 1 else 0.0,
        }
        record.update({f"effect_{dose}": float(value) for dose, value in ordered.items()})
        records.append(record)
    return pd.DataFrame(records)


def direction_consistency(
    profiles: pd.DataFrame, compounds: pd.Series, doses: pd.Series
) -> pd.DataFrame:
    """Cosine similarity between consecutive doses of one compound.

    A value near one means the top dose amplifies the phenotype already
    visible at the bottom dose; a lower value means the phenotype changed.

    Args:
        profiles: conditions by features, one row per condition.
        compounds: the compound of each profile row, aligned with it.
        doses: the dose of each profile row, aligned with it.

    Returns:
        One row per consecutive pair of doses, with their cosine similarity.

    Raises:
        EvaluationError: the three inputs are not aligned.
    """
    from cellpainting.analysis.similarity import similarity_matrix

    if not len(profiles) == len(compounds) == len(doses):
        raise EvaluationError("Profiles, compounds and doses must be aligned")
    annotations = pd.DataFrame(
        {"compound_id": compounds.to_numpy(), "dose": doses.to_numpy()}, index=profiles.index
    )
    records = []
    for compound, rows in annotations.groupby("compound_id", sort=False):
        ordered = rows.assign(order=rows.dose.map(_dose_rank)).sort_values("order")
        if len(ordered) < 2:
            continue
        matrix = similarity_matrix(
            profiles.loc[ordered.index].set_axis(list(ordered.dose)), metric="cosine"
        )
        names = list(matrix.index)
        records += [
            {
                "compound_id": compound,
                "from_dose": names[index],
                "to_dose": names[index + 1],
                "cosine": float(matrix.iloc[index, index + 1]),
            }
            for index in range(len(names) - 1)
        ]
    return pd.DataFrame(records)


def _dose_rank(dose: str) -> int:
    """Position of a dose label in the strength order."""
    return DOSE_ORDER.index(dose) if dose in DOSE_ORDER else len(DOSE_ORDER)
