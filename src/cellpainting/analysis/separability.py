"""Can the compounds be told apart, and how reliably? — question 4, per well.

A similarity matrix of 13 median profiles says which conditions look alike;
it cannot say how sure we are, because the replicates have already been
collapsed. These functions go back to the wells.

One fact of this plate shapes everything here: the four replicates of a
condition sit next to each other in one plate row. Two replicates therefore
agree for two reasons at once — the same treatment and the same row — and
their agreement overstates how recognizable a compound is. The comparison
that is free of that confound is *across doses*: another dose of the same
compound lives in a different row, so if it still resembles this well more
than other compounds do, the resemblance is the compound's.

Both views are reported, and the stricter one is the headline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cellpainting.analysis.null_model import empirical_p_value
from cellpainting.analysis.similarity import similarity_matrix
from cellpainting.exceptions import EvaluationError

SAME_CONDITION = "same condition"
SAME_COMPOUND = "same compound, other dose"
OTHER_COMPOUND = "other compound"
PAIR_KINDS: tuple[str, ...] = (SAME_CONDITION, SAME_COMPOUND, OTHER_COMPOUND)

#: Hold out one well, or the whole condition (and with it the plate row).
LEAVE_WELL = "leave_one_well_out"
LEAVE_CONDITION = "leave_one_condition_out"


def well_similarity(processed: pd.DataFrame, metric: str = "pearson") -> pd.DataFrame:
    """Similarity of every well to every other, higher meaning more alike.

    Euclidean distance is negated so that all three metrics order pairs the
    same way round.
    """
    matrix = similarity_matrix(processed, metric)
    return -matrix if metric == "euclidean" else matrix


def pair_table(
    similarity: pd.DataFrame, compounds: pd.Series, conditions: pd.Series
) -> pd.DataFrame:
    """Every pair of wells once, labelled by how the two wells are related.

    Args:
        similarity: a square well-by-well matrix from :func:`well_similarity`.
        compounds: the compound of each well, in matrix order.
        conditions: the condition (compound and dose) of each well.

    Returns:
        One row per unordered pair: the two compounds, the similarity and the
        kind of pair.

    Raises:
        EvaluationError: the labels are not aligned with the matrix.
    """
    if not len(similarity) == len(compounds) == len(conditions):
        raise EvaluationError("Compound and condition labels must align with the wells")
    left, right = np.triu_indices(len(similarity), k=1)
    compound = compounds.to_numpy()
    condition = conditions.to_numpy()
    same_condition = condition[left] == condition[right]
    same_compound = compound[left] == compound[right]
    kind = np.where(same_condition, SAME_CONDITION, np.where(same_compound, SAME_COMPOUND, ""))
    return pd.DataFrame(
        {
            "compound_a": compound[left],
            "compound_b": compound[right],
            "similarity": similarity.to_numpy(dtype=float)[left, right],
            "kind": np.where(kind == "", OTHER_COMPOUND, kind),
        }
    )


def pair_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """Median similarity per compound and kind of pair.

    A compound is recognizable when its ``same compound, other dose`` median
    sits clearly above its ``other compound`` median. A high ``same
    condition`` median alone proves less: those wells also share a plate row.
    """
    records = []
    for compound in sorted(set(pairs.compound_a) | set(pairs.compound_b)):
        involved = pairs[(pairs.compound_a == compound) | (pairs.compound_b == compound)]
        record: dict[str, object] = {"compound_id": compound}
        for kind in PAIR_KINDS:
            values = involved.loc[involved.kind == kind, "similarity"]
            record[kind] = float(values.median()) if len(values) else float("nan")
            record[f"{kind} (pairs)"] = int(len(values))
        record["margin"] = record[SAME_COMPOUND] - record[OTHER_COMPOUND]
        records.append(record)
    return pd.DataFrame(records)


def separation_auc(pairs: pd.DataFrame, positive: str = SAME_COMPOUND) -> float:
    """Chance that a same-compound pair is more alike than a cross-compound one.

    This is the area under the ROC curve for telling the two kinds of pair
    apart by similarity alone: 0.5 is no separation, 1.0 is perfect.

    Raises:
        EvaluationError: one of the two kinds of pair is absent.
    """
    inside = pairs.loc[pairs.kind == positive, "similarity"].to_numpy(dtype=float)
    outside = pairs.loc[pairs.kind == OTHER_COMPOUND, "similarity"].to_numpy(dtype=float)
    if not inside.size or not outside.size:
        raise EvaluationError(f"No pairs of kind {positive!r} or {OTHER_COMPOUND!r} to compare")
    wins = (inside[:, None] > outside[None, :]).sum() + 0.5 * (
        inside[:, None] == outside[None, :]
    ).sum()
    return float(wins / (inside.size * outside.size))


def separation_null(
    similarity: pd.DataFrame,
    compounds: pd.Series,
    conditions: pd.Series,
    draws: int = 2000,
    seed: int = 42,
) -> np.ndarray:
    """The cross-dose AUC when compound names are shuffled among conditions.

    Whole conditions are relabelled, never single wells: the replicates of a
    condition are not independent, and shuffling them apart would make any
    structure look significant.

    Returns:
        ``draws`` AUC values under the hypothesis that which dose belongs to
        which compound carries no information.
    """
    if draws < 1:
        raise EvaluationError("The permutation null needs at least one draw")
    generator = np.random.default_rng(seed)
    owners = pd.Series(compounds.to_numpy(), index=conditions.to_numpy())
    owners = owners[~owners.index.duplicated()]
    null = np.empty(draws)
    for draw in range(draws):
        shuffled = pd.Series(generator.permutation(owners.to_numpy()), index=owners.index)
        relabelled = pd.Series(conditions.map(shuffled).to_numpy())
        null[draw] = separation_auc(pair_table(similarity, relabelled, conditions))
    return np.sort(null)


def classify_wells(
    processed: pd.DataFrame,
    compounds: pd.Series,
    conditions: pd.Series,
    scheme: str = LEAVE_CONDITION,
    metric: str = "pearson",
) -> pd.DataFrame:
    """Name each well's compound from the other wells — nearest centroid.

    Args:
        processed: treated wells by features, normalized.
        compounds: the compound of each well.
        conditions: the condition of each well.
        scheme: ``leave_one_well_out`` hides only the well being named;
            ``leave_one_condition_out`` hides its whole condition, so the
            well must be recognized from the *other doses* of its compound,
            which sit in other plate rows.
        metric: how a well is compared with a compound centroid.

    Returns:
        One row per well: the true compound, the predicted one and whether
        they agree.

    Raises:
        EvaluationError: the scheme is unknown, or a compound has nothing left
            to be recognized from once the well's group is hidden.
    """
    if scheme not in {LEAVE_WELL, LEAVE_CONDITION}:
        raise EvaluationError(f"scheme must be {LEAVE_WELL!r} or {LEAVE_CONDITION!r}")
    values = processed.reset_index(drop=True)
    compound = pd.Series(compounds.to_numpy())
    condition = pd.Series(conditions.to_numpy())
    records = []
    for index in range(len(values)):
        hidden = (
            condition.eq(condition[index])
            if scheme == LEAVE_CONDITION
            else pd.Series(values.index == index)
        )
        centroids = values[~hidden].groupby(compound[~hidden].to_numpy()).median()
        if compound[index] not in centroids.index:
            raise EvaluationError(
                f"{compound[index]!r} has no other wells to be recognized from under {scheme}"
            )
        stacked = pd.concat([values.iloc[[index]], centroids])
        scores = well_similarity(stacked, metric).iloc[0, 1:]
        records.append(
            {
                "condition_id": condition[index],
                "compound_id": compound[index],
                "predicted": scores.idxmax(),
                "scheme": scheme,
            }
        )
    frame = pd.DataFrame(records)
    frame["correct"] = frame.compound_id == frame.predicted
    return frame


def confusion(predictions: pd.DataFrame) -> pd.DataFrame:
    """True compound by predicted compound, as counts of wells."""
    labels = sorted(set(predictions.compound_id) | set(predictions.predicted))
    table = pd.crosstab(predictions.compound_id, predictions.predicted)
    return table.reindex(index=labels, columns=labels, fill_value=0)


def separability_summary(
    pairs: pd.DataFrame, null: np.ndarray, predictions: dict[str, pd.DataFrame], alpha: float
) -> pd.DataFrame:
    """The headline numbers of question 4 in one row.

    Returns:
        The cross-dose and within-condition AUC, the permutation p-value of
        the former, and the accuracy of both classification schemes next to
        the accuracy of guessing.
    """
    auc = separation_auc(pairs, SAME_COMPOUND)
    p_value = empirical_p_value(auc, null)
    record: dict[str, object] = {
        "auc_cross_dose": auc,
        "auc_within_condition": separation_auc(pairs, SAME_CONDITION),
        "null_auc_median": float(np.median(null)),
        "null_auc_threshold": float(np.quantile(null, 1 - alpha)),
        "p_value": p_value,
        "separable": bool(p_value < alpha),
    }
    for scheme, frame in predictions.items():
        record[f"accuracy_{scheme}"] = float(frame.correct.mean())
    compounds = next(iter(predictions.values())).compound_id.nunique() if predictions else 0
    record["accuracy_chance"] = 1.0 / compounds if compounds else float("nan")
    return pd.DataFrame([record])
