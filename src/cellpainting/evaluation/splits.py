"""Group-disjoint splits.

Every replicate of a compound belongs to one partition. A split that leaks a
compound across partitions turns a hard problem into an easy one and the score
stops meaning anything, so the checks here are deliberately strict.
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from cellpainting.exceptions import EvaluationError

logger = logging.getLogger(__name__)

PARTITIONS: tuple[str, ...] = ("train", "validation", "test")


def assign_splits(
    frame: pd.DataFrame,
    target: str,
    group: str,
    seed: int = 42,
    test_folds: int = 5,
    validation_folds: int = 4,
) -> pd.Series:
    """Split rows into train, validation and test without splitting a group.

    Args:
        frame: labelled rows.
        target: the label column used for stratification.
        group: the column that must not be split, usually ``compound_id``.
        seed: random seed.
        test_folds: ``1 / test_folds`` of the data becomes the test partition.
        validation_folds: the same, applied to what is left.

    Returns:
        A series of partition names indexed like ``frame``.

    Raises:
        EvaluationError: groups are missing, a class is absent from a
            partition, or a group ends up in two partitions.
    """
    if frame[group].isna().any():
        raise EvaluationError(f"Every labelled row needs a {group}")
    if frame[target].nunique() < 2:
        raise EvaluationError("Need at least two classes")

    split = pd.Series("train", index=frame.index, name="split")
    remaining = frame
    for partition, folds in (("test", test_folds), ("validation", validation_folds)):
        splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        keep, held = next(splitter.split(remaining, remaining[target], remaining[group]))
        split.loc[remaining.index[held]] = partition
        remaining = remaining.iloc[keep]
    _check_split(frame, split, target, group)
    logger.info("split sizes %s", split.value_counts().to_dict())
    return split


def load_split_file(
    path: str, sample_ids: pd.Series, group: pd.Series, target: pd.Series
) -> pd.Series:
    """Read organizer-supplied assignments and verify they are usable.

    Args:
        path: CSV with ``sample_id`` and ``split`` columns.
        sample_ids: identifiers of the labelled rows, in table order.
        group: the grouping column for those rows.
        target: the label column for those rows.
    """
    supplied = pd.read_csv(path, dtype=str).set_index("sample_id", verify_integrity=True)["split"]
    split = sample_ids.astype(str).map(supplied).rename("split")
    if split.isna().any():
        raise EvaluationError(f"{path} has no assignment for some labelled rows")
    if set(split) != set(PARTITIONS):
        raise EvaluationError(f"{path} must use exactly the partitions {list(PARTITIONS)}")
    frame = pd.DataFrame(
        {"group": group.to_numpy(), "target": target.to_numpy()}, index=split.index
    )
    _check_split(frame, split, "target", "group")
    return split


def _check_split(frame: pd.DataFrame, split: pd.Series, target: str, group: str) -> None:
    """Fail loudly on group overlap or a class missing from a partition."""
    if split.groupby(frame[group]).nunique().max() != 1:
        raise EvaluationError(f"Some {group} values appear in more than one partition")
    classes = set(frame[target])
    for partition in PARTITIONS:
        present = set(frame.loc[split == partition, target])
        if present != classes:
            raise EvaluationError(
                f"Partition {partition!r} is missing classes {sorted(classes - present)}"
            )


def split_verification(frame: pd.DataFrame, split: pd.Series, group: str) -> dict[str, object]:
    """A small report proving the split is group-disjoint, saved with every run."""
    return {
        "group": group,
        "overlapping_groups": int(split.groupby(frame[group]).nunique().gt(1).sum()),
        "rows_by_partition": {str(k): int(v) for k, v in split.value_counts().items()},
        "groups_by_partition": {
            str(partition): int(frame.loc[split == partition, group].nunique())
            for partition in PARTITIONS
        },
    }
