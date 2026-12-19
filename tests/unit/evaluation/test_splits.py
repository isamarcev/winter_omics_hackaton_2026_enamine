"""Group-disjoint splitting."""

from __future__ import annotations

import pytest

from cellpainting.evaluation.splits import assign_splits, split_verification
from cellpainting.exceptions import EvaluationError


def test_a_compound_never_crosses_partitions(small_table):
    labelled = small_table.subset(small_table.frame.moa.notna())
    split = assign_splits(labelled.frame, "moa", "compound_id", seed=42)
    assert split.groupby(labelled.frame.compound_id).nunique().max() == 1
    assert set(split) == {"train", "validation", "test"}


def test_verification_reports_zero_overlap(small_table):
    labelled = small_table.subset(small_table.frame.moa.notna())
    split = assign_splits(labelled.frame, "moa", "compound_id", seed=42)
    report = split_verification(labelled.frame, split, "compound_id")
    assert report["overlapping_groups"] == 0


def test_missing_group_is_refused(small_table):
    labelled = small_table.subset(small_table.frame.moa.notna())
    frame = labelled.frame.copy()
    frame.loc[0, "compound_id"] = None
    with pytest.raises(EvaluationError, match="needs a compound_id"):
        assign_splits(frame, "moa", "compound_id")
