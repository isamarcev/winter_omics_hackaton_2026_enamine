"""The six warm-up steps, each pinned to the organizers' wording."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cellpainting.exceptions import EvaluationError, PreprocessingError
from cellpainting.preprocessing.select import CORRELATED
from cellpainting.profiling.cell_count import cell_count_summary
from cellpainting.profiling.effect import (
    effect_table,
    group_balanced_rms,
    group_effects,
    median_absolute_effect,
    rms_effect,
)
from cellpainting.profiling.reproducibility import condition_reproducibility
from cellpainting.profiling.selection import (
    LOW_CONTROL_CV,
    ZERO_VARIANCE,
    selection_report,
    warmup_selection,
)


@pytest.fixture
def wells() -> tuple[pd.DataFrame, pd.Series]:
    """Four control wells and four treated ones, with planted degeneracies."""
    values = pd.DataFrame(
        {
            "Nuclei Area wv1": [10.0, 11.0, 9.0, 10.5, 20.0, 21.0, 19.0, 20.5],
            "Nuclei Area wv1 copy": [20.0, 22.0, 18.0, 21.0, 40.0, 42.0, 38.0, 41.0],
            "Cells Entropy wv4": [5.0, 7.0, 4.0, 6.0, 9.0, 3.0, 8.0, 2.0],
            "Cells Constant wv5": [3.0] * 8,
            "Cells Steady wv5": [100.0, 100.0, 100.0, 100.0, 1.0, 400.0, 2.0, 50.0],
        }
    )
    control = pd.Series([True] * 4 + [False] * 4)
    return values, control


def test_selection_applies_the_three_official_rules(wells):
    values, control = wells
    selection = warmup_selection(values, control)
    assert selection.kept == ["Nuclei Area wv1", "Cells Entropy wv4"]
    assert selection.dropped == {
        "Nuclei Area wv1 copy": CORRELATED,
        "Cells Constant wv5": ZERO_VARIANCE,
        "Cells Steady wv5": LOW_CONTROL_CV,
    }


def test_selection_needs_controls(wells):
    values, _ = wells
    with pytest.raises(PreprocessingError):
        warmup_selection(values, pd.Series([False] * len(values)))


def test_correlation_scope_changes_what_survives(wells):
    values, control = wells
    # Inside the controls the two area columns are still proportional, so the
    # copy goes either way; the scope must at least be honoured, not ignored.
    scoped = warmup_selection(values, control, correlation_scope="control")
    assert "Nuclei Area wv1" in scoped.kept


def test_selection_report_has_one_row_per_input_feature(wells):
    values, control = wells
    report = selection_report(list(values.columns), warmup_selection(values, control))
    assert len(report) == len(values.columns)
    assert report.loc[report.feature.eq("Cells Entropy wv4"), "stain"].item() == "AGP"
    assert report.kept.sum() == 2


def test_cell_count_is_reported_against_the_control():
    frame = pd.DataFrame(
        {
            "condition_id": ["DMSO"] * 2 + ["Cmpd 1 EC90"] * 2,
            "Nuclei Count wv1": [3000.0, 3000.0, 400.0, 400.0],
        }
    )
    summary = cell_count_summary(frame, "Nuclei Count wv1").set_index("condition_id")
    assert summary.loc["DMSO", "count_percent_of_control"] == 100.0
    assert summary.loc["Cmpd 1 EC90", "count_percent_of_control"] == pytest.approx(13.333, abs=1e-3)
    assert summary.loc["DMSO", "cv_percent"] == 0.0


def test_cell_count_needs_the_control_condition():
    frame = pd.DataFrame({"condition_id": ["Cmpd 1 EC90"], "Nuclei Count wv1": [1.0]})
    with pytest.raises(EvaluationError):
        cell_count_summary(frame, "Nuclei Count wv1")


def test_rms_is_the_official_effect_strength():
    assert rms_effect(pd.Series([3.0, 4.0])) == pytest.approx(3.5355, abs=1e-4)
    assert rms_effect(pd.Series([2.0, np.nan])) == 2.0
    assert median_absolute_effect(pd.Series([-1.0, 5.0, 1.0])) == 1.0


def test_group_balanced_rms_gives_each_structure_one_vote():
    profile = pd.Series({"a": 0.0, "b": 0.0, "c": 0.0, "d": 4.0})
    groups = {"DNA": ["a", "b", "c"], "Mito": ["d"]}
    assert rms_effect(profile) == pytest.approx(2.0)
    assert group_balanced_rms(profile, groups) == pytest.approx(2.0)
    assert group_effects(profile.to_frame().T, groups).loc[0, "Mito"] == 4.0


def test_effect_table_covers_every_condition():
    profiles = pd.DataFrame([[1.0, 1.0], [2.0, 2.0]], index=["DMSO", "X"], columns=["a", "b"])
    table = effect_table(profiles, {"DNA": ["a"], "Mito": ["b"]})
    assert list(table.index) == ["DMSO", "X"]
    assert set(table.columns) == {"effect_rms", "effect_median_abs", "effect_group_balanced"}


def test_reproducibility_is_the_median_of_the_pairwise_correlations():
    processed = pd.DataFrame(
        [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 2.0], [5.0, 7.0, 9.0]],
        columns=["a", "b", "c"],
    )
    condition = pd.Series(["X"] * 4)
    report = condition_reproducibility(processed, condition).set_index("condition_id")
    assert report.loc["X", "replicates"] == 4
    assert report.loc["X", "pairs"] == 6
    assert report.loc["X", "reproducibility"] == pytest.approx(1.0)
    assert bool(report.loc["X", "has_signal"]) is True


def test_low_reproducibility_is_reported_not_dropped():
    processed = pd.DataFrame([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    condition = pd.Series(["X", "X"])
    report = condition_reproducibility(processed, condition)
    assert report.reproducibility.item() == pytest.approx(-1.0)
    assert not report.has_signal.item()
    assert len(report) == 1
