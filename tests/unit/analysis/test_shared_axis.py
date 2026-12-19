"""The shared axis: what compounds have in common, and what is left of each."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cellpainting.analysis.shared_axis import (
    group_medians,
    shared_direction,
    split_on_shared_axis,
)
from cellpainting.exceptions import EvaluationError

FEATURES = ["a", "b", "c", "d"]
COMMON = np.array([1.0, 1.0, 0.0, 0.0])


def profiles() -> tuple[pd.DataFrame, pd.Series]:
    """Three compounds on one common direction; only ``own`` adds something of its own."""
    rows = {
        "plain low": 1.0 * COMMON,
        "plain high": 2.0 * COMMON,
        "other high": 3.0 * COMMON,
        "own high": 2.0 * COMMON + np.array([0.0, 0.0, 4.0, 0.0]),
    }
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=FEATURES)
    return frame, pd.Series(["plain", "plain", "other", "own"], index=frame.index)


def test_the_shared_direction_is_a_unit_vector_that_ignores_magnitude():
    frame, _ = profiles()
    axis = shared_direction(frame.loc[["plain low", "other high"]])
    assert np.linalg.norm(axis) == pytest.approx(1.0)
    assert np.allclose(axis, COMMON / np.sqrt(2))


def test_a_compound_on_the_common_axis_has_no_remainder():
    frame, compounds = profiles()
    # ``own`` is kept out of every axis, so each axis is exactly the common direction
    mask = pd.Series(compounds.ne("own").to_numpy(), index=frame.index)
    summary, residuals = split_on_shared_axis(frame, compounds, mask)
    summary = summary.set_index("condition_id")
    assert summary.loc["plain high", "shared_fraction"] == pytest.approx(1.0)
    assert summary.loc["plain high", "residual_rms"] == pytest.approx(0.0, abs=1e-12)
    assert summary.loc["own high", "shared_fraction"] == pytest.approx(8 / 24)
    assert residuals.loc["own high", "c"] == pytest.approx(4.0)
    assert list(residuals.index) == list(frame.index)


def test_the_two_parts_add_up_to_the_profile():
    frame, compounds = profiles()
    summary, _ = split_on_shared_axis(frame, compounds, pd.Series(True, index=frame.index))
    assert np.allclose(summary.shared_rms**2 + summary.residual_rms**2, summary.effect_rms**2)


def test_a_compound_never_defines_its_own_axis():
    frame, compounds = profiles()
    mask = pd.Series(compounds.eq("own").to_numpy(), index=frame.index)
    with pytest.raises(EvaluationError):  # ``own`` has nobody else to take an axis from
        split_on_shared_axis(frame, compounds, mask)


def test_opposing_profiles_have_no_shared_direction():
    frame = pd.DataFrame([[1.0, 0.0], [-1.0, 0.0]], columns=["a", "b"])
    with pytest.raises(EvaluationError):
        shared_direction(frame)


def test_group_medians_put_the_strongest_group_first():
    frame, compounds = profiles()
    _, residuals = split_on_shared_axis(frame, compounds, pd.Series(True, index=frame.index))
    table = group_medians(residuals, {"common": ["a", "b"], "own": ["c"], "absent": ["zz"]})
    assert list(table.index) == ["own", "common"]
    assert list(table.columns) == list(frame.index)
