"""The measurable half of the plate effect: columns, not rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cellpainting.analysis.plate_position import (
    column_driven_features,
    column_effect,
    column_offsets,
    variance_share,
)
from cellpainting.exceptions import EvaluationError

CONDITIONS = 13
COLUMNS = (2, 3, 4, 5)
DRAWS = 200


def plate(shift: float, seed: int = 0) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """A plate of noise, optionally with column 5 pushed off its condition."""
    rng = np.random.default_rng(seed)
    conditions = pd.Series(np.repeat([f"c{index}" for index in range(CONDITIONS)], len(COLUMNS)))
    columns = pd.Series(np.tile(COLUMNS, CONDITIONS))
    values = pd.DataFrame(
        rng.normal(size=(len(conditions), 40)), columns=[f"f{i}" for i in range(40)]
    )
    values.loc[columns.eq(5).to_numpy()] += shift
    return values, conditions, columns


def test_offsets_are_one_row_per_column_and_near_zero_without_an_effect():
    offsets = column_offsets(*plate(shift=0.0))
    assert list(offsets.index) == list(COLUMNS)
    assert offsets.abs().to_numpy().max() < 1.0


def test_a_planted_column_effect_is_found():
    effect = column_effect(*plate(shift=1.5), draws=DRAWS).set_index("column")
    assert bool(effect.loc[5, "stands_out"])
    assert effect.loc[5, "offset_rms"] > effect.loc[2, "offset_rms"]
    assert effect.loc[5, "p_value"] < 0.05


def test_pure_noise_does_not_look_like_a_plate_effect():
    effect = column_effect(*plate(shift=0.0), draws=DRAWS)
    assert not effect.stands_out.any()
    assert effect.wells.eq(CONDITIONS).all()


def test_variance_share_grows_with_the_planted_effect():
    assert variance_share(*plate(shift=0.0)) < variance_share(*plate(shift=1.5))
    assert 0.0 <= variance_share(*plate(shift=0.0)) <= 1.0


def test_column_driven_features_are_ranked():
    values, conditions, columns = plate(shift=0.0)
    values.loc[columns.eq(5).to_numpy(), "f7"] += 5.0
    ranked = column_driven_features(column_offsets(values, conditions, columns), count=3)
    assert ranked.feature.iloc[0] == "f7"
    assert len(ranked) == 3
    assert ranked.column_range.is_monotonic_decreasing


def test_misaligned_input_is_refused():
    values, conditions, columns = plate(shift=0.0)
    with pytest.raises(EvaluationError):
        column_offsets(values, conditions.head(3), columns)


def test_the_permutation_null_needs_draws():
    with pytest.raises(EvaluationError):
        column_effect(*plate(shift=0.0), draws=0)
