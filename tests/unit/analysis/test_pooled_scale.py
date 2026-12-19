"""The pooled scale: an effect measure that one control well cannot move."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cellpainting.analysis.pooled_scale import (
    control_sensitivity,
    pooled_profiles,
    pooled_within_sd,
    residual_null,
)
from cellpainting.exceptions import EvaluationError
from cellpainting.profiling.effect import rms_effect

FEATURES = [f"f{index}" for index in range(20)]


def plate(shift: float = 3.0, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Four conditions of four wells: a control, two null ones and one shifted by ``shift``."""
    rng = np.random.default_rng(seed)
    values = pd.DataFrame(rng.normal(size=(16, len(FEATURES))), columns=FEATURES)
    conditions = pd.Series(np.repeat(["DMSO", "null a", "null b", "treated"], 4))
    values.loc[conditions.eq("treated").to_numpy()] += shift
    return values, conditions


def test_the_pooled_spread_ignores_differences_between_conditions():
    values, conditions = plate(shift=50.0)
    spread = pooled_within_sd(values, conditions)
    assert spread.between(0.5, 1.6).all()  # unit noise, however far the treated wells moved


def test_the_control_profile_is_zero_and_a_shift_is_recovered():
    values, conditions = plate(shift=3.0)
    profiles = pooled_profiles(values, conditions, "DMSO")
    assert list(profiles.index) == ["DMSO", "null a", "null b", "treated"]
    assert np.allclose(profiles.loc["DMSO"], 0.0)
    assert rms_effect(profiles.loc["treated"]) == pytest.approx(3.0, abs=0.6)


def test_the_residual_null_separates_a_treated_condition_from_untreated_ones():
    values, conditions = plate(shift=3.0)
    null = residual_null(values, conditions, "DMSO", draws=500, seed=1)
    threshold = np.quantile(null, 0.95)
    profiles = pooled_profiles(values, conditions, "DMSO")
    assert np.all(np.diff(null) >= 0)
    assert rms_effect(profiles.loc["treated"]) > threshold
    assert rms_effect(profiles.loc["null a"]) < threshold


def test_the_residual_null_is_reproducible():
    values, conditions = plate()
    first = residual_null(values, conditions, "DMSO", draws=100, seed=3)
    assert np.array_equal(first, residual_null(values, conditions, "DMSO", draws=100, seed=3))


def test_a_tight_control_feature_moves_the_official_scale_and_not_the_pooled_one():
    values, conditions = plate(shift=3.0)
    control = conditions.eq("DMSO").to_numpy()
    # three control wells agree almost exactly on one feature, the fourth does not
    values.loc[control, "f0"] = [0.0, 0.001, -0.001, 1.0]
    sensitivity = control_sensitivity(values, conditions, "DMSO")
    treated = sensitivity[sensitivity.condition_id == "treated"]
    assert len(sensitivity) == 4 * 3  # four left-out wells by three treated conditions
    official = treated.effect_rms.max() / treated.effect_rms.min()
    pooled = treated.effect_rms_pooled.max() / treated.effect_rms_pooled.min()
    assert official > 10 * pooled


def test_unusable_inputs_are_errors():
    values, conditions = plate()
    with pytest.raises(EvaluationError):
        pooled_profiles(values, conditions, "no such control")
    with pytest.raises(EvaluationError):
        pooled_within_sd(values, pd.Series(range(len(values))))  # no replicates at all
    with pytest.raises(EvaluationError):
        control_sensitivity(values.iloc[2:], conditions.iloc[2:], "DMSO")  # two controls left
