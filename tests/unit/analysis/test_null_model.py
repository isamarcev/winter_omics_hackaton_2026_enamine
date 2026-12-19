"""The control null: the yardstick an effect strength is read against."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cellpainting.analysis.null_model import (
    bootstrap_null,
    effect_significance,
    empirical_p_value,
    reproducibility_null,
)
from cellpainting.exceptions import EvaluationError


@pytest.fixture
def controls() -> pd.DataFrame:
    """Four control wells of pure noise, as DMSO is after z-scoring."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(4, 30)), columns=[f"f{i}" for i in range(30)])


def test_the_null_is_one_effect_per_draw_and_reproducible(controls):
    null = bootstrap_null(controls, replicates=4, draws=200, seed=1)
    again = bootstrap_null(controls, replicates=4, draws=200, seed=1)
    assert null.shape == (200,)
    assert np.array_equal(null, again)
    assert np.all(np.diff(null) >= 0)  # sorted, so quantiles are cheap
    assert np.all(null > 0)


def test_fewer_replicates_make_a_noisier_null(controls):
    few = bootstrap_null(controls, replicates=2, draws=500, seed=1)
    many = bootstrap_null(controls, replicates=8, draws=500, seed=1)
    assert np.median(few) > np.median(many)


def test_an_empty_control_set_is_an_error():
    with pytest.raises(EvaluationError):
        bootstrap_null(pd.DataFrame(), replicates=4)


def test_a_p_value_is_never_exactly_zero():
    null = np.arange(100, dtype=float)
    assert empirical_p_value(1000.0, null) == pytest.approx(1 / 101)
    assert empirical_p_value(-1.0, null) == 1.0
    assert 0.0 < empirical_p_value(50.0, null) < 1.0


def test_significance_separates_signal_from_noise(controls):
    null = bootstrap_null(controls, replicates=4, draws=500, seed=1)
    effects = pd.Series({"DMSO-like": float(np.median(null)), "strong": 50.0})
    table = effect_significance(effects, null, alpha=0.05).set_index("condition_id")
    assert not bool(table.loc["DMSO-like", "above_noise"])
    assert bool(table.loc["strong", "above_noise"])
    assert table.loc["strong", "p_value"] < 0.05
    assert table.null_threshold.nunique() == 1


def test_alpha_must_be_a_probability(controls):
    null = bootstrap_null(controls, replicates=4, draws=50, seed=1)
    with pytest.raises(EvaluationError):
        effect_significance(pd.Series({"a": 1.0}), null, alpha=1.5)


def test_reproducibility_null_describes_agreement_between_control_wells(controls):
    agreement = reproducibility_null(controls)
    assert agreement["pairs"] == 6  # four wells make six pairs
    assert -1.0 <= agreement["median"] <= agreement["max"] <= 1.0


def test_one_control_well_cannot_describe_agreement(controls):
    with pytest.raises(EvaluationError):
        reproducibility_null(controls.head(1))
