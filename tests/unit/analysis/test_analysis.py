"""Similarity, dose response and the density sensitivity check."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cellpainting.analysis.density import (
    compare_rankings,
    count_dependence,
    density_independent_features,
    within_condition_dependence,
)
from cellpainting.analysis.dose_response import (
    direction_consistency,
    dose_response,
    sort_doses,
)
from cellpainting.analysis.similarity import (
    nearest_conditions,
    similarity_matrix,
    top_features,
)
from cellpainting.exceptions import EvaluationError


@pytest.fixture
def profiles() -> pd.DataFrame:
    """Three profiles: two parallel, one pointing the other way."""
    return pd.DataFrame(
        {"a": [1.0, 2.0, -1.0], "b": [2.0, 4.0, -2.0], "c": [0.5, 1.0, 3.0]},
        index=["X low", "X high", "Y"],
    )


def test_cosine_sees_the_dose_series_as_one_direction(profiles):
    matrix = similarity_matrix(profiles, "cosine")
    assert matrix.loc["X low", "X high"] == pytest.approx(1.0)
    assert matrix.loc["X low", "Y"] < 0.5


def test_euclidean_separates_what_cosine_calls_identical(profiles):
    matrix = similarity_matrix(profiles, "euclidean")
    assert matrix.loc["X low", "X high"] > 0
    assert np.allclose(np.diag(matrix), 0.0)


def test_unknown_metric_is_refused(profiles):
    with pytest.raises(EvaluationError):
        similarity_matrix(profiles, "manhattan")


def test_nearest_condition_excludes_itself(profiles):
    nearest = nearest_conditions(similarity_matrix(profiles, "cosine"), k=1)
    assert len(nearest) == 3
    assert nearest.loc[nearest.condition_id.eq("X low"), "neighbour"].item() == "X high"
    assert (nearest.condition_id != nearest.neighbour).all()


def test_top_features_keep_the_direction(profiles):
    top = top_features(profiles, count=2)
    strongest = top.loc[top.condition_id.eq("Y")].iloc[0]
    assert strongest.feature == "c"
    assert strongest.direction == "up"
    assert top.loc[top.condition_id.eq("X low")].iloc[0].feature == "b"


def test_doses_sort_by_strength_not_alphabet():
    assert sort_doses(["EC90", "EC20", "EC50"]) == ["EC20", "EC50", "EC90"]
    assert sort_doses(["EC50", "weird"]) == ["EC50", "weird"]


def test_dose_response_flags_a_non_monotonic_series():
    effects = pd.Series([1.0, 3.0, 5.0, 2.0, 1.0, 4.0])
    compounds = pd.Series(["A", "A", "A", "B", "B", "B"])
    doses = pd.Series(["EC20", "EC50", "EC90"] * 2)
    table = dose_response(effects, compounds, doses).set_index("compound_id")
    assert bool(table.loc["A", "monotonic"]) is True
    assert bool(table.loc["B", "monotonic"]) is False
    assert table.loc["A", "span"] == pytest.approx(4.0)
    assert table.loc["B", "effect_EC50"] == 1.0


def test_direction_consistency_compares_consecutive_doses():
    profiles = pd.DataFrame(
        [[1.0, 1.0], [2.0, 2.0], [1.0, -1.0]],
        index=["A EC20", "A EC50", "A EC90"],
        columns=["f1", "f2"],
    )
    pairs = direction_consistency(
        profiles, pd.Series(["A"] * 3), pd.Series(["EC20", "EC50", "EC90"])
    ).set_index("to_dose")
    assert pairs.loc["EC50", "cosine"] == pytest.approx(1.0)
    assert pairs.loc["EC90", "cosine"] == pytest.approx(0.0, abs=1e-9)


def test_count_dependence_ranks_the_density_driven_feature_first():
    processed = pd.DataFrame({"density": [1.0, 2.0, 3.0, 4.0], "shape": [1.0, -1.0, 1.0, -1.0]})
    counts = pd.Series([100.0, 200.0, 300.0, 400.0])
    dependence = count_dependence(processed, counts)
    assert dependence.feature.iloc[0] == "density"
    assert dependence.abs_correlation.iloc[0] == pytest.approx(1.0)


def _plate_with_a_treatment_effect() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Two conditions of six wells: the treatment halves the count and shifts both features."""
    conditions = pd.Series(["control"] * 6 + ["treated"] * 6)
    wobble = np.array([-0.3, -0.2, -0.1, 0.1, 0.2, 0.3])
    counts = pd.Series(np.concatenate([1000 * np.exp(wobble), 500 * np.exp(wobble)]))
    scatter = np.array([0.02, -0.03, 0.01, -0.01, 0.03, -0.02])
    processed = pd.DataFrame(
        {
            # follows the count well by well, inside each condition
            "density": np.concatenate([wobble, wobble]) + np.tile(scatter, 2),
            # changed by the treatment only: unrelated to the count inside a condition
            "treatment": np.concatenate([scatter, 5 + scatter[::-1]]),
        }
    )
    return processed, counts, conditions


def test_the_within_condition_test_separates_density_from_treatment():
    processed, counts, conditions = _plate_with_a_treatment_effect()
    # across wells the treated feature correlates with the count more than the dense one
    across = count_dependence(processed, counts, "pearson").set_index("feature").abs_correlation
    assert across["treatment"] > 0.8 > across["density"]
    within = within_condition_dependence(processed, counts, conditions)
    assert density_independent_features(within, alpha=0.01) == ["treatment"]
    by_feature = within.set_index("feature")
    assert by_feature.loc["density", "within_condition_r"] > 0.9


def test_everything_density_driven_is_an_error_not_an_empty_profile():
    processed, counts, conditions = _plate_with_a_treatment_effect()
    within = within_condition_dependence(processed[["density"]], counts, conditions)
    with pytest.raises(EvaluationError):
        density_independent_features(within, alpha=0.01)


def test_the_within_condition_test_needs_replicates():
    with pytest.raises(EvaluationError):
        within_condition_dependence(
            pd.DataFrame({"f": [1.0, 2.0]}), pd.Series([10.0, 20.0]), pd.Series(["a", "b"])
        )


def test_rank_shift_is_reported_in_both_directions():
    full = pd.Series({"A": 3.0, "B": 2.0, "C": 1.0})
    reduced = pd.Series({"A": 1.0, "B": 3.0, "C": 2.0})
    comparison = compare_rankings(full, reduced).set_index("condition_id")
    assert comparison.loc["A", "rank_shift"] == 2
    assert comparison.loc["B", "rank_shift"] == -1
