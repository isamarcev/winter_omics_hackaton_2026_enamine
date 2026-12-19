"""Question 4 on wells: pair kinds, the permutation null and the two holdouts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cellpainting.analysis.separability import (
    LEAVE_CONDITION,
    LEAVE_WELL,
    OTHER_COMPOUND,
    SAME_COMPOUND,
    SAME_CONDITION,
    classify_wells,
    confusion,
    pair_summary,
    pair_table,
    separability_summary,
    separation_auc,
    separation_null,
    well_similarity,
)
from cellpainting.exceptions import EvaluationError

FEATURES = 30
REPLICATES = 3


def plate(signal: float, seed: int = 0) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Four compounds by three doses by three wells; ``signal`` scales the phenotype."""
    generator = np.random.default_rng(seed)
    directions = generator.normal(size=(4, FEATURES))
    rows, compounds, conditions = [], [], []
    for index, compound in enumerate(("A", "B", "C", "D")):
        for dose, strength in (("EC20", 1.0), ("EC50", 1.5), ("EC90", 2.0)):
            for _ in range(REPLICATES):
                rows.append(signal * strength * directions[index] + generator.normal(size=FEATURES))
                compounds.append(compound)
                conditions.append(f"{compound} {dose}")
    return pd.DataFrame(rows), pd.Series(compounds), pd.Series(conditions)


def test_every_pair_is_counted_once_and_labelled():
    wells, compounds, conditions = plate(signal=3.0)
    pairs = pair_table(well_similarity(wells), compounds, conditions)
    assert len(pairs) == 36 * 35 // 2
    counts = pairs.kind.value_counts()
    assert counts[SAME_CONDITION] == 12 * 3
    assert counts[SAME_COMPOUND] == 4 * 3 * 9
    assert counts[OTHER_COMPOUND] == 6 * 81


def test_distinct_compounds_separate_and_beat_the_null():
    wells, compounds, conditions = plate(signal=3.0)
    similarity = well_similarity(wells)
    pairs = pair_table(similarity, compounds, conditions)
    null = separation_null(similarity, compounds, conditions, draws=200, seed=1)
    assert separation_auc(pairs) > 0.95
    assert separation_auc(pairs) > np.quantile(null, 0.95)
    assert (pair_summary(pairs).margin > 0.3).all()


def test_without_a_phenotype_the_compounds_do_not_separate():
    wells, compounds, conditions = plate(signal=0.0)
    similarity = well_similarity(wells)
    pairs = pair_table(similarity, compounds, conditions)
    null = separation_null(similarity, compounds, conditions, draws=200, seed=1)
    predictions = {
        scheme: classify_wells(wells, compounds, conditions, scheme)
        for scheme in (LEAVE_CONDITION, LEAVE_WELL)
    }
    summary = separability_summary(pairs, null, predictions, alpha=0.05).iloc[0]
    assert 0.3 < summary.auc_cross_dose < 0.7
    assert not summary.separable
    assert summary.accuracy_chance == pytest.approx(1 / 4)


def test_a_well_is_recognized_from_the_other_doses_of_its_compound():
    wells, compounds, conditions = plate(signal=3.0)
    predictions = classify_wells(wells, compounds, conditions, LEAVE_CONDITION)
    assert predictions.correct.all()
    table = confusion(predictions)
    assert np.trace(table.to_numpy()) == len(wells)
    assert list(table.index) == list(table.columns) == ["A", "B", "C", "D"]


def test_a_row_effect_fools_the_easy_holdout_but_not_the_strict_one():
    # why: no compound signal at all, only an offset shared by the wells of a
    # condition — which is what four replicates in one plate row look like.
    generator = np.random.default_rng(3)
    wells, compounds, conditions = plate(signal=0.0)
    offsets = {name: generator.normal(scale=3.0, size=FEATURES) for name in conditions.unique()}
    shifted = wells + np.vstack([offsets[name] for name in conditions])
    easy = classify_wells(shifted, compounds, conditions, LEAVE_WELL).correct.mean()
    strict = classify_wells(shifted, compounds, conditions, LEAVE_CONDITION).correct.mean()
    assert easy > 0.75
    assert strict < 0.5


def test_euclidean_distance_is_turned_into_a_similarity():
    wells, _, _ = plate(signal=3.0)
    similarity = well_similarity(wells, "euclidean")
    assert (np.diag(similarity) == 0).all()
    assert (similarity.to_numpy() <= 0).all()


def test_misuse_is_reported():
    wells, compounds, conditions = plate(signal=1.0)
    similarity = well_similarity(wells)
    with pytest.raises(EvaluationError, match="align"):
        pair_table(similarity, compounds.iloc[:-1], conditions)
    with pytest.raises(EvaluationError, match="scheme"):
        classify_wells(wells, compounds, conditions, "holdout")
    single_dose = conditions.str.replace(" EC20| EC50| EC90", "", regex=True)
    with pytest.raises(EvaluationError, match="no other wells"):
        classify_wells(wells, compounds, single_dose, LEAVE_CONDITION)
    with pytest.raises(EvaluationError, match="No pairs"):
        separation_auc(pair_table(similarity, compounds, single_dose), SAME_COMPOUND)
