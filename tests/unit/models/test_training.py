"""Supervised training: leakage discipline and model selection."""

from __future__ import annotations

import pandas as pd
import pytest

from cellpainting.config import ClassificationConfig, PreprocessingConfig
from cellpainting.exceptions import WorkflowError
from cellpainting.models.training import train

FAST = ClassificationConfig(models=["dummy", "logistic"], metrics=["macro_f1"])


def test_unknown_target_is_refused(small_table):
    with pytest.raises(WorkflowError, match="not in schema.targets"):
        train(small_table, ClassificationConfig(target="unknown"), PreprocessingConfig())


def test_holdout_rows_cannot_change_the_fitted_preprocessing(small_table):
    first = train(small_table, FAST, PreprocessingConfig(), seed=42)
    held_out = first.splits.loc[first.splits.split == "test", "sample_id"]

    corrupted = small_table.frame.copy()
    corrupted.loc[corrupted.sample_id.isin(held_out), small_table.features] = 12345.0
    second = train(small_table.replace_frame(corrupted), FAST, PreprocessingConfig(), seed=42)

    assert first.preprocessor.features == second.preprocessor.features
    pd.testing.assert_series_equal(
        first.preprocessor.normalizer.fill, second.preprocessor.normalizer.fill
    )
    pd.testing.assert_series_equal(
        first.preprocessor.normalizer.scale, second.preprocessor.normalizer.scale
    )


def test_a_model_is_selected_and_the_holdout_is_scored_once(small_table):
    result = train(small_table, FAST, PreprocessingConfig(), seed=42)
    assert result.model_name in {"dummy", "logistic"}
    assert result.verification["overlapping_groups"] == 0
    assert len(result.predictions) == (result.splits.split == "test").sum()
