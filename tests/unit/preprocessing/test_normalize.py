"""Normalization strategies and their fitted state."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cellpainting.config import NormalizationConfig, SchemaConfig
from cellpainting.data.mapping import build_profile_table
from cellpainting.exceptions import PreprocessingError
from cellpainting.preprocessing.normalize import Normalizer

FEATURES = ["Cells_x"]


def plate_table(values: list[float], plate: str = "p"):
    frame = pd.DataFrame(
        {
            "sample_id": list("abcd"),
            "plate_id": plate,
            "control_type": ["negative"] * 3 + ["treatment"],
            "Cells_x": values,
        }
    )
    return build_profile_table(frame, SchemaConfig())


def test_control_mad_centres_on_the_plate_controls():
    table = plate_table([1.0, 2.0, 3.0, 8.0])
    normalizer = Normalizer(NormalizationConfig(strategy="control_mad")).fit(table, FEATURES)
    assert normalizer.apply(table).Cells_x.tolist() == [-1.0, 0.0, 1.0, 6.0]


def test_unseen_plate_is_refused():
    fitted = Normalizer(NormalizationConfig(strategy="control_mad")).fit(
        plate_table([1.0, 2.0, 3.0, 8.0]), FEATURES
    )
    with pytest.raises(PreprocessingError, match="No control statistics"):
        fitted.apply(plate_table([1.0, 2.0, 3.0, 8.0], plate="q"))


def test_zero_mad_and_too_few_controls_are_refused():
    with pytest.raises(PreprocessingError, match="zero control MAD"):
        Normalizer(NormalizationConfig(strategy="control_mad")).fit(
            plate_table([2.0, 2.0, 2.0, 8.0]), FEATURES
        )
    with pytest.raises(PreprocessingError, match="fewer than"):
        Normalizer(NormalizationConfig(strategy="control_mad", min_controls=5)).fit(
            plate_table([1.0, 2.0, 3.0, 8.0]), FEATURES
        )


def test_missing_values_are_filled_with_reference_medians():
    table = plate_table([1.0, 2.0, 3.0, 8.0])
    fitted = Normalizer().fit(table, FEATURES)
    expected = (fitted.fill["Cells_x"] - fitted.center["Cells_x"]) / fitted.scale["Cells_x"]

    filled = fitted.apply(plate_table([np.nan] * 4))

    assert filled.Cells_x.tolist() == pytest.approx([expected] * 4)


def test_level_mismatch_is_refused(small_table):
    fitted = Normalizer().fit(small_table, small_table.features)
    cells = small_table.replace_frame(small_table.frame, level="cell")
    with pytest.raises(PreprocessingError, match="fitted on well"):
        fitted.apply(cells)
