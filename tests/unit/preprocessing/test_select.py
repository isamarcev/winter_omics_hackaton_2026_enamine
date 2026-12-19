"""Feature selection and the reasons features are dropped."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cellpainting.config import SchemaConfig
from cellpainting.data.mapping import build_profile_table
from cellpainting.preprocessing.select import CORRELATED, LOW_VARIANCE, MISSING, FeatureSelector


def degenerate_table():
    frame = pd.DataFrame(
        {
            "sample_id": list("abcd"),
            "Cells_a": [1.0, 2.0, 3.0, 4.0],
            "Cells_copy": [2.0, 4.0, 6.0, 8.0],
            "Cells_bad": [1.0, np.nan, np.nan, np.nan],
            "Cells_const": 0.0,
            "Cells_empty": np.nan,
        }
    )
    return build_profile_table(frame, SchemaConfig())


def test_every_removal_has_a_reason():
    selection = FeatureSelector().fit(degenerate_table())
    assert selection.kept == ["Cells_a"]
    assert selection.dropped == {
        "Cells_copy": CORRELATED,
        "Cells_bad": MISSING,
        "Cells_const": LOW_VARIANCE,
        "Cells_empty": MISSING,
    }


def test_summary_counts_reasons():
    summary = FeatureSelector().fit(degenerate_table()).summary()
    assert summary["kept"] == 1
    assert summary["dropped"][MISSING] == 2
