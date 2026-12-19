"""Aggregation from cells to wells, and wells to consensus."""

from __future__ import annotations

import pandas as pd
import pytest

from cellpainting.config import SchemaConfig
from cellpainting.data.mapping import build_profile_table
from cellpainting.exceptions import PreprocessingError
from cellpainting.preprocessing.aggregate import aggregate_to_wells


def cell_table(condition: list[str]):
    frame = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "plate_id": "p",
            "well_id": "01",
            "condition_id": condition,
            "Cells_x": [1.0, 3.0],
        }
    )
    return build_profile_table(frame, SchemaConfig(level="cell"))


def test_cells_collapse_to_one_well_with_a_count():
    well = aggregate_to_wells(cell_table(["c", "c"])).frame.iloc[0]
    assert well.Cells_x == 2.0
    assert well.cell_count == 2


def test_disagreeing_metadata_inside_a_well_is_an_error():
    with pytest.raises(PreprocessingError, match="disagrees"):
        aggregate_to_wells(cell_table(["c", "d"]))


def test_well_level_input_passes_through(small_table):
    assert aggregate_to_wells(small_table) is small_table


def test_pycytominer_backend_matches_the_local_one():
    pytest.importorskip("pycytominer")
    frame = pd.DataFrame(
        {
            "sample_id": list("abcd"),
            "plate_id": ["b", "a", "b", "a"],
            "well_id": "01",
            "Cells_x": [1.0, 4.0, 5.0, 8.0],
        }
    )
    table = build_profile_table(frame, SchemaConfig(level="cell"))
    pd.testing.assert_frame_equal(
        aggregate_to_wells(table).frame,
        aggregate_to_wells(table, backend="pycytominer").frame,
    )
