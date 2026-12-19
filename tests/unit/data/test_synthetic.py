"""The offline fixture generator."""

from __future__ import annotations

import pandas as pd
import pytest

from cellpainting.data.synthetic import generate_synthetic, write_fixture
from cellpainting.exceptions import DataContractError

WELLS_PER_PLATE = 384


def test_generation_is_deterministic(small_frame):
    pd.testing.assert_frame_equal(small_frame, generate_synthetic(**{
        "compounds": 30, "classes": 2, "batches": 2, "repeats": 2, "controls": 8, "features": 12
    }))


def test_controls_are_present_in_every_batch(small_frame):
    controls = small_frame[small_frame.control_type == "negative"]
    assert (controls.groupby("batch_id").size() == 8).all()


def test_plates_never_overflow():
    frame = generate_synthetic(compounds=383, classes=2, repeats=2, batches=1, controls=3, features=5)
    assert frame.groupby("plate_id").size().max() <= WELLS_PER_PLATE


def test_fixture_is_never_overwritten(tmp_path, small_frame):
    path = tmp_path / "fixture.parquet"
    write_fixture(path, {"seed": 1, "compounds": 10, "classes": 2, "features": 6})
    assert path.with_suffix(".generator.json").is_file()
    with pytest.raises(DataContractError, match="already exists"):
        write_fixture(path, {"seed": 1})
