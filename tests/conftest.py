"""Fixtures shared by the test suite."""

from __future__ import annotations

import pandas as pd
import pytest

from cellpainting.config import SchemaConfig
from cellpainting.contracts import ProfileTable
from cellpainting.data.mapping import build_profile_table
from cellpainting.data.synthetic import generate_synthetic

SMALL = {"compounds": 30, "classes": 2, "batches": 2, "repeats": 2, "controls": 8, "features": 12}


@pytest.fixture
def small_frame() -> pd.DataFrame:
    """A deterministic synthetic dataset small enough for fast tests."""
    return generate_synthetic(**SMALL)


@pytest.fixture
def small_table(small_frame: pd.DataFrame) -> ProfileTable:
    """The same dataset as a validated profile table."""
    return build_profile_table(small_frame, SchemaConfig())
