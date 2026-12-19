"""Two-dimensional maps: shape, determinism and the small-plate guard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cellpainting.analysis.embedding import METHODS, embed
from cellpainting.exceptions import EvaluationError


@pytest.fixture
def wells() -> pd.DataFrame:
    """Twenty wells in two well-separated groups."""
    generator = np.random.default_rng(0)
    values = generator.normal(size=(20, 12))
    values[:10] += 6.0
    return pd.DataFrame(values, index=[f"w{index}" for index in range(20)])


@pytest.mark.parametrize("method", METHODS)
def test_every_method_gives_two_aligned_columns(wells, method):
    coordinates = embed(wells, method, seed=1, neighbours=5)
    assert coordinates.shape == (20, 2)
    assert list(coordinates.index) == list(wells.index)
    assert np.isfinite(coordinates.to_numpy()).all()


def test_pca_reports_explained_variance_and_separates_the_groups(wells):
    coordinates = embed(wells, "pca")
    assert coordinates.attrs["explained"][0] > 0.5
    first = coordinates.iloc[:, 0]
    assert (first[:10] > 0).all() != (first[10:] > 0).all()


def test_the_same_seed_gives_the_same_map(wells):
    pd.testing.assert_frame_equal(embed(wells, "tsne", seed=3), embed(wells, "tsne", seed=3))


def test_a_neighbourhood_larger_than_the_plate_is_capped(wells):
    assert embed(wells.iloc[:6], "tsne", neighbours=50).shape == (6, 2)


def test_misuse_is_reported(wells):
    with pytest.raises(EvaluationError, match="one of"):
        embed(wells, "isomap")
    with pytest.raises(EvaluationError, match="at least four"):
        embed(wells.iloc[:3], "pca")
