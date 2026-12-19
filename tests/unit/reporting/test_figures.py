"""Task figures: they are written, named and ordered as the report expects."""

from __future__ import annotations

import pandas as pd
import pytest

from cellpainting.exceptions import EvaluationError
from cellpainting.reporting.artifacts import RunDir
from cellpainting.reporting.figures import (
    channel_heatmap,
    dose_response_figure,
    embedding_figure,
    pair_similarity_figure,
    profile_heatmap,
    similarity_clustermap,
)

GROUPS = {"Mito": ["m1", "m2"], "DNA": ["d1"]}


@pytest.fixture
def profiles() -> pd.DataFrame:
    """Three conditions by three features from two channels."""
    return pd.DataFrame(
        {"d1": [0.0, 2.0, -3.0], "m1": [0.1, 1.0, 4.0], "m2": [0.0, -1.0, 2.0]},
        index=["DMSO", "X EC20", "X EC90"],
    )


@pytest.fixture
def run(tmp_path) -> RunDir:
    """A throwaway run directory."""
    return RunDir.create(tmp_path, "test", "fixture")


def test_profile_heatmap_is_written(profiles, run):
    written = profile_heatmap(profiles, GROUPS, run, "fixture")
    assert len(written) == 1
    assert written[0].name == "morphological-profiles.png"
    assert written[0].stat().st_size > 0


def test_a_feature_outside_the_groups_is_left_out(profiles, run):
    written = profile_heatmap(profiles, {"DNA": ["d1"]}, run, "fixture")
    assert len(written) == 1


def test_nothing_to_draw_writes_nothing(profiles, run):
    assert profile_heatmap(profiles, {"DNA": ["absent"]}, run, "fixture") == []
    assert channel_heatmap(pd.DataFrame(), run, "fixture") == []


def test_channel_heatmap_is_written(run):
    effects = pd.DataFrame({"Mito": [0.2, 3.0], "DNA": [0.1, 5.0]}, index=["DMSO", "X EC90"])
    written = channel_heatmap(effects, run, "fixture")
    assert len(written) == 1
    assert written[0].name == "channel-effect.png"


def test_dose_response_is_written(run):
    written = dose_response_figure(
        pd.Series([1.0, 2.0, 5.0]),
        pd.Series(["X", "X", "X"]),
        pd.Series(["EC20", "EC50", "EC90"]),
        run,
        "fixture",
    )
    assert len(written) == 1
    assert written[0].name == "dose-response.png"


def test_misaligned_dose_input_is_refused(run):
    with pytest.raises(EvaluationError):
        dose_response_figure(
            pd.Series([1.0]), pd.Series(["X", "Y"]), pd.Series(["EC20", "EC50"]), run, "fixture"
        )


def test_clustered_similarity_is_written_for_each_metric(run):
    names = ["DMSO", "X EC20", "X EC90", "Y EC90"]
    matrix = pd.DataFrame(
        [[1.0, 0.1, 0.0, -0.2], [0.1, 1.0, 0.8, 0.1], [0.0, 0.8, 1.0, 0.2], [-0.2, 0.1, 0.2, 1.0]],
        index=names,
        columns=names,
    )
    assert (
        similarity_clustermap(matrix, run, "fixture")[0].name == "similarity-pearson-clustered.png"
    )
    assert similarity_clustermap(1 - matrix, run, "fixture", "euclidean")[0].stat().st_size > 0
    assert similarity_clustermap(matrix.iloc[:2, :2], run, "fixture") == []


def test_embedding_figure_marks_compound_and_dose(run):
    coordinates = pd.DataFrame({"PC1": [0.0, 1.0, 2.0, 3.0], "PC2": [0.0, 1.0, 0.0, 1.0]})
    coordinates.attrs["explained"] = [0.6, 0.2]
    compounds = pd.Series(["DMSO", "X", "X", "Y"])
    doses = pd.Series(["control", "EC20", "EC90", "EC50"])
    written = embedding_figure(coordinates, compounds, doses, run, "fixture", "wells pca")
    assert written[0].name == "wells-pca.png"
    with pytest.raises(EvaluationError):
        embedding_figure(coordinates, compounds.iloc[:2], doses, run, "fixture", "wells pca")


def test_pair_similarity_figure_needs_pairs(run):
    pairs = pd.DataFrame(
        {
            "similarity": [0.9, 0.8, 0.6, 0.1, 0.0],
            "kind": ["same condition"] * 2 + ["same compound, other dose"] + ["other compound"] * 2,
        }
    )
    assert pair_similarity_figure(pairs, run, "fixture")[0].stat().st_size > 0
    assert pair_similarity_figure(pairs.assign(kind="unrelated"), run, "fixture") == []
