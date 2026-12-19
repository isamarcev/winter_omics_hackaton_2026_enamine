"""Ranking mechanism-of-action classes from declared expectations."""

from __future__ import annotations

import pandas as pd
import pytest
import yaml

from cellpainting.bonus.moa_evidence import (
    CONTRADICTS,
    SUPPORTS,
    UNAVAILABLE,
    evidence_matrix,
    load_evidence_book,
    rank_classes,
    read_observations,
)
from cellpainting.exceptions import ConfigError

BOOK = {
    "threshold": 1.0,
    "observations": [
        {"id": "nuclear_area", "label": "Nuclear area", "object": "Nuclei", "measurement": "area"},
        {"id": "rna_signal", "label": "RNA", "stain": "RNA"},
        {"id": "mito_signal", "label": "Mito", "stain": "Mito"},
    ],
    "classes": [
        {
            "id": "B",
            "label": "HDAC inhibitors",
            "examples": ["vorinostat"],
            "expects": [
                {"observation": "nuclear_area", "direction": "up", "weight": 1.0},
                {"observation": "rna_signal", "direction": "any", "weight": 0.5},
            ],
        },
        {
            "id": "E",
            "label": "Protein synthesis inhibitors",
            "expects": [{"observation": "nuclear_area", "direction": "down", "weight": 1.0}],
        },
    ],
}

PROFILE = pd.Series(
    {
        "Nuclei Area wv1": 3.0,  # clearly up
        "Cells Mean Intensity wv3": 0.1,  # RNA, unchanged
        # no Mito feature at all: unavailable, not evidence against anything
    }
)


@pytest.fixture
def book(tmp_path):
    """The evidence book, written and read back the way a run does it."""
    path = tmp_path / "classes.yaml"
    path.write_text(yaml.safe_dump(BOOK, allow_unicode=True))
    return load_evidence_book(path)


def test_observations_read_the_declared_features(book):
    observations = read_observations(PROFILE, book).set_index("observation")
    assert observations.loc["nuclear_area", "state"] == "up"
    assert observations.loc["rna_signal", "state"] == "unchanged"
    assert observations.loc["mito_signal", "state"] == UNAVAILABLE
    assert observations.loc["mito_signal", "features"] == 0


def test_an_observation_with_its_own_threshold_is_held_against_it(tmp_path):
    strict = {**BOOK, "observations": [{**BOOK["observations"][0], "threshold": 3.5}]}
    strict["classes"] = [BOOK["classes"][1]]
    path = tmp_path / "strict.yaml"
    path.write_text(yaml.safe_dump(strict, allow_unicode=True))
    seen = read_observations(PROFILE, load_evidence_book(path)).set_index("observation")
    assert seen.loc["nuclear_area", "threshold"] == 3.5
    assert seen.loc["nuclear_area", "state"] == "unchanged"  # 3.0 would be "up" at 1.0


def test_a_threshold_must_be_positive(tmp_path):
    broken = {**BOOK, "observations": [{**BOOK["observations"][0], "threshold": 0}]}
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(broken, allow_unicode=True))
    with pytest.raises(ConfigError):
        load_evidence_book(path)


def test_evidence_separates_support_from_contradiction(book):
    evidence = evidence_matrix(read_observations(PROFILE, book), book)
    verdicts = evidence.set_index(["class_id", "observation"]).verdict
    assert verdicts[("B", "nuclear_area")] == SUPPORTS
    assert verdicts[("E", "nuclear_area")] == CONTRADICTS
    assert verdicts[("B", "rna_signal")] == CONTRADICTS


def test_ranking_shows_its_working(book):
    ranking = rank_classes(evidence_matrix(read_observations(PROFILE, book), book))
    assert list(ranking.class_id) == ["B", "E"]
    assert ranking.iloc[0]["rank"] == 1
    assert ranking.set_index("class_id").loc["B", "supporting"] == 1.0
    assert ranking.set_index("class_id").loc["E", "score"] == -1.0


def test_an_expectation_must_name_a_declared_observation(tmp_path):
    broken = {
        **BOOK,
        "classes": [
            {
                "id": "Z",
                "label": "Z",
                "expects": [{"observation": "nonexistent", "direction": "up"}],
            }
        ],
    }
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(broken))
    with pytest.raises(ConfigError):
        load_evidence_book(path)


def test_the_shipped_class_file_loads():
    book = load_evidence_book("configs/moa_classes.yaml")
    assert {moa.id for moa in book.classes} == {"A", "B", "C", "D", "E"}
    assert all(moa.expects for moa in book.classes)
