"""Observation thresholds measured on the control wells."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cellpainting.bonus.moa_evidence import EvidenceBook, Observation, read_observations
from cellpainting.bonus.noise import observation_noise
from cellpainting.exceptions import EvaluationError

BOOK = EvidenceBook(
    threshold=1.0,
    observations=[
        Observation("nuclear_area", "Nuclear area", object="Nuclei", measurement="area"),
        Observation("mito_signal", "Mito", stain="Mito"),
        Observation("rna_signal", "RNA", stain="RNA"),
    ],
    classes=[],
)


def _controls(wells: int = 11, seed: int = 3) -> pd.DataFrame:
    """Control wells with one nuclear feature and three mitochondrial ones; no RNA."""
    generator = np.random.default_rng(seed)
    names = ["Nuclei Area wv1", "Cells Intensity wv5", "Cells Max Intensity wv5", "Cells Area wv5"]
    return pd.DataFrame(100 + generator.normal(size=(wells, len(names))), columns=names)


def test_every_measurable_observation_gets_its_own_threshold():
    noise = observation_noise(_controls(), BOOK, replicates=3).set_index("observation")
    assert list(noise.index) == ["nuclear_area", "mito_signal"]  # no RNA feature, no row
    assert noise.control_conditions.eq(165).all()  # every trio of eleven wells
    # a median over three features is steadier than a single feature
    assert (
        noise.loc["mito_signal", "noise_threshold"] < noise.loc["nuclear_area", "noise_threshold"]
    )


def test_the_threshold_is_the_requested_quantile_of_control_only_conditions():
    strict = observation_noise(_controls(), BOOK, replicates=3, alpha=0.05)
    loose = observation_noise(_controls(), BOOK, replicates=3, alpha=0.5)
    assert (strict.noise_threshold > loose.noise_threshold).all()


def test_too_few_controls_is_an_error_not_a_guess():
    with pytest.raises(EvaluationError):
        observation_noise(_controls(wells=4), BOOK, replicates=3)


def test_a_measured_threshold_replaces_the_fixed_one_per_observation():
    profile = pd.Series({"Nuclei Area wv1": 1.5, "Cells Intensity wv5": 1.5})
    fixed = read_observations(profile, BOOK).set_index("observation")
    assert fixed.loc["nuclear_area", "state"] == "up"
    measured = read_observations(profile, BOOK, {"nuclear_area": 2.0}).set_index("observation")
    assert measured.loc["nuclear_area", "state"] == "unchanged"
    assert measured.loc["nuclear_area", "threshold"] == 2.0
    # an observation without a measured threshold keeps the book's value
    assert measured.loc["mito_signal", "threshold"] == 1.0
    assert measured.loc["mito_signal", "state"] == "up"
