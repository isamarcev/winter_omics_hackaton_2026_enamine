"""The main comparison and the bonus, end to end on the fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from cellpainting.bonus.moa_evidence import load_evidence_book
from cellpainting.config import Config
from cellpainting.data.synthetic_enamine import generate_enamine
from cellpainting.workflows.runner import execute

#: A small null keeps the suite fast; runs use the 2000 draws of the default.
FAST_NULL = {"null_draws": 200, "embeddings": ["pca", "tsne"]}


def workspace(tmp_path: Path, task: str, plate: str, seed: int, **sections) -> Config:
    """A config for one task on a freshly generated Enamine-shaped fixture."""
    source = tmp_path / f"{plate}.parquet"
    generate_enamine(seed=seed, plate=plate).to_parquet(source, index=False)
    settings = {
        "task": task,
        "source": f"enamine-{plate}",
        "input": str(source),
        "output": str(tmp_path / "runs"),
        "schema": {
            "level": "well",
            "prefixes": ["Nuclei ", "Cells ", "Organelles "],
            "metadata": ["row", "column"],
            "targets": [],
        },
        **sections,
    }
    path = tmp_path / f"{task}.yaml"
    path.write_text(yaml.safe_dump(settings))
    return Config.from_yaml(path)


@pytest.fixture
def comparison(tmp_path: Path) -> Path:
    """One finished comparison run on the 4T1 fixture."""
    return execute(workspace(tmp_path, "compare", "main", seed=7, analysis=FAST_NULL))


def test_every_question_leaves_an_artifact(comparison):
    for name in (
        "effect-measures.csv",
        "group-effects.csv",
        "top-features.csv",
        "similarity-pearson.csv",
        "similarity-cosine.csv",
        "nearest-conditions.csv",
        "dose-response.csv",
        "dose-direction.csv",
        "count-dependence.csv",
        "density-sensitivity.csv",
        "effect-significance.csv",
        "column-effect.csv",
        "column-driven-features.csv",
        "separability.csv",
        "separability-pairs.csv",
        "separability-confusion-leave_one_condition_out.csv",
        "separability-confusion-leave_one_well_out.csv",
        "embedding-pca.csv",
        "embedding-tsne.csv",
    ):
        assert (comparison / "tables" / name).is_file(), name


def test_the_declared_deviations_sit_next_to_the_official_numbers(comparison):
    measures = pd.read_csv(comparison / "tables" / "effect-measures.csv").set_index("condition_id")
    assert {"effect_rms", "effect_rms_pooled"} <= set(measures.columns)
    assert measures.loc["DMSO", "effect_rms_pooled"] == 0.0
    significance = pd.read_csv(comparison / "tables" / "effect-significance-pooled.csv")
    assert bool(significance.set_index("condition_id").loc["Cmpd 1 EC90", "above_noise"])
    sensitivity = pd.read_csv(comparison / "tables" / "control-sensitivity.csv")
    assert len(sensitivity) == 4 * 12  # four left-out control wells by twelve treated conditions
    assert len(pd.read_csv(comparison / "tables" / "dose-response-pooled.csv")) == 4


def test_the_shared_axis_splits_every_treated_condition(comparison):
    summary = pd.read_csv(comparison / "tables" / "shared-axis.csv")
    assert len(summary) == 12
    assert summary.shared_fraction.between(0, 1).all()
    # only conditions that clear the pooled noise threshold may define an axis
    clear = pd.read_csv(comparison / "tables" / "effect-significance-pooled.csv").set_index(
        "condition_id"
    )
    assert (summary.defines_axis == clear.above_noise.loc[summary.condition_id].to_numpy()).all()
    assert summary.defines_axis.any()
    for name in (
        "shared-axis-residuals.csv",
        "shared-axis-residual-groups.csv",
        "shared-axis-residual-direction.csv",
    ):
        assert (comparison / "tables" / name).is_file(), name
    assert (comparison / "figures" / "shared-axis.png").is_file()


def test_the_task_figures_are_in_the_run(comparison):
    for name in (
        "morphological-profiles.png",
        "channel-effect.png",
        "dose-response.png",
        "similarity-pearson-clustered.png",
        "well-pair-similarity.png",
        "wells-pca.png",
        "wells-tsne.png",
    ):
        assert (comparison / "figures" / name).is_file(), name
    assert "morphological profiles" in (comparison / "report.html").read_text()


def test_the_fixture_compounds_are_told_apart_per_well(comparison):
    summary = pd.read_csv(comparison / "tables" / "separability.csv").iloc[0]
    assert summary.auc_cross_dose > summary.null_auc_threshold
    assert summary.accuracy_leave_one_condition_out > summary.accuracy_chance
    confusion = pd.read_csv(
        comparison / "tables" / "separability-confusion-leave_one_condition_out.csv"
    )
    assert confusion.drop(columns="compound_id").to_numpy().sum() == 48


def test_each_dose_series_is_reported_for_every_compound(comparison):
    doses = pd.read_csv(comparison / "tables" / "dose-response.csv")
    directions = pd.read_csv(comparison / "tables" / "dose-direction.csv")
    assert len(doses) == 4
    assert set(doses.doses) == {3}
    assert len(directions) == 8  # two consecutive pairs per compound


def test_the_similarity_matrix_is_square_and_self_similar(comparison):
    matrix = pd.read_csv(comparison / "tables" / "similarity-pearson.csv", index_col="condition_id")
    assert matrix.shape == (13, 13)
    assert all(matrix.loc[name, name] == pytest.approx(1.0) for name in matrix.index)


def test_the_control_null_rejects_the_control_itself(comparison):
    significance = pd.read_csv(comparison / "tables" / "effect-significance.csv").set_index(
        "condition_id"
    )
    assert not bool(significance.loc["DMSO", "above_noise"])
    assert bool(significance.loc["Cmpd 1 EC90", "above_noise"])
    assert significance.null_threshold.nunique() == 1
    assert (significance.p_value > 0).all()


def test_the_column_effect_is_estimated_for_every_column(comparison):
    effect = pd.read_csv(comparison / "tables" / "column-effect.csv")
    assert list(effect.column) == [2, 3, 4, 5]
    assert effect.wells.eq(13).all()  # every condition has a well in every column
    assert (comparison / "figures" / "plate-column-effect.png").is_file()


def test_a_planted_column_gradient_is_detected(tmp_path):
    config = workspace(tmp_path, "compare", "main", seed=5, analysis=FAST_NULL)
    source = Path(str(config.input))
    generate_enamine(seed=5, plate="main", column_gradient=1.5).to_parquet(source, index=False)
    effect = pd.read_csv(execute(config) / "tables" / "column-effect.csv")
    assert effect.stands_out.any()


def test_the_density_check_compares_two_rankings(comparison):
    sensitivity = pd.read_csv(comparison / "tables" / "density-sensitivity.csv")
    assert len(sensitivity) == 13
    assert set(sensitivity.columns) >= {"effect_full", "effect_density_independent", "rank_shift"}
    dependence = pd.read_csv(comparison / "tables" / "count-dependence.csv")
    assert {"correlation", "within_condition_r", "within_condition_p"} <= set(dependence.columns)


def test_the_bonus_ranks_every_class_and_admits_what_is_missing(tmp_path):
    run = execute(
        workspace(
            tmp_path,
            "moa",
            "bonus",
            seed=11,
            bonus={"classes": "configs/moa_classes.yaml", "compound": "Cmpd X"},
        )
    )
    consensus = pd.read_csv(run / "tables" / "moa-consensus.csv")
    evidence = pd.read_csv(run / "tables" / "moa-evidence.csv")
    observations = pd.read_csv(run / "tables" / "moa-observations.csv")
    assert list(consensus["rank"]) == [1, 2, 3, 4, 5]
    assert consensus.score.is_monotonic_decreasing
    assert set(evidence.condition_id.unique()) == {"Cmpd X EC20", "Cmpd X EC50", "Cmpd X EC80"}
    assert len(observations) == 3 * 7  # three doses by seven declared observations
    assert observations.features.ge(0).all()
    assert set(observations.state) <= {"up", "down", "unchanged", "unavailable"}
    # every observation is held against its own threshold from the class file
    book = load_evidence_book("configs/moa_classes.yaml")
    declared = {item.id: item.threshold or book.threshold for item in book.observations}
    assert (observations.threshold == observations.observation.map(declared)).all()
    assert observations.threshold.nunique() > 1
    # the headline scores are those of the strongest dose, not the sum over doses
    metrics = json.loads((run / "meta" / "metrics.json").read_text())
    ranking = pd.read_csv(run / "tables" / "moa-ranking.csv")
    strongest = ranking[ranking.condition_id == "Cmpd X EC80"].set_index("class_id").score
    assert metrics["top_dose_condition"] == "Cmpd X EC80"
    assert metrics["top_dose_score"] == strongest.to_dict()
    ordered = strongest.sort_values(ascending=False)
    assert metrics["top_dose_margin"] == ordered.iloc[0] - ordered.iloc[1]
