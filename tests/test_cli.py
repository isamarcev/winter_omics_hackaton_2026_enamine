"""End-to-end runs through the command line and the runner."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest
import yaml

from cellpainting.config import Config
from cellpainting.workflows.runner import execute

GENERATOR = {
    "compounds": 30,
    "classes": 2,
    "batches": 2,
    "repeats": 2,
    "controls": 8,
    "features": 12,
}


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A config file describing a small synthetic run inside tmp_path."""
    config = {
        "task": "preprocess",
        "source": "synthetic",
        "input": str(tmp_path / "input.parquet"),
        "output": str(tmp_path / "runs"),
        "schema": {"level": "well", "prefixes": ["Cells_"], "targets": ["moa"]},
        "classification": {
            "models": ["dummy", "logistic"],
            "metrics": ["macro_f1", "confusion", "classes"],
        },
        "generator": GENERATOR,
    }
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def cli(config: Path, command: str, *extra: str) -> str:
    """Run the installed console script and return its stdout."""
    return subprocess.check_output(
        ["cellpainting", command, "--config", str(config), *extra], text=True
    ).strip()


def test_full_command_line_cycle(workspace):
    cli(workspace, "generate")

    inspected = json.loads(cli(workspace, "inspect"))
    assert inspected["mapped"]["level"] == "well"
    assert inspected["unmapped"]["feature_prefixes"]["Cells_"] == 12

    retrieval = Path(cli(workspace, "retrieve"))
    metrics = json.loads((retrieval / "meta" / "metrics.json").read_text())
    assert metrics["cross_batch"]["scored"] == 120
    assert (retrieval / "meta" / "all-neighbors.parquet").is_file()

    classification = Path(cli(workspace, "train"))
    for name in (
        "meta/model.joblib",
        "meta/preprocessor.joblib",
        "tables/splits.csv",
        "tables/predictions.csv",
        "meta/split-verification.json",
        "report.md",
        "report.html",
        "meta/qc.json",
        "tables/feature-stats.csv",
        "meta/provenance.json",
        "figures/held-out-confusion.png",
    ):
        assert (classification / name).is_file(), name

    predicted = Path(
        cli(workspace, "predict", "--model", str(classification / "meta" / "model.joblib"))
    )
    assert len(pd.read_csv(predicted / "tables" / "predictions.csv")) == 136


def test_run_directories_sort_chronologically(workspace):
    cli(workspace, "generate")
    first = Path(cli(workspace, "preprocess"))
    second = Path(cli(workspace, "preprocess"))
    assert sorted([second.name, first.name]) == [first.name, second.name]
    assert first.parent == second.parent == workspace.parent / "runs" / "synthetic" / "preprocess"
    assert (first.parent / "latest").resolve() == second.resolve()
    index = (workspace.parent / "runs" / "index.html").read_text()
    assert f"synthetic/preprocess/{second.name}/report.html" in index


def test_bad_config_fails_with_a_readable_message(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump({"task": "preprocess", "input": "x.parquet", "oops": 1}))
    result = subprocess.run(
        ["cellpainting", "preprocess", "--config", str(path)], capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "Unknown keys in workflow" in result.stderr


def test_external_csv_is_mapped_by_the_example_config(tmp_path, small_frame):
    profiles = tmp_path / "profiles.csv.gz"
    small_frame.drop(columns="moa").rename(
        columns={
            "sample_id": "Metadata_Sample",
            "plate_id": "Metadata_Plate",
            "well_id": "Metadata_Well",
        }
    ).to_csv(profiles, index=False)

    template = yaml.safe_load(Path("configs/external.example.yaml").read_text())
    config = Config.from_dict(
        {**template, "input": str(profiles), "output": str(tmp_path / "runs")}
    )
    run = execute(config)
    assert len(pd.read_parquet(run / "meta" / "processed.parquet")) == len(small_frame)


def test_a_saved_preprocessor_reproduces_the_same_profiles(tmp_path, small_frame):
    path = tmp_path / "synthetic.parquet"
    small_frame.to_parquet(path)
    base = {
        "task": "preprocess",
        "source": "synthetic",
        "input": str(path),
        "output": str(tmp_path / "runs"),
    }
    first = execute(Config.from_dict(base))
    second = execute(
        Config.from_dict(
            {
                **base,
                "task": "retrieval",
                "preprocessing": {
                    "transform_file": str(first / "meta" / "preprocessor.joblib"),
                    "consensus": "median",
                },
            }
        )
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(first / "meta" / "processed.parquet"),
        pd.read_parquet(second / "meta" / "processed.parquet"),
    )
    assert pd.read_parquet(second / "meta" / "consensus.parquet").well_count.sum() == len(
        small_frame
    )
