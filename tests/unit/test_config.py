"""Configuration loading and validation."""

from __future__ import annotations

import pytest

from cellpainting.config import Config, NormalizationConfig, SelectionConfig
from cellpainting.exceptions import ConfigError


def test_defaults_are_filled_once():
    config = Config.from_dict({"task": "preprocess", "input": "x.parquet"})
    assert config.preprocessing.normalization.strategy == "standard"
    assert config.classification.group == "compound_id"
    assert config.seed == 42


def test_unknown_key_is_rejected_with_the_allowed_list():
    with pytest.raises(ConfigError, match="Unknown keys in workflow"):
        Config.from_dict({"task": "preprocess", "input": "x.parquet", "tsak": "typo"})


def test_unknown_nested_key_names_its_section():
    with pytest.raises(ConfigError, match="preprocessing.selection"):
        Config.from_dict(
            {"task": "preprocess", "input": "x.parquet", "preprocessing": {"selection": {"max": 1}}}
        )


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (SelectionConfig, {"max_missing": 1.5}),
        (SelectionConfig, {"correlation": -0.1}),
        (NormalizationConfig, {"strategy": "whitening"}),
        (NormalizationConfig, {"scope": "everything"}),
    ],
)
def test_invalid_values_are_rejected(factory, kwargs):
    with pytest.raises(ConfigError):
        factory(**kwargs)


def test_round_trip_through_dict():
    config = Config.from_dict({"task": "retrieval", "input": "x.parquet"})
    assert Config.from_dict(config.to_dict()) == config


def test_input_accepts_a_list_of_plates(tmp_path):
    for name in ("a.parquet", "b.parquet"):
        (tmp_path / name).write_bytes(b"")
    config = Config.from_dict(
        {"task": "preprocess", "input": [str(tmp_path / "a.parquet"), str(tmp_path / "b.parquet")]}
    )
    assert [path.name for path in config.input_paths] == ["a.parquet", "b.parquet"]


def test_input_accepts_a_glob_and_sorts_it(tmp_path, monkeypatch):
    for name in ("p2.parquet", "p1.parquet"):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    config = Config.from_dict({"task": "preprocess", "input": "*.parquet"})
    assert [path.name for path in config.input_paths] == ["p1.parquet", "p2.parquet"]


def test_a_glob_matching_nothing_is_an_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError, match="matches no file"):
        assert Config.from_dict({"task": "preprocess", "input": "*.parquet"}).input_paths
