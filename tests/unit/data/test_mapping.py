"""The profile contract: what is a feature, what is an identifier."""

from __future__ import annotations

import pandas as pd
import pytest

from cellpainting.config import SchemaConfig
from cellpainting.data.mapping import build_profile_table, load_profiles, suggest_mapping
from cellpainting.exceptions import DataContractError


def test_valid_table_separates_features_from_metadata(small_table):
    assert len(small_table.features) == 12
    assert "compound_id" in small_table.metadata_columns
    assert "moa" not in small_table.metadata_columns


def test_duplicate_sample_ids_are_rejected(small_frame):
    with pytest.raises(DataContractError, match="not unique"):
        build_profile_table(pd.concat([small_frame, small_frame]), SchemaConfig())


def test_unmapped_numeric_column_is_rejected(small_frame):
    with pytest.raises(DataContractError, match="numeric but unmapped"):
        build_profile_table(small_frame.assign(position=1), SchemaConfig())


def test_declared_metadata_column_is_accepted(small_frame):
    table = build_profile_table(small_frame.assign(position=1), SchemaConfig(metadata=["position"]))
    assert "position" in table.metadata_columns


@pytest.mark.parametrize("suffix", ["csv", "csv.gz", "parquet"])
def test_plate_map_join(tmp_path, small_frame, suffix):
    profiles = tmp_path / f"profiles.{suffix}"
    frame = small_frame.drop(columns="moa")
    frame.to_parquet(profiles) if suffix == "parquet" else frame.to_csv(profiles, index=False)

    plate_map = tmp_path / "map.csv"
    labels = frame[["sample_id"]].assign(moa="example")
    labels.to_csv(plate_map, index=False)
    schema = SchemaConfig(plate_map=str(plate_map), join_keys=["sample_id"])
    assert load_profiles(profiles, schema).frame.moa.eq("example").all()

    pd.concat([labels, labels]).to_csv(plate_map, index=False)
    with pytest.raises(Exception):
        load_profiles(profiles, schema)


def test_suggest_mapping_describes_an_unknown_table(small_frame):
    report = suggest_mapping(small_frame.rename(columns={"sample_id": "Metadata_Sample"}))
    assert report["feature_prefixes"]["Cells_"] == 12
    assert "sample_id" in report["missing_canonical"]


def test_sample_id_is_built_from_identifier_columns(small_frame):
    frame = small_frame.drop(columns="sample_id")
    schema = SchemaConfig(sample_id_from=["plate_id", "well_id"])
    table = build_profile_table(frame, schema)
    assert table.frame.sample_id.is_unique
    assert table.frame.sample_id.iloc[0] == "/".join(
        [frame.plate_id.iloc[0], frame.well_id.iloc[0]]
    )


def test_sample_id_is_built_only_when_absent(tmp_path, small_frame):
    path = tmp_path / "profiles.parquet"
    small_frame.to_parquet(path)
    schema = SchemaConfig(sample_id_from=["plate_id", "well_id"])
    assert load_profiles(path, schema).frame.sample_id.equals(small_frame.sample_id)


def test_unwanted_numeric_column_families_can_be_dropped(tmp_path, small_frame):
    path = tmp_path / "profiles.parquet"
    small_frame.assign(Image_Granularity_1=1.0, Image_Granularity_2=2.0).to_parquet(path)
    with pytest.raises(DataContractError, match="numeric but unmapped"):
        load_profiles(path, SchemaConfig())
    table = load_profiles(path, SchemaConfig(drop_prefixes=["Image_"]))
    assert not [column for column in table.frame.columns if column.startswith("Image_")]


ENAMINE_SCHEMA = {"prefixes": ["Nuclei "], "targets": [], "join_keys": ["well_id"]}


@pytest.mark.parametrize("spelling", ["C02", "C2", "c - 2", "C_02"])
def test_any_well_spelling_joins_the_plate_map(tmp_path, spelling):
    profiles = tmp_path / "profiles.csv"
    pd.DataFrame({"Well": [spelling], "Nuclei Area wv1": [1.0]}).to_csv(profiles, index=False)
    plate_map = tmp_path / "map.csv"
    pd.DataFrame({"well_id": ["C02"], "compound_id": ["Piperine"]}).to_csv(plate_map, index=False)
    schema = SchemaConfig(
        mapping={"Well": "well_id"},
        sample_id_from=["well_id"],
        plate_map=str(plate_map),
        **ENAMINE_SCHEMA,
    )
    frame = load_profiles(profiles, schema).frame
    assert frame.well_id.tolist() == ["C02"]
    assert frame.sample_id.tolist() == ["C02"]
    assert frame.compound_id.tolist() == ["Piperine"]


def test_well_id_is_built_from_separate_row_and_column(tmp_path):
    profiles = tmp_path / "profiles.csv"
    pd.DataFrame({"Row": ["o"], "Column": [5], "Nuclei Area wv1": [1.0]}).to_csv(
        profiles, index=False
    )
    plate_map = tmp_path / "map.csv"
    pd.DataFrame(
        {"well_id": ["O05"], "row": ["O"], "column": [5], "compound_id": ["Cmpd 2"]}
    ).to_csv(plate_map, index=False)
    schema = SchemaConfig(
        mapping={"Row": "row", "Column": "column"},
        metadata=["row", "column"],
        sample_id_from=["well_id"],
        plate_map=str(plate_map),
        **ENAMINE_SCHEMA,
    )
    frame = load_profiles(profiles, schema).frame
    assert frame.well_id.tolist() == ["O05"]
    assert frame.compound_id.tolist() == ["Cmpd 2"]


def test_a_well_in_a_foreign_format_is_left_alone(tmp_path):
    profiles = tmp_path / "profiles.csv"
    pd.DataFrame({"well_id": ["AA01"], "sample_id": ["s"], "Nuclei Area wv1": [1.0]}).to_csv(
        profiles, index=False
    )
    schema = SchemaConfig(prefixes=["Nuclei "], targets=[])
    assert load_profiles(profiles, schema).frame.well_id.tolist() == ["AA01"]


def test_wells_outside_the_plate_map_are_dropped_only_on_request(tmp_path):
    profiles = tmp_path / "profiles.csv"
    pd.DataFrame({"Well": ["C2", "C3"], "Nuclei Area wv1": [1.0, 2.0]}).to_csv(
        profiles, index=False
    )
    plate_map = tmp_path / "map.csv"
    pd.DataFrame({"well_id": ["C02"], "compound_id": ["Piperine"]}).to_csv(plate_map, index=False)
    options = {
        "mapping": {"Well": "well_id"},
        "sample_id_from": ["well_id"],
        "plate_map": str(plate_map),
        **ENAMINE_SCHEMA,
    }
    with pytest.raises(Exception, match="no plate-map row"):
        load_profiles(profiles, SchemaConfig(**options))
    frame = load_profiles(profiles, SchemaConfig(**options, drop_unmapped=True)).frame
    assert frame.well_id.tolist() == ["C02"]
