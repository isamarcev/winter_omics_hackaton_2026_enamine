"""The plate layouts, including the trap the slides warn about."""

from __future__ import annotations

import pytest

from cellpainting.data.enamine import (
    MAIN_ROWS,
    bonus_plate_map,
    main_plate_map,
    normalize_well,
    write_plate_map,
)
from cellpainting.exceptions import DataContractError


def test_main_plate_has_52_wells_in_13_conditions():
    plate = main_plate_map()
    assert len(plate) == 52
    assert plate.condition_id.nunique() == 13
    assert set(plate.groupby("condition_id").size()) == {4}


def test_ec20_of_cmpd_2_is_in_row_o_and_row_k_is_empty():
    plate = main_plate_map()
    row = plate.loc[plate.condition_id.eq("Cmpd 2 EC20"), "row"].unique()
    assert list(row) == ["O"]
    assert "K" not in MAIN_ROWS
    assert plate.row.ne("K").all()


def test_dmso_is_the_only_negative_control():
    plate = main_plate_map()
    controls = plate.loc[plate.control_type.eq("negative")]
    assert len(controls) == 4
    assert set(controls.compound_id) == {"DMSO"}
    assert set(controls.row) == {"B"}


def test_bonus_block_is_nine_treated_wells_and_eleven_controls():
    plate = bonus_plate_map()
    assert len(plate) == 20
    assert plate.control_type.eq("negative").sum() == 11
    assert dict(plate.loc[plate.control_type.eq("treatment")].groupby("dose").size()) == {
        "EC20": 3,
        "EC50": 3,
        "EC80": 3,
    }


def test_well_identifiers_follow_one_convention():
    assert main_plate_map().well_id.iloc[0] == "B02"
    assert main_plate_map(pad=False).well_id.iloc[0] == "B2"
    assert normalize_well("c2") == "C02"
    assert normalize_well("C02", pad=False) == "C2"
    assert normalize_well("c - 2") == "C02"


def test_a_well_identifier_must_look_like_one():
    with pytest.raises(DataContractError):
        normalize_well("12C")


def test_write_plate_map_rejects_an_unknown_plate(tmp_path):
    with pytest.raises(DataContractError):
        write_plate_map(tmp_path / "map.csv", plate="third")
