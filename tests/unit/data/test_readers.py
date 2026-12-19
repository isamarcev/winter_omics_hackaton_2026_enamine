"""Reading one or many tables."""

from __future__ import annotations

import pandas as pd
import pytest

from cellpainting.data.readers import read_table, read_tables
from cellpainting.exceptions import DataContractError


def test_identifiers_keep_leading_zeros(tmp_path):
    path = tmp_path / "profiles.csv"
    pd.DataFrame({"well_id": ["0042"], "Cells_x": [1.0]}).to_csv(path, index=False)
    assert read_table(path).well_id.iloc[0] == "0042"


def test_unsupported_format_is_refused(tmp_path):
    path = tmp_path / "profiles.json"
    path.write_bytes(b"not a table")
    with pytest.raises(DataContractError, match="CSV, TSV, Excel or Parquet"):
        read_table(path)


def test_plates_are_stacked_in_order(tmp_path):
    paths = []
    for plate in ("p1", "p2"):
        path = tmp_path / f"{plate}.parquet"
        pd.DataFrame({"plate_id": [plate], "Cells_x": [1.0]}).to_parquet(path)
        paths.append(path)
    stacked = read_tables(paths)
    assert stacked.plate_id.tolist() == ["p1", "p2"]


def test_a_plate_with_different_columns_is_refused(tmp_path):
    first = tmp_path / "p1.parquet"
    second = tmp_path / "p2.parquet"
    pd.DataFrame({"plate_id": ["p1"], "Cells_x": [1.0]}).to_parquet(first)
    pd.DataFrame({"plate_id": ["p2"], "Cells_y": [1.0]}).to_parquet(second)
    with pytest.raises(DataContractError, match="different columns"):
        read_tables([first, second])


def test_semicolon_file_with_decimal_commas_is_read_as_numbers(tmp_path):
    path = tmp_path / "profiles.csv"
    path.write_text("\ufeffWell;Nuclei Area wv1;Label\nC02;1,5;a,b\nC03;-2,25;c\n", encoding="utf-8")
    frame = read_table(path)
    assert list(frame.columns) == ["Well", "Nuclei Area wv1", "Label"]
    assert frame["Nuclei Area wv1"].tolist() == ["1.5", "-2.25"]
    assert frame.Label.tolist() == ["a,b", "c"]


def test_tab_separated_text_is_detected_without_a_tsv_suffix(tmp_path):
    path = tmp_path / "profiles.txt"
    path.write_text("Well\tNuclei Area wv1\nC02\t1.5\n")
    assert read_table(path)["Nuclei Area wv1"].tolist() == ["1.5"]


def test_excel_workbook_is_read_from_its_first_sheet(tmp_path):
    path = tmp_path / "profiles.xlsx"
    pd.DataFrame({"Well": ["C02"], "Nuclei Area wv1": [1.5]}).to_excel(path, index=False)
    frame = read_table(path)
    assert frame.Well.tolist() == ["C02"]
    assert float(frame["Nuclei Area wv1"].iloc[0]) == 1.5
