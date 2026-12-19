"""Readers for the tabular formats a hackathon hands you."""

from __future__ import annotations

import gzip
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from cellpainting.exceptions import DataContractError

logger = logging.getLogger(__name__)

PARQUET_SUFFIXES: tuple[str, ...] = (".parquet",)
TEXT_SUFFIXES: tuple[str, ...] = (".csv", ".csv.gz", ".tsv", ".tsv.gz", ".txt")
EXCEL_SUFFIXES: tuple[str, ...] = (".xlsx", ".xlsm")
#: Reads plain UTF-8 and drops the byte-order mark Excel puts in front of it.
TEXT_ENCODING = "utf-8-sig"
#: Separators a text export may use, tested on the header line.
SEPARATORS: tuple[str, ...] = (",", ";", "\t")
#: A number written with a decimal comma, as Excel does in a European locale.
DECIMAL_COMMA = r"-?\d+,\d+(?:[eE][-+]?\d+)?"


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a profile table without guessing types for identifier columns.

    Text formats are read as strings so that identifiers such as ``0042`` keep
    their leading zeros; feature columns are converted to floats later, once the
    schema says which columns are features.

    Args:
        path: a CSV, TSV (optionally gzipped), Excel or Parquet file. An Excel
            workbook is read from its first sheet.

    Returns:
        The table exactly as stored, with row order preserved.

    Raises:
        DataContractError: the suffix is not a supported format.
    """
    name = str(path)
    if name.endswith(PARQUET_SUFFIXES):
        frame = pd.read_parquet(path)
    elif name.endswith(TEXT_SUFFIXES):
        frame = _read_text(path)
    elif name.endswith(EXCEL_SUFFIXES):
        frame = pd.read_excel(path, dtype=str)
    else:
        raise DataContractError(f"Expected CSV, TSV, Excel or Parquet, got {name}")
    frame.columns = [str(column).strip() for column in frame.columns]
    logger.debug("read %s rows=%d columns=%d", name, len(frame), frame.shape[1])
    return frame


def _read_text(path: str | Path) -> pd.DataFrame:
    """Read a delimited text file whose separator is not known in advance.

    The separator is the candidate that occurs most often in the header line.
    A semicolon means the file came out of a spreadsheet in a locale that
    writes ``1,5`` for one and a half, so those numbers are rewritten with a
    point; identifiers are left exactly as they were.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding=TEXT_ENCODING) as handle:
        first_line = handle.readline()
    separator = max(SEPARATORS, key=first_line.count)
    frame = pd.read_csv(path, dtype=str, sep=separator, encoding=TEXT_ENCODING)
    if separator != ";":
        return frame
    for column in frame.columns:
        values = frame[column].dropna()
        if not values.empty and values.str.fullmatch(DECIMAL_COMMA).any():
            frame[column] = frame[column].str.replace(",", ".", regex=False)
    logger.info("read %s as a semicolon-separated file with decimal commas", path)
    return frame


def read_tables(paths: Sequence[str | Path]) -> pd.DataFrame:
    """Read several tables with the same columns and stack them.

    One file per plate is how Cell Painting data normally arrives. Columns must
    match exactly: a plate with a different feature set is a data problem, not
    something to paper over with an outer join.

    Args:
        paths: the tables to read, in the order they should be stacked.

    Raises:
        DataContractError: the files do not share the same columns.
    """
    frames = [read_table(path) for path in paths]
    if len(frames) == 1:
        return frames[0]
    reference = set(frames[0].columns)
    for path, frame in zip(paths, frames, strict=True):
        if set(frame.columns) != reference:
            only_here = sorted(set(frame.columns) - reference)[:5]
            only_there = sorted(reference - set(frame.columns))[:5]
            raise DataContractError(
                f"{path} has different columns than {paths[0]}: "
                f"extra {only_here}, missing {only_there}"
            )
    stacked = pd.concat([frame[frames[0].columns] for frame in frames], ignore_index=True)
    logger.info("stacked %d files into %d rows", len(frames), len(stacked))
    return stacked
