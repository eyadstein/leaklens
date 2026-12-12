"""Dataset suffix dispatch: no silent CSV fallback (Phase 48)."""

import gzip
import json

import pandas as pd
import pytest

from leaklens.readers import UnsupportedFormatError, read_dataset


def test_missing_suffix_names_the_supported_formats(tmp_path):
    path = tmp_path / "dataset"
    path.write_text("x,y\n0,0\n", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError) as excinfo:
        read_dataset(path)
    message = str(excinfo.value)
    assert "no file extension" in message
    assert ".csv" in message and ".xlsx" in message


def test_unknown_suffix_is_refused(tmp_path):
    path = tmp_path / "dataset.txt"
    path.write_text("x,y\n0,0\n", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError, match=r"\.txt"):
        read_dataset(path)


def test_legacy_excel_is_refused_with_a_conversion_hint(tmp_path):
    path = tmp_path / "dataset.xls"
    path.write_bytes(b"\xd0\xcf\x11\xe0")
    with pytest.raises(UnsupportedFormatError, match=r"save it as \.xlsx"):
        read_dataset(path)


def test_uppercase_suffix_still_dispatches(tmp_path):
    path = tmp_path / "DATA.CSV"
    path.write_text("x,y\n0,0\n", encoding="utf-8")
    assert read_dataset(path).equals(pd.DataFrame({"x": [0], "y": [0]}))


def test_compressed_inner_suffix_still_dispatches(tmp_path):
    path = tmp_path / "data.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump([{"x": 0, "y": 1}], fh)
    assert read_dataset(path).equals(pd.DataFrame({"x": [0], "y": [1]}))


def test_gzip_without_inner_format_is_refused(tmp_path):
    path = tmp_path / "data.gz"
    path.write_bytes(gzip.compress(b"x,y\n0,0\n"))
    with pytest.raises(UnsupportedFormatError, match=r"data\.csv\.gz"):
        read_dataset(path)


def test_misleading_extension_reports_the_parse_error(tmp_path):
    # A .csv name selects the CSV parser; malformed CSV raises pandas' own
    # error instead of falling through to another format.
    path = tmp_path / "data.csv"
    path.write_bytes(b"a,b\n1,\xff\n")
    with pytest.raises(ValueError):
        read_dataset(path)


def test_unknown_suffix_does_not_sniff_content(tmp_path):
    # Valid CSV bytes behind an unknown suffix are still refused: guessing
    # would make the same bytes mean different things under two names.
    path = tmp_path / "dataset.bin"
    path.write_text("x,y\n0,0\n", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        read_dataset(path)
