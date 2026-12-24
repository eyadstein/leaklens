"""Dataset suffix dispatch: no silent CSV fallback (Phase 48)."""

import gzip
import io
import json
import zipfile

import pandas as pd
import pytest

from leaklens.archive import ArchiveFormatError, ArchiveLimits, DatasetLimitError
from leaklens.readers import (
    UnsupportedFormatError,
    parse_na_values,
    read_dataset,
)


def _zip(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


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


def test_unknown_suffix_does_not_open_archive_by_magic():
    # The archive reader's magic detection must not bypass the suffix gate:
    # gzip or ZIP bytes behind an unknown or missing suffix stay refused.
    csv = b"x,y\n0,0\n"
    gz = gzip.compress(csv)
    for name in ("dataset.bin", "upload", "dataset.txt"):
        with pytest.raises(UnsupportedFormatError):
            read_dataset(io.BytesIO(gz), name)
    zipped = _zip([("data.csv", csv)])
    with pytest.raises(UnsupportedFormatError, match=r"\.bin"):
        read_dataset(io.BytesIO(zipped), "dataset.bin")


def test_gzip_with_unknown_inner_suffix_is_refused(tmp_path):
    path = tmp_path / "data.txt.gz"
    path.write_bytes(gzip.compress(b"x,y\n0,0\n"))
    with pytest.raises(UnsupportedFormatError, match=r"\.txt\.gz"):
        read_dataset(path)


def test_archive_content_without_a_tabular_suffix_is_not_csv():
    # A misnamed container or a member with no tabular suffix is never parsed
    # as CSV just because the bytes happen to look like CSV.
    with pytest.raises(ArchiveFormatError, match="no dataset suffix"):
        read_dataset(io.BytesIO(gzip.compress(b"x,y\n0,0\n")), "gzip_named.zip")
    zipped = _zip([("data.txt", b"x,y\n0,0\n"), ("README.md", b"notes")])
    with pytest.raises(ArchiveFormatError, match="no supported tabular"):
        read_dataset(io.BytesIO(zipped), "data.zip")


def test_supported_archives_keep_member_and_budget_checks():
    csv = b"x,y\n0,0\n"
    unsafe = _zip([("../escape.csv", csv)])
    with pytest.raises(DatasetLimitError):
        read_dataset(io.BytesIO(unsafe), "data.zip")
    with pytest.raises(DatasetLimitError, match="gzip"):
        read_dataset(
            io.BytesIO(gzip.compress(b"x,y\n" * 100, mtime=0)),
            "data.csv.gz",
            archive_limits=ArchiveLimits(max_uncompressed_bytes=16),
        )
    with pytest.raises(ArchiveFormatError):
        read_dataset(io.BytesIO(gzip.compress(csv)[:-4]), "data.csv.gz")


def _write_csv(tmp_path, name="data.csv"):
    path = tmp_path / name
    path.write_text("value,other\n-,1\n?,2\n3,3\n", encoding="utf-8")
    return path


def test_parse_na_values_normalises_and_validates():
    assert parse_na_values(None) is None
    assert parse_na_values(" -, ? , -") == ("-", "?")
    assert parse_na_values([" - ", "?", "-"]) == ("-", "?")
    for values, message in [
        ("", "empty"),
        ("-,", "empty"),
        ([], "empty"),
        ([""], "empty"),
        (["a\nb"], "control characters"),
        (["x" * 101], "at most 100 characters"),
        ([f"v{index}" for index in range(101)], "at most 100 entries"),
    ]:
        with pytest.raises(ValueError, match=message):
            parse_na_values(values)
    for values, message in [
        ([1], "strings"),
        (b"-", "comma-separated string or list"),
    ]:
        with pytest.raises(TypeError, match=message):
            parse_na_values(values)


def test_na_declaration_applies_to_csv_tsv_and_compressed_csv(tmp_path):
    csv_path = _write_csv(tmp_path)
    default = read_dataset(csv_path)
    assert default.equals(read_dataset(csv_path, na_values=None, keep_default_na=True))
    assert default["value"].isna().sum() == 0

    parsed = read_dataset(csv_path, na_values=["-", "?"])
    assert parsed["value"].isna().sum() == 2

    tsv_path = tmp_path / "data.tsv"
    tsv_path.write_text("value\tother\n?\t1\n", encoding="utf-8")
    assert read_dataset(tsv_path, na_values="?").isna().sum().sum() == 1

    gz_path = tmp_path / "data.csv.gz"
    gz_path.write_bytes(gzip.compress(csv_path.read_bytes()))
    gz_default = read_dataset(gz_path)
    gz_parsed = read_dataset(gz_path, na_values="-")
    pd.testing.assert_frame_equal(gz_default, default)
    pd.testing.assert_frame_equal(gz_parsed, read_dataset(csv_path, na_values="-"))


def test_na_declaration_is_refused_for_other_formats(tmp_path):
    json_path = tmp_path / "data.json"
    json_path.write_text('[{"value": "-"}, {"value": "NA"}]', encoding="utf-8")
    assert read_dataset(json_path)["value"].tolist() == ["-", "NA"]
    with pytest.raises(ValueError, match="CSV and TSV"):
        read_dataset(json_path, na_values="-")
    with pytest.raises(ValueError, match="CSV and TSV"):
        read_dataset(json_path, keep_default_na=False)


def test_read_dataset_validates_na_options(tmp_path):
    path = _write_csv(tmp_path)
    with pytest.raises(TypeError, match="keep_default_na must be true or false"):
        read_dataset(path, keep_default_na="yes")
    with pytest.raises(ValueError, match="at most 100 entries"):
        read_dataset(path, na_values=[f"v{index}" for index in range(101)])
