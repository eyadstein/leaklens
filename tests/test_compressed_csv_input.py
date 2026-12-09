import gzip
import io
import zipfile

import pandas as pd
import pytest

from leaklens.api import app
from leaklens.cli import main
from leaklens.readers import (
    MAX_CONTAINER_UNCOMPRESSED_BYTES,
    DatasetLimitError,
    duplicate_header_positions,
    read_dataset,
)

FRAME = pd.DataFrame({"x": [0, 1, 0, 1] * 5, "y": [1, 0, 0, 1] * 5})
CSV = FRAME.to_csv(index=False).encode()
TSV = FRAME.to_csv(index=False, sep="\t").encode()


def make_zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files:
            archive.writestr(name, content)
    return buffer.getvalue()


CASES = [
    ("data.csv.gz", gzip.compress(CSV)),
    ("data.tsv.gz", gzip.compress(TSV)),
    ("data.csv.zip", make_zip([("data.csv", CSV)])),
    ("data.zip", make_zip([("whatever.csv", CSV)])),
    ("data.tsv.zip", make_zip([("data.tsv", TSV)])),
    # gzip saved without a .gz name
    ("data.csv", gzip.compress(CSV)),
]


@pytest.mark.parametrize(("name", "data"), CASES)
def test_reads_from_disk(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    assert read_dataset(path).equals(FRAME)
    assert read_dataset(path, max_rows=100).equals(FRAME)


@pytest.mark.parametrize(("name", "data"), CASES)
def test_reads_from_memory(name, data):
    # This is how the API and the Streamlit UI hand over an upload.
    assert read_dataset(io.BytesIO(data), name).equals(FRAME)
    assert read_dataset(io.BytesIO(data), name, max_rows=100).equals(FRAME)


def test_zip_ignores_macos_files_and_readme():
    data = make_zip(
        [
            ("__MACOSX/._data.csv", b"junk"),
            ("data.csv", CSV),
            ("README.txt", b"about the data"),
        ]
    )
    assert read_dataset(io.BytesIO(data), "export.zip").equals(FRAME)


def test_zip_with_two_data_files_is_an_error():
    data = make_zip([("train.csv", CSV), ("test.csv", CSV)])
    with pytest.raises(ValueError, match="found 2"):
        read_dataset(io.BytesIO(data), "both.zip")


def test_empty_zip_is_an_error():
    with pytest.raises(ValueError, match="found 0"):
        read_dataset(io.BytesIO(make_zip([])), "empty.zip")


def test_broken_archives_are_value_errors():
    with pytest.raises(ValueError):
        read_dataset(io.BytesIO(b"PK\x03\x04garbage"), "data.zip")
    with pytest.raises(ValueError):
        read_dataset(io.BytesIO(gzip.compress(CSV * 50)[:40]), "data.csv.gz")


def test_row_limit_applies_to_the_decompressed_data():
    big = pd.DataFrame({"x": range(50), "y": [0, 1] * 25}).to_csv(index=False)
    for name, data in [
        ("big.csv.gz", gzip.compress(big.encode())),
        ("big.zip", make_zip([("big.csv", big.encode())])),
    ]:
        with pytest.raises(DatasetLimitError, match="too many rows"):
            read_dataset(io.BytesIO(data), name, max_rows=10)


def test_zip_bomb_is_rejected():
    data = make_zip([("data.csv", b"A" * (MAX_CONTAINER_UNCOMPRESSED_BYTES + 1))])
    with pytest.raises(DatasetLimitError):
        read_dataset(io.BytesIO(data), "data.csv.zip")


def test_xlsx_is_not_unpacked_like_a_zip():
    pytest.importorskip("openpyxl")
    buffer = io.BytesIO()
    FRAME.to_excel(buffer, index=False)
    assert read_dataset(io.BytesIO(buffer.getvalue()), "data.xlsx").equals(FRAME)


def test_duplicate_headers_are_found_inside_archives():
    text = b"a,b,a\n1,2,3\n"
    for name, data in [
        ("dup.csv.gz", gzip.compress(text)),
        ("dup.zip", make_zip([("dup.csv", text)])),
    ]:
        assert duplicate_header_positions(io.BytesIO(data), name) == {"a": [0, 2]}


def test_cli_finds_a_leak_in_a_compressed_file(tmp_path, capsys):
    frame = pd.DataFrame({"label": [0, 1] * 30, "copy": [0, 1] * 30})
    path = tmp_path / "data.csv.gz"
    path.write_bytes(gzip.compress(frame.to_csv(index=False).encode()))
    assert main([str(path), "--target", "label"]) == 1
    assert "target_leakage" in capsys.readouterr().out


def test_cli_reports_a_bad_zip_as_an_input_error(tmp_path, capsys):
    path = tmp_path / "both.zip"
    path.write_bytes(make_zip([("a.csv", CSV), ("b.csv", CSV)]))
    assert main([str(path), "--target", "y"]) == 2
    assert "found 2" in capsys.readouterr().err


def test_api_accepts_compressed_uploads():
    from fastapi.testclient import TestClient

    client = TestClient(app)
    for name, data in CASES[:4]:
        response = client.post(
            "/audit",
            files={"file": (name, data, "application/octet-stream")},
            data={"target": "y"},
        )
        assert response.status_code == 200, response.text
