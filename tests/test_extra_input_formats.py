import pandas as pd
import pytest
from fastapi.testclient import TestClient

from leaklens.api import app
from leaklens.cli import main
from leaklens.readers import (
    SheetSelectionError,
    duplicate_header_positions,
    read_dataset,
)


def test_json_input_supported(tmp_path, capsys):
    df = pd.DataFrame({"x": [0, 1, 0, 1], "y": [0, 1, 0, 1]})
    json_path = tmp_path / "data.json"
    df.to_json(json_path, orient="records")

    response = TestClient(app).post(
        "/audit",
        files={
            "file": ("data.json", json_path.read_bytes(), "application/octet-stream")
        },
        data={"target": "y"},
    )
    assert response.status_code == 200, response.text

    assert main([str(json_path), "--target", "y", "--json"]) == 0
    assert '"trust_score"' in capsys.readouterr().out


def test_excel_input_supported(tmp_path, capsys):
    pytest.importorskip("openpyxl")
    df = pd.DataFrame({"x": [0, 1, 0, 1], "y": [0, 1, 0, 1]})
    xlsx_path = tmp_path / "data.xlsx"
    df.to_excel(xlsx_path, index=False)

    response = TestClient(app).post(
        "/audit",
        files={
            "file": ("data.xlsx", xlsx_path.read_bytes(), "application/octet-stream")
        },
        data={"target": "y"},
    )
    assert response.status_code == 200, response.text

    assert main([str(xlsx_path), "--target", "y", "--json"]) == 0
    assert '"trust_score"' in capsys.readouterr().out


def test_feather_input_supported(tmp_path, capsys):
    pytest.importorskip("pyarrow")
    df = pd.DataFrame({"x": [0, 1, 0, 1], "y": [0, 1, 0, 1]})
    feather_path = tmp_path / "data.feather"
    df.to_feather(feather_path)

    response = TestClient(app).post(
        "/audit",
        files={
            "file": (
                "data.feather",
                feather_path.read_bytes(),
                "application/octet-stream",
            )
        },
        data={"target": "y"},
    )
    assert response.status_code == 200, response.text

    assert main([str(feather_path), "--target", "y", "--json"]) == 0
    assert '"trust_score"' in capsys.readouterr().out


def test_unknown_suffix_is_an_actionable_error(tmp_path, capsys):
    # Until Phase 48 an unknown suffix silently fell back to CSV, so a typo or
    # a binary file produced a confident-looking audit of the wrong parse.
    df = pd.DataFrame({"x": [0, 1, 0, 1], "y": [0, 1, 0, 1]})
    path = tmp_path / "extensionless"
    df.to_csv(path, index=False)

    with pytest.raises(ValueError, match="unsupported dataset format"):
        read_dataset(path)

    assert main([str(path), "--target", "y"]) == 2
    err = capsys.readouterr().err
    assert "unsupported dataset format" in err
    assert ".csv" in err


def test_missing_optional_dependency_is_actionable(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("leaklens.readers._available", lambda module: False)
    path = tmp_path / "data.xlsx"
    path.write_bytes(b"not really a spreadsheet")

    with pytest.raises(ImportError, match=r'pip install "leaklens-ml\[excel\]"'):
        read_dataset(path)

    with pytest.raises(SystemExit) as exc:
        main([str(path), "--target", "y"])
    assert exc.value.code == 2
    assert "openpyxl" in capsys.readouterr().err


@pytest.mark.parametrize("suffix", ["jsonl", "ndjson"])
def test_json_lines_input_supported(tmp_path, suffix):
    from leaklens.readers import DatasetLimitError

    expected = pd.DataFrame({"feature": [1, 2], "target": [0, 1]})
    path = tmp_path / f"data.{suffix}"
    path.write_text(
        expected.to_json(orient="records", lines=True) + "\n", encoding="utf-8"
    )

    assert read_dataset(path).equals(expected)
    assert read_dataset(path, max_rows=2).equals(expected)
    with pytest.raises(DatasetLimitError, match="too many rows"):
        read_dataset(path, max_rows=1)


def test_gzipped_json_is_not_read_as_csv(tmp_path):
    expected = pd.DataFrame({"feature": [1, 2, 3], "target": [0, 1, 0]})
    path = tmp_path / "data.json.gz"
    expected.to_json(path, orient="records", compression="gzip")

    assert read_dataset(path).equals(expected)


def test_gzipped_tsv_is_read_with_a_tab_separator(tmp_path):
    expected = pd.DataFrame({"feature": [1, 2], "target": [0, 1]})
    path = tmp_path / "data.tsv.gz"
    expected.to_csv(path, sep="\t", index=False, compression="gzip")

    assert read_dataset(path).equals(expected)


def test_gzipped_csv_still_reads(tmp_path):
    expected = pd.DataFrame({"feature": [1, 2], "target": [0, 1]})
    path = tmp_path / "data.csv.gz"
    expected.to_csv(path, index=False, compression="gzip")

    assert read_dataset(path).equals(expected)


def test_multi_sheet_workbook_records_the_sheet_it_reads(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"x": [1, 2], "y": [0, 1]}).to_excel(
            writer, sheet_name="train", index=False
        )
        pd.DataFrame({"x": [9], "y": [1]}).to_excel(
            writer, sheet_name="extra", index=False
        )

    df = read_dataset(path)

    assert list(df.columns) == ["x", "y"]
    assert len(df) == 2
    assert df.attrs["sheet"] == "train"
    assert df.attrs["ignored_sheets"] == ["extra"]


def test_single_sheet_workbook_records_no_ignored_sheets(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "book.xlsx"
    pd.DataFrame({"x": [1, 2], "y": [0, 1]}).to_excel(path, index=False)

    df = read_dataset(path)

    assert "ignored_sheets" not in df.attrs


def test_sheet_selects_by_name_case_insensitively(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"x": [1, 2], "y": [0, 1]}).to_excel(
            writer, sheet_name="train", index=False
        )
        pd.DataFrame({"z": [9]}).to_excel(writer, sheet_name="extra", index=False)

    df = read_dataset(path, sheet="EXTRA")

    assert list(df.columns) == ["z"]
    assert df.attrs["sheet"] == "extra"
    assert df.attrs["ignored_sheets"] == ["train"]


def test_a_missing_sheet_lists_the_available_names(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"y": [0, 1]}).to_excel(writer, sheet_name="train", index=False)
        pd.DataFrame({"y": [0, 1]}).to_excel(writer, sheet_name="extra", index=False)

    with pytest.raises(SheetSelectionError, match=r"not found.*train.*extra"):
        read_dataset(path, sheet="nope")


def test_sheet_is_rejected_for_a_non_workbook(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("x,y\n1,0\n", encoding="utf-8")

    with pytest.raises(SheetSelectionError, match=r"only applies to \.xlsx"):
        read_dataset(path, sheet="train")


def test_duplicate_header_positions_are_read_before_pandas_renames(tmp_path):
    path = tmp_path / "dup.csv"
    path.write_text("a,a,y\n1,9,0\n2,8,1\n", encoding="utf-8")

    assert duplicate_header_positions(path) == {"a": [0, 1]}


def test_duplicate_header_positions_ignore_line_endings(tmp_path):
    path = tmp_path / "crlf.csv"
    path.write_bytes(b"a,a,y\r\n1,9,0\r\n")

    assert duplicate_header_positions(path) == {"a": [0, 1]}


def test_a_genuine_dot_one_column_is_not_a_duplicate(tmp_path):
    path = tmp_path / "real.csv"
    path.write_text("a,a.1,y\n1,9,0\n", encoding="utf-8")

    assert duplicate_header_positions(path) == {}


def test_duplicate_header_positions_for_a_workbook(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "dup.xlsx"
    pd.DataFrame([[1, 9, 0]], columns=["a", "a", "y"]).to_excel(path, index=False)

    assert duplicate_header_positions(path) == {"a": [0, 1]}


@pytest.mark.parametrize("suffix", ["jsonl", "ndjson"])
def test_malformed_json_lines_names_input_file(tmp_path, suffix):
    path = tmp_path / f"broken.{suffix}"
    path.write_text('{"feature": 1, "target": 0}\n{broken}\n', encoding="utf-8")

    with pytest.raises(ValueError, match=path.name):
        read_dataset(path)
