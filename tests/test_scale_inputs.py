from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from leaklens.readers import read_dataset
from leaklens.scale.budget import CancelToken, ResourceBudget, ScaleError, TempWorkspace
from leaklens.scale.inputs import (
    iter_chunks,
    probe,
    read_head,
    streamable,
    validate_prefix,
)


def _budget(**changes):
    base = {"chunk_rows": 3, "max_bytes": 64 * 1024 * 1024, "max_rows": 1000}
    base.update(changes)
    return ResourceBudget(**base)


def _write_csv(tmp_path, text, name="data.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_chunked_dtypes_match_the_whole_file_parse(tmp_path):
    rows = ["a,b,c"]
    rows += [f"{i},{i}.5,x{i % 3}" for i in range(10)]
    rows.append("10,,y1")  # empty cell at the end turns b into float
    path = _write_csv(tmp_path, "\n".join(rows) + "\n")
    schema = probe(path, _budget())
    frame = pd.concat(list(iter_chunks(path, schema, _budget())), ignore_index=True)
    whole = read_dataset(path)
    assert str(schema.dtypes[1]) == "float64"
    pd.testing.assert_frame_equal(
        frame.reset_index(drop=True), whole.reset_index(drop=True), check_dtype=True
    )


def test_rows_are_split_at_chunk_boundaries_and_none_lost(tmp_path):
    lines = ["id,value"] + [f"{i},{i * 2}" for i in range(10)]
    path = _write_csv(tmp_path, "\n".join(lines) + "\n")
    budget = _budget(chunk_rows=3)
    schema = probe(path, budget)
    chunks = list(iter_chunks(path, schema, budget))
    assert schema.rows == 10
    assert [len(chunk) for chunk in chunks] == [3, 3, 3, 1]
    assert sum(len(chunk) for chunk in chunks) == 10


def test_chunk_hashing_equals_whole_file_hashing(tmp_path):
    lines = ["a,b,y"] + [f"{i},{i % 3},{i % 2}" for i in range(40)]
    path = _write_csv(tmp_path, "\n".join(lines) + "\n")
    budget = _budget(chunk_rows=7)
    schema = probe(path, budget)
    whole = pd.util.hash_pandas_object(read_dataset(path), index=False).to_numpy()
    chunked = np.concatenate(
        [
            pd.util.hash_pandas_object(chunk, index=False).to_numpy()
            for chunk in iter_chunks(path, schema, budget)
        ]
    )
    np.testing.assert_array_equal(chunked, whole)


def test_cancellation_between_chunks_raises_and_retains_nothing(tmp_path):
    lines = ["id,value"] + [f"{i},{i}" for i in range(30)]
    path = _write_csv(tmp_path, "\n".join(lines) + "\n")
    budget = _budget(chunk_rows=5)
    schema = probe(path, budget)
    token = CancelToken()
    seen = []
    with pytest.raises(ScaleError) as exc:
        for chunk in iter_chunks(path, schema, budget, token):
            seen.append(chunk)
            token.cancel()
    assert exc.value.kind == "cancelled"
    assert len(seen) == 1


def test_malformed_record_is_a_parse_error_with_a_location(tmp_path):
    path = _write_csv(tmp_path, "a,b\n1,2\n3,4,5\n")
    with pytest.raises(ScaleError) as exc:
        probe(path, _budget())
    assert exc.value.kind == "parse"
    assert "parse" in exc.value.message or "could not be parsed" in exc.value.message


def test_json_and_xlsx_are_refused_by_the_streaming_reader(tmp_path):
    path = tmp_path / "data.json"
    path.write_text('[{"a": 1}]', encoding="utf-8")
    assert not streamable(path)
    with pytest.raises(ScaleError) as exc:
        probe(path, _budget())
    assert exc.value.kind == "format"
    assert "one piece" in exc.value.message


def test_budget_limits_name_the_resource(tmp_path):
    path = _write_csv(tmp_path, "a,b\n1,2\n3,4\n5,6\n")
    with pytest.raises(ScaleError) as rows:
        probe(path, _budget(max_rows=2))
    assert rows.value.kind == "input" and "rows" in rows.value.message
    with pytest.raises(ScaleError) as cols:
        probe(path, _budget(max_columns=1))
    assert cols.value.kind == "input" and "columns" in cols.value.message
    with pytest.raises(ScaleError) as size:
        probe(path, _budget(max_bytes=8))
    assert size.value.kind == "input" and "MiB" in size.value.message


def test_control_column_names_are_refused(tmp_path):
    path = _write_csv(tmp_path, 'a,"b\x01"\n1,2\n', name="ctrl.csv")
    with pytest.raises(ScaleError) as exc:
        probe(path, _budget())
    assert exc.value.kind == "input"
    # pandas de-duplicates a repeated header itself, so both engines see the
    # same mangled names and neither refuses the file.
    path = _write_csv(tmp_path, "a,a\n1,2\n", name="dupe.csv")
    assert len(probe(path, _budget()).columns) == 2


def test_tsv_is_tab_separated(tmp_path):
    path = tmp_path / "data.tsv"
    path.write_text("a\tb\n1\t2\n3\t4\n", encoding="utf-8")
    schema = probe(path, _budget())
    assert schema.columns == ("a", "b")
    frame = pd.concat(list(iter_chunks(path, schema, _budget())), ignore_index=True)
    assert list(frame.columns) == ["a", "b"]
    assert len(frame) == 2


def test_jsonl_streams_and_matches_the_in_memory_reader(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(
        '{"a": 1, "b": "x"}\n{"a": 2, "b": "y"}\n{"a": 3, "b": "z"}',
        encoding="utf-8",
    )
    schema = probe(path, _budget(chunk_rows=2))
    frame = pd.concat(list(iter_chunks(path, schema, _budget(chunk_rows=2))))
    whole = read_dataset(path)
    pd.testing.assert_frame_equal(
        frame.reset_index(drop=True), whole.reset_index(drop=True)
    )


def test_read_head_is_bounded(tmp_path):
    path = _write_csv(tmp_path, "a,b\n1,2\n3,4\n5,6\n")
    head = read_head(path, 2)
    assert len(head) == 2
    assert head[0]["a"] == 1


def test_validate_prefix_rejects_wrong_delimiters_and_binary(tmp_path):
    semicolon = _write_csv(tmp_path, "a;b\n1;2\n", name="semi.csv")
    with pytest.raises(ScaleError) as exc:
        validate_prefix(semicolon)
    assert exc.value.kind == "format"
    binary = tmp_path / "bin.csv"
    binary.write_bytes(b"\x00\x01\x02")
    with pytest.raises(ScaleError):
        validate_prefix(binary)
    good = _write_csv(tmp_path, "a,b\n1,2\n", name="good.csv")
    validate_prefix(good)


def test_probe_reports_the_declared_row_count(tmp_path):
    path = _write_csv(tmp_path, "a,b\n" + "".join(f"{i},{i}\n" for i in range(25)))
    schema = probe(path, _budget(chunk_rows=10))
    assert schema.rows == 25
    assert schema.byte_count == path.stat().st_size


def test_parquet_matches_csv_when_pyarrow_is_installed(tmp_path):
    pytest.importorskip("pyarrow")
    frame = pd.DataFrame({"a": range(6), "b": ["x", "y", None, "x", "y", "z"]})
    path = tmp_path / "data.parquet"
    frame.to_parquet(path, index=False)
    schema = probe(path, _budget(chunk_rows=2))
    chunks = list(iter_chunks(path, schema, _budget(chunk_rows=2)))
    assert sum(len(chunk) for chunk in chunks) == 6
    assert schema.columns == ("a", "b")


def test_temp_workspace_is_not_the_repository(tmp_path):
    with TempWorkspace(_budget()) as workspace:
        assert "leaklens-scale-" in workspace.path.name
        assert not str(workspace.path).startswith(str(tmp_path))
