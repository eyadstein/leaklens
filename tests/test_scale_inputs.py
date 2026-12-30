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


def test_extension_dtypes_survive_chunked_parquet_reading(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "data.parquet"
    frame = pd.DataFrame(
        {
            "a": pd.Series([1, 2, 3, 4], dtype="Int64"),
            "c": pd.Series(["u", "v", "u", "v"], dtype="category"),
            "s": pd.Series(["u", "v", "u", "v"], dtype="string"),
            "y": [0, 1, 0, 1],
        }
    )
    frame.to_parquet(path, index=False)
    budget = _budget(chunk_rows=2)
    schema = probe(path, budget)
    whole = read_dataset(path)
    assert list(schema.dtypes) == [str(dtype) for dtype in whole.dtypes]
    chunks = list(iter_chunks(path, schema, budget))
    assert [[str(dtype) for dtype in chunk.dtypes] for chunk in chunks] == [
        list(schema.dtypes),
        list(schema.dtypes),
    ]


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


def _scan(path, budget):
    from leaklens.scale.inputs import scan_record_limits

    return scan_record_limits(path, budget)


def test_record_scan_refuses_an_oversized_file_before_reading_it(tmp_path):
    csv = tmp_path / "big.csv"
    csv.write_text("a,b\n" + "1,2\n" * 400_000, encoding="utf-8")
    with pytest.raises(ScaleError) as exc:
        _scan(csv, _budget(max_bytes=1024 * 1024, max_field_bytes=1024))
    assert exc.value.kind == "input"
    assert "per-file limit" in exc.value.message


def test_a_missing_input_is_an_input_error_not_a_disk_error(tmp_path):
    with pytest.raises(ScaleError) as exc:
        _scan(tmp_path / "missing.csv", _budget())
    assert exc.value.kind == "input"
    assert "not found" in exc.value.message

    folder = tmp_path / "folder.csv"
    folder.mkdir()
    with pytest.raises(ScaleError) as exc:
        _scan(folder, _budget())
    assert exc.value.kind == "input"


def test_record_scan_ignores_quoted_delimiters_and_newlines(tmp_path):
    csv = _write_csv(
        tmp_path,
        'a,b\n"x,y",1\n"line one\nline two",2\n',
    )
    limits = _scan(csv, _budget())
    assert limits.field_bytes >= len('"line one\nline two"')
    assert limits.record_bytes >= len('"line one\nline two",2')


def test_record_scan_handles_doubled_quotes(tmp_path):
    csv = tmp_path / "quotes.csv"
    csv.write_bytes(b'a,b\n"he said ""hi""",1\n"plain",2\n')
    limits = _scan(csv, _budget())
    assert limits.field_bytes == len('"he said ""hi"""')
    assert limits.record_bytes == len('"he said ""hi""",1')


def test_record_scan_keeps_quote_runs_whole_across_blocks(tmp_path, monkeypatch):
    from leaklens.scale import inputs

    monkeypatch.setattr(inputs, "_SCAN_BLOCK", 9)
    # The third field's quote run starts exactly on a 9-byte block boundary.
    csv = tmp_path / "boundary.csv"
    csv.write_bytes(b'a,b\n"x","""quoted"""\n')
    limits = _scan(csv, _budget())
    assert limits.field_bytes == len('"""quoted"""')
    schema = probe(csv, _budget())
    frame = pd.concat(list(iter_chunks(csv, schema, _budget())))
    assert frame.iloc[0, 1] == '"quoted"'


def test_record_scan_rejects_an_implausible_quote_run(tmp_path, monkeypatch):
    from leaklens.scale import inputs

    monkeypatch.setattr(inputs, "_SCAN_BLOCK", 8)
    monkeypatch.setattr(inputs, "_QUOTE_RUN_CAP", 4)
    csv = tmp_path / "many.csv"
    csv.write_bytes(b"a,b\n" + b'"' * 16 + b"x\n")
    with pytest.raises(ScaleError) as exc:
        _scan(csv, _budget())
    assert exc.value.kind == "input"
    assert "quote" in exc.value.message


def test_record_scan_counts_jsonl_records_without_a_field_cap(tmp_path):
    long_value = "x" * 5000
    line = '{"a": "' + long_value + '"}'
    path = tmp_path / "data.jsonl"
    path.write_text('{"a": 1}\n' + line + "\n", encoding="utf-8")
    limits = _scan(path, _budget(max_field_bytes=1024, max_record_bytes=64 * 1024))
    assert limits.record_bytes >= len(line)


def test_record_scan_skips_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    frame = pd.DataFrame({"a": range(3)})
    path = tmp_path / "data.parquet"
    frame.to_parquet(path, index=False)
    assert _scan(path, _budget()).record_bytes == 0


def test_record_scan_refuses_an_oversized_field_without_leaking_content(tmp_path):
    marker = "S3CRET-CELL-CONTENT"  # noqa: S105 - test payload, not a credential
    csv = _write_csv(tmp_path, f"a,b\n{marker}{'x' * 2000},1\n")
    with pytest.raises(ScaleError) as exc:
        _scan(csv, _budget(max_field_bytes=1024))
    assert exc.value.kind == "input"
    assert "field limit" in exc.value.message
    assert marker not in exc.value.message


def test_record_scan_refuses_an_oversized_record(tmp_path):
    csv = _write_csv(tmp_path, "a,b\n" + ",".join(["x" * 100] * 30) + "\n")
    with pytest.raises(ScaleError) as exc:
        _scan(csv, _budget(max_field_bytes=1024, max_record_bytes=1024))
    assert exc.value.kind == "input"
    assert "record limit" in exc.value.message


def test_record_scan_refuses_a_record_larger_than_memory(tmp_path):
    # 33 MiB record: over the 32 MiB (minimum) working-memory budget.
    body = b"a,b\n" + b"x" * (33 * 1024 * 1024) + b",1\n"
    csv = tmp_path / "huge.csv"
    csv.write_bytes(body)
    with pytest.raises(ScaleError) as exc:
        _scan(
            csv,
            _budget(
                max_field_bytes=64 * 1024 * 1024,
                max_record_bytes=64 * 1024 * 1024,
                memory_bytes=32 * 1024 * 1024,
            ),
        )
    assert exc.value.kind == "memory"


def test_measured_record_size_shrinks_the_chunk(tmp_path):
    rows = ["a,b"] + [f"{i},{'x' * 40}" for i in range(9)]
    path = _write_csv(tmp_path, "\n".join(rows) + "\n")
    limits = _scan(path, _budget())
    schema = probe(
        path,
        _budget(memory_bytes=32 * 1024 * 1024, chunk_rows=100),
        record_bytes=limits.record_bytes,
    )
    # 32 MiB / 41-byte records is far above 100 rows, so the row ceiling wins.
    assert all(len(chunk) <= 100 for chunk in iter_chunks(path, schema, _budget()))

    # A 16 MiB measured record caps the chunk at 32 MiB / 16 MiB = 2 rows.
    wide = probe(
        path,
        _budget(memory_bytes=32 * 1024 * 1024, chunk_rows=100),
        record_bytes=16 * 1024 * 1024,
    )
    chunks = list(
        iter_chunks(path, wide, _budget(memory_bytes=32 * 1024 * 1024, chunk_rows=100))
    )
    assert max(len(chunk) for chunk in chunks) <= 2


def test_chunked_na_values_match_the_whole_file_parse(tmp_path):
    rows = ["a,b"] + [
        f"{'-' if index % 3 == 0 else index},{'NA' if index % 4 == 0 else f'v{index}'}"
        for index in range(10)
    ]
    path = _write_csv(tmp_path, "\n".join(rows) + "\n")
    budget = _budget(chunk_rows=3)
    schema = probe(path, budget, na_values="-", keep_default_na=False)
    chunks = list(
        iter_chunks(path, schema, budget, na_values="-", keep_default_na=False)
    )
    frame = pd.concat(chunks, ignore_index=True)
    whole = read_dataset(path, na_values="-", keep_default_na=False)
    pd.testing.assert_frame_equal(
        frame.reset_index(drop=True), whole.reset_index(drop=True)
    )
    assert frame["a"].isna().sum() == 4
    assert frame["b"].isna().sum() == 0
    assert frame["b"].tolist()[0] == "NA"


def test_streaming_refuses_na_declaration_for_non_csv_and_invalid_options(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"a": 1}\n{"a": "-"}\n', encoding="utf-8")
    with pytest.raises(ScaleError) as exc:
        probe(path, _budget(), na_values="-")
    assert exc.value.kind == "format"
    assert "CSV and TSV" in exc.value.message

    csv_path = _write_csv(tmp_path, "a,b\n1,2\n")
    with pytest.raises(ScaleError) as exc:
        probe(csv_path, _budget(), na_values="")
    assert exc.value.kind == "input"
    with pytest.raises(ScaleError) as exc:
        probe(csv_path, _budget(), keep_default_na="yes")
    assert exc.value.kind == "input"
    schema = probe(csv_path, _budget())
    with pytest.raises(ScaleError) as exc:
        list(iter_chunks(csv_path, schema, _budget(), na_values=""))
    assert exc.value.kind == "input"
