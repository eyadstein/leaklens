"""The bounded-memory audit must return exactly what the in-memory path returns.

Every test here builds a dataset, writes it to disk, and compares the scale
engine's findings (and audit/missingness payloads) with the existing
detectors run on the same DataFrame.  The comparisons are multiset
comparisons of ``(severity, kind, column, detail, evidence)`` so ordering is
never part of the contract.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import leaklens.scale.audit as scale_audit
from leaklens.audit import audit
from leaklens.leakage import (
    dtype_drift,
    feature_overlap,
    group_overlap,
    group_risk,
    near_duplicate_overlap,
    scan,
    split_overlap,
    temporal_overlap,
)
from leaklens.missingness import audit_missingness
from leaklens.readers import read_dataset
from leaklens.scale import ScaleError, audit_large, describe_large
from leaklens.scale.budget import ResourceBudget
from leaklens.upload_guard import GuardLimits, describe_dataset

MIB = 1024 * 1024


def _key(finding):
    return (
        finding.severity,
        finding.kind,
        finding.column,
        finding.detail,
        tuple(finding.evidence),
    )


def _multiset(findings):
    return sorted(_key(finding) for finding in findings)


def _same(left, right):
    """Equality that treats NaN as equal to NaN (pandas emits NaN rates)."""
    if (
        isinstance(left, float)
        and isinstance(right, float)
        and math.isnan(left)
        and math.isnan(right)
    ):
        return True
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


def _write(frame, path):
    frame.to_csv(path, index=False)
    return path


def _budget(**overrides):
    values = {"chunk_rows": 53, "memory_bytes": 32 * MIB}
    values.update(overrides)
    return ResourceBudget(**values)


def _base(rows=300, seed=1):
    rng = np.random.default_rng(seed)
    target = rng.integers(0, 2, rows)
    return pd.DataFrame(
        {
            "uid": [f"u{index}" for index in range(rows)],
            "x": rng.normal(size=rows),
            "cat": [f"k{value}" for value in rng.integers(0, 8, rows)],
            "target": target,
        }
    )


def _plain(rows, seed):
    """No identifier column, so case/whitespace is the only difference."""
    rng = np.random.default_rng(seed)
    target = rng.integers(0, 2, rows)
    return pd.DataFrame(
        {
            "x": rng.normal(size=rows),
            "cat": [f"k{value}" for value in rng.integers(0, 8, rows)],
            "target": target,
        }
    )


def _rich(rows, seed):
    rng = np.random.default_rng(seed)
    target = rng.integers(0, 2, rows)
    frame = pd.DataFrame(
        {
            "row_id": [f"id{index:05d}" for index in range(rows)],
            "category": [f"y{label}_{index % 3}" for index, label in enumerate(target)],
            "leaky": target * 10 + rng.normal(0, 0.01, rows),
            "noise": rng.normal(size=rows),
            "flat": 1,
            "amount": np.round(rng.normal(100, 12, rows), 3),
            "when": pd.date_range("2024-01-01", periods=rows, freq="h").astype(str),
            "team": [f"t{value}" for value in rng.integers(0, 6, rows)],
            "target": target,
        }
    )
    frame.loc[rng.choice(rows, min(20, rows), replace=False), "amount"] = np.nan
    frame.loc[rng.choice(rows, min(10, rows), replace=False), "category"] = None
    return frame


def _expected(train, test=None, *, time_col=None, group_col=None, target="target"):
    findings = list(scan(train, target))
    if test is not None:
        findings += split_overlap(train, test)
        shared = feature_overlap(train, test, target)
        findings += shared
        if not shared:
            findings += near_duplicate_overlap(train, test, target)
        findings += dtype_drift(train, test)
        if time_col:
            findings += temporal_overlap(train, test, time_col)
    if group_col:
        findings += group_risk(train, group_col)
        if test is not None:
            findings += group_overlap(train, test, group_col)
    findings += audit_missingness(train, target, test=test, group=group_col).findings
    return findings


def _assert_parity(
    result, train, test=None, *, target="target", group_col=None, time_col=None
):
    expected = _expected(
        train, test, group_col=group_col, time_col=time_col, target=target
    )
    assert _multiset(result.findings) == _multiset(expected)
    want_audit = audit(train, target)
    if result.skipped.get("target_distribution"):
        want_audit.pop("target_distribution", None)
    assert _same(result.audit, want_audit)
    want_missing = audit_missingness(
        train, target, test=test, group=group_col
    ).to_dict()
    assert _same(result.missingness.to_dict(), want_missing)


@pytest.fixture()
def rich_train():
    return _rich(400, 7)


def test_train_and_test_audit_matches_in_memory(tmp_path, rich_train):
    train = rich_train
    test = _rich(100, 9)
    test["row_id"] = [f"z{index:05d}" for index in range(len(test))]
    train_path = _write(train, tmp_path / "train.csv")
    test_path = _write(test, tmp_path / "test.csv")
    result = audit_large(
        train_path,
        "target",
        _budget(),
        test_path=test_path,
        time_col="when",
        group_col="team",
    )
    _assert_parity(result, train, test, group_col="team", time_col="when")
    assert result.engine == "leaklens.scale"
    assert result.summary["rows"] == len(train)
    assert result.summary["files"] == 2
    assert result.skipped == {}


def _sentinel_split(rows, seed, missing_rate, prefix):
    rng = np.random.default_rng(seed)
    target = rng.integers(0, 2, rows)
    x = np.round(rng.normal(size=rows), 3).astype(object)
    x[rng.random(rows) < missing_rate] = "-"
    return pd.DataFrame(
        {
            "uid": [f"{prefix}{index}" for index in range(rows)],
            "x": x,
            "noise": rng.normal(size=rows),
            "target": target,
        }
    )


def test_declared_na_values_apply_to_train_and_test_passes(tmp_path):
    train_path = _write(_sentinel_split(500, 21, 0.10, "tr"), tmp_path / "train.csv")
    test_path = _write(_sentinel_split(300, 22, 0.60, "te"), tmp_path / "test.csv")
    expected_train = read_dataset(train_path, na_values="-")
    expected_test = read_dataset(test_path, na_values="-")
    assert expected_train["x"].isna().sum() > 0
    assert expected_test["x"].isna().sum() > 0

    result = audit_large(
        train_path,
        "target",
        _budget(),
        test_path=test_path,
        na_values="-",
    )
    _assert_parity(result, expected_train, expected_test)
    assert "missingness_split_shift" in {item.kind for item in result.findings}

    with pytest.raises(ScaleError) as exc:
        audit_large(train_path, "target", _budget(), na_values="")
    assert exc.value.kind == "input"


def test_single_file_audit_matches_in_memory(tmp_path, rich_train):
    path = _write(rich_train, tmp_path / "train.csv")
    result = audit_large(path, "target", _budget())
    _assert_parity(result, rich_train)
    assert result.summary["files"] == 1


def test_summary_reports_the_time_spent_in_each_phase(tmp_path, rich_train):
    path = _write(rich_train, tmp_path / "train.csv")
    result = audit_large(path, "target", _budget())
    timings = result.summary["timings"]
    assert {"probe", "ingest", "distinct", "categorical", "payload"} <= set(timings)
    assert all(seconds >= 0 for seconds in timings.values())
    # Marks are taken at boundaries inside the measured span, so they can only
    # account for less than the whole audit.
    assert sum(timings.values()) <= result.summary["duration_ms"] / 1000 + 0.5


def test_sampling_above_the_single_feature_bound_matches(tmp_path):
    rows = 25_000
    frame = _base(rows, seed=3)
    frame.loc[::97, "x"] = np.nan
    path = _write(frame, tmp_path / "big.csv")
    result = audit_large(path, "target", _budget(chunk_rows=1_000))
    _assert_parity(result, frame)
    assert result.summary["sample_rows"]["single_feature_leaks"] == 20_000


def test_a_categorical_column_without_signal_is_not_flagged(tmp_path):
    """Conditional entropy must be H(target | category), not its inverse."""
    rows = 2_000
    rng = np.random.default_rng(11)
    frame = pd.DataFrame(
        {
            "code": [f"g{value}" for value in rng.integers(0, 20, rows)],
            "x": rng.normal(size=rows),
            "target": rng.integers(0, 2, rows),
        }
    )
    path = _write(frame, tmp_path / "independent.csv")
    result = audit_large(path, "target", _budget())
    flagged = [
        item for item in result.findings if item.kind == "categorical_target_leakage"
    ]
    assert flagged == []
    _assert_parity(result, frame)


def test_a_categorical_column_that_determines_the_target_is_flagged(tmp_path):
    rows = 2_000
    rng = np.random.default_rng(12)
    code = rng.integers(0, 20, rows)
    frame = pd.DataFrame(
        {
            "code": [f"g{value}" for value in code],
            "x": rng.normal(size=rows),
            "target": code % 2,
        }
    )
    path = _write(frame, tmp_path / "deterministic.csv")
    result = audit_large(path, "target", _budget())
    flagged = [
        item for item in result.findings if item.kind == "categorical_target_leakage"
    ]
    assert [item.column for item in flagged] == ["code"]
    _assert_parity(result, frame)


def test_every_candidate_is_folded_from_the_ingest_pass(tmp_path, monkeypatch):
    """One parse however many candidates; every one still evaluated exactly."""
    rows = 600
    rng = np.random.default_rng(21)
    code = rng.integers(0, 20, rows)
    frame = pd.DataFrame(
        {
            "code": [f"g{value}" for value in code],
            "region": [f"r{value}" for value in rng.integers(0, 15, rows)],
            "channel": [f"c{value}" for value in rng.integers(0, 30, rows)],
            "x": rng.normal(size=rows),
            "target": code % 2,
        }
    )
    path = _write(frame, tmp_path / "candidates.csv")
    passes = []
    real = scale_audit.iter_chunks

    def counting(*args, **kwargs):
        passes.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(scale_audit, "iter_chunks", counting)
    result = audit_large(path, "target", _budget())
    assert len(passes) == 1
    flagged = [
        item.column
        for item in result.findings
        if item.kind == "categorical_target_leakage"
    ]
    assert flagged == ["code"]
    _assert_parity(result, frame)
    again = audit_large(path, "target", _budget())
    assert [item.column for item in again.findings] == [
        item.column for item in result.findings
    ]
    assert _multiset(again.findings) == _multiset(result.findings)


def test_a_candidate_beside_a_null_target_matches(tmp_path):
    """A null target is its own class, and must not shrink the candidate pass."""
    rows = 600
    rng = np.random.default_rng(22)
    code = rng.integers(0, 20, rows)
    target = pd.Series(code % 2, dtype=float)
    target[rng.choice(rows, 40, replace=False)] = np.nan
    frame = pd.DataFrame(
        {
            "code": [f"g{value}" for value in code],
            "x": rng.normal(size=rows),
            "target": target,
        }
    )
    path = _write(frame, tmp_path / "null-target.csv")
    result = audit_large(path, "target", _budget())
    _assert_parity(result, frame)
    assert result.skipped == {}


def test_null_target_rows_match(tmp_path):
    frame = _base(600, seed=4)
    frame.loc[np.arange(0, 600, 7), "target"] = np.nan
    path = _write(frame, tmp_path / "nulls.csv")
    result = audit_large(path, "target", _budget())
    _assert_parity(result, frame)


def test_all_null_target_matches(tmp_path):
    frame = _base(60, seed=14)
    frame["target"] = np.nan
    path = _write(frame, tmp_path / "empty-target.csv")
    result = audit_large(path, "target", _budget())
    _assert_parity(result, frame)
    assert result.audit["target_distribution"] == {}
    assert math.isnan(result.audit["minority_rate"])


def test_dtype_drift_matches_in_memory(tmp_path):
    train = _base(120, seed=21)
    test = _base(40, seed=22)
    test["x"] = [f"v{index}" for index in range(len(test))]
    train_path = _write(train, tmp_path / "train.csv")
    test_path = _write(test, tmp_path / "test.csv")
    result = audit_large(
        train_path, "target", _budget(), test_path=test_path, time_col=None
    )
    _assert_parity(result, train, test)
    drift = [finding for finding in result.findings if finding.kind == "dtype_drift"]
    assert len(drift) == 1
    assert drift[0].column == "x" and drift[0].diagnostic is True
    assert str(train["x"].dtype) in drift[0].detail
    assert str(test["x"].dtype) in drift[0].detail


def test_extension_dtype_parity_matches_in_memory(tmp_path):
    pytest.importorskip("pyarrow")
    train = _base(120, seed=31)
    test = _base(40, seed=32)
    train["x"] = train["x"].round().astype("int64").astype("Int64")
    train_path = tmp_path / "train.parquet"
    test_path = tmp_path / "test.parquet"
    train.to_parquet(train_path, index=False)
    test.to_parquet(test_path, index=False)
    result = audit_large(train_path, "target", _budget(), test_path=test_path)
    _assert_parity(result, train, test)
    assert not [f for f in result.findings if f.kind == "dtype_drift"]


def test_conflicting_labels_across_the_split_match(tmp_path):
    train = _base(300, seed=5)
    test = train.iloc[:40].copy()
    # Same feature vector, opposite label: split_overlap sees nothing, so the
    # conflicting-label branch of feature_overlap is the only finding.
    test["target"] = 1 - test["target"]
    train_path = _write(train, tmp_path / "train.csv")
    test_path = _write(test, tmp_path / "test.csv")
    result = audit_large(train_path, "target", _budget(), test_path=test_path)
    _assert_parity(result, train, test)
    kinds = {finding.kind for finding in result.findings}
    assert "feature_overlap" in kinds


def test_trailing_dot_labels_are_not_conflicts_in_scale_path(tmp_path):
    train = _base(300, seed=11)
    train["target"] = train["target"].map({0: "no", 1: "yes"})
    test = train.iloc[:40].copy()
    test["target"] = test["target"] + "."
    train_path = _write(train, tmp_path / "train.csv")
    test_path = _write(test, tmp_path / "test.csv")
    result = audit_large(train_path, "target", _budget(), test_path=test_path)
    _assert_parity(result, train, test)
    overlap = [
        finding for finding in result.findings if finding.kind == "feature_overlap"
    ]
    assert overlap and all(finding.severity == "medium" for finding in overlap)


def test_near_duplicates_match(tmp_path):
    train = _plain(300, seed=6)
    train["cat"] = train["cat"].str.upper()
    test = train.iloc[:60].copy()
    # Case differs, so feature_overlap misses these rows and the normalised
    # near-duplicate detector is the one that must fire.
    test["cat"] = test["cat"].str.lower()
    train_path = _write(train, tmp_path / "train.csv")
    test_path = _write(test, tmp_path / "test.csv")
    result = audit_large(train_path, "target", _budget(), test_path=test_path)
    _assert_parity(result, train, test)
    assert any(finding.kind == "near_duplicate_overlap" for finding in result.findings)


def test_no_shared_columns_matches(tmp_path):
    train = _base(120, seed=7)
    test = pd.DataFrame({"other": range(30), "target": [0, 1] * 15})
    train_path = _write(train, tmp_path / "train.csv")
    test_path = _write(test, tmp_path / "test.csv")
    result = audit_large(train_path, "target", _budget(), test_path=test_path)
    _assert_parity(result, train, test)
    assert result.skipped["feature_overlap"] == "no shared feature columns"


def test_duplicate_rows_across_chunk_boundaries_are_exact(tmp_path):
    frame = _base(400, seed=9)
    frame = pd.concat([frame, frame.iloc[:150]], ignore_index=True)
    frame.loc[frame.index % 11 == 0, "cat"] = None
    frame.loc[frame.index % 13 == 0, "x"] = np.nan
    path = _write(frame, tmp_path / "dupes.csv")
    result = audit_large(path, "target", _budget(chunk_rows=17))
    _assert_parity(result, frame)
    assert result.audit["duplicate_rows"] == int(frame.duplicated().sum())


def test_high_cardinality_target_is_reported_not_silent(tmp_path):
    frame = _base(12_000, seed=10)
    frame["target"] = np.arange(len(frame))
    frame["x"] = np.arange(len(frame), dtype=float)
    path = _write(frame, tmp_path / "wide.csv")
    result = audit_large(path, "target", _budget(chunk_rows=2_000))
    assert "target_distribution" not in result.audit
    assert "target_distribution" in result.skipped
    # minority_rate stays exact: every class has one row.
    assert result.audit["minority_rate"] == pytest.approx(1 / len(frame), abs=1e-6)


def test_jsonl_and_parquet_match_csv(tmp_path):
    frame = _base(700, seed=13)
    csv_path = _write(frame, tmp_path / "data.csv")
    expected = _multiset(scan(frame, "target"))
    jsonl_path = tmp_path / "data.jsonl"
    frame.to_json(jsonl_path, orient="records", lines=True)
    for path in (jsonl_path, csv_path):
        result = audit_large(path, "target", _budget(chunk_rows=64))
        assert _multiset(result.findings) == expected
    pytest.importorskip("pyarrow")
    parquet_path = tmp_path / "data.parquet"
    frame.to_parquet(parquet_path, index=False)
    result = audit_large(parquet_path, "target", _budget(chunk_rows=64))
    assert _multiset(result.findings) == expected


def test_describe_large_matches_describe_dataset(tmp_path, rich_train):
    path = _write(rich_train, tmp_path / "train.csv")
    described = describe_large(path, _budget())
    # Compare against the frame the file actually yields: read_csv can land one
    # ulp away from the written float, and both engines read the file, not the
    # frame it was written from.
    expected = describe_dataset(pd.read_csv(path), GuardLimits())
    assert described["rows"] == expected["rows"]
    assert described["columns"] == expected["columns"]
    assert described["preview"] == expected["preview"]
    assert described["target_candidates"] == expected["target_candidates"]


def test_progress_reaches_the_row_count(tmp_path, rich_train):
    path = _write(rich_train, tmp_path / "train.csv")
    seen = []
    audit_large(
        path, "target", _budget(), progress=lambda rows, done: seen.append(rows)
    )
    assert seen and seen[-1] == len(rich_train)


def test_budgets_refuse_oversized_inputs(tmp_path):
    frame = _base(200, seed=15)
    path = _write(frame, tmp_path / "train.csv")
    with pytest.raises(ScaleError) as exc:
        audit_large(path, "target", _budget(max_rows=10))
    assert exc.value.kind == "input" and "rows" in exc.value.message

    wide = _base(50, seed=16)
    wide_path = _write(wide, tmp_path / "wide.csv")
    with pytest.raises(ScaleError) as exc:
        audit_large(wide_path, "target", _budget(max_columns=2))
    assert exc.value.kind == "input" and "columns" in exc.value.message

    with pytest.raises(ScaleError) as exc:
        audit_large(path, "target", _budget(temp_bytes=64 * MIB))
    assert exc.value.kind == "disk" and "temporary space" in exc.value.message


def test_per_file_and_combined_limits_are_separate(tmp_path):
    # Two files of ~2.4 MiB each, so half of one still clears the 1 MiB floor
    # the budget constructor enforces.
    payload = "a,b,target\n" + "1,2,0\n" * 400_000
    train = tmp_path / "train.csv"
    train.write_text(payload)
    test = tmp_path / "test.csv"
    test.write_text(payload)
    with pytest.raises(ScaleError) as exc:
        audit_large(train, "target", _budget(max_bytes=train.stat().st_size // 2))
    assert exc.value.kind == "input" and "per-file limit" in exc.value.message
    budget = _budget(max_total_bytes=MIB)
    with pytest.raises(ScaleError) as exc:
        audit_large(train, "target", budget, test_path=test)
    assert exc.value.kind == "input" and "combined limit" in exc.value.message


def test_missing_columns_raise_input_errors(tmp_path, rich_train):
    path = _write(rich_train, tmp_path / "train.csv")
    with pytest.raises(ScaleError) as exc:
        audit_large(path, "nope", _budget())
    assert exc.value.kind == "input" and "target column" in exc.value.message
    with pytest.raises(ScaleError) as exc:
        audit_large(path, "target", _budget(), time_col="nope")
    assert exc.value.kind == "input" and "time column" in exc.value.message


def test_unstreamable_and_misparsed_files_are_named(tmp_path, rich_train):
    json_path = tmp_path / "data.json"
    rich_train.to_json(json_path, orient="records")
    with pytest.raises(ScaleError) as exc:
        audit_large(json_path, "target", _budget())
    assert exc.value.kind == "format" and "streaming engine" in exc.value.message

    semicolon = tmp_path / "semi.csv"
    semicolon.write_text("a;b;target\n1;2;0\n3;4;1\n")
    with pytest.raises(ScaleError) as exc:
        audit_large(semicolon, "target", _budget())
    assert exc.value.kind == "format" and "separated" in exc.value.message


def test_single_column_csv_is_accepted(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("target\n" + "0\n1\n0\n1\n")
    result = audit_large(path, "target", _budget())
    assert result.audit["rows"] == 4
    assert result.audit["cols"] == 1


def test_cancellation_raises_and_removes_the_workspace(tmp_path, rich_train):
    path = _write(rich_train, tmp_path / "train.csv")
    before = set(Path(tempfile.gettempdir()).glob("leaklens-scale-*"))
    from leaklens.scale.budget import CancelToken

    token = CancelToken()
    calls = []

    def progress(rows, done):
        calls.append(rows)
        if len(calls) == 1:
            token.cancel()

    with pytest.raises(ScaleError) as exc:
        audit_large(
            path, "target", _budget(chunk_rows=10), token=token, progress=progress
        )
    assert exc.value.kind == "cancelled"
    after = set(Path(tempfile.gettempdir()).glob("leaklens-scale-*"))
    assert after == before


def test_workspace_is_removed_after_success(tmp_path, rich_train):
    path = _write(rich_train, tmp_path / "train.csv")
    before = set(Path(tempfile.gettempdir()).glob("leaklens-scale-*"))
    audit_large(path, "target", _budget())
    after = set(Path(tempfile.gettempdir()).glob("leaklens-scale-*"))
    assert after == before


def test_describe_large_reports_limits_and_preview(tmp_path, rich_train):
    path = _write(rich_train, tmp_path / "train.csv")
    described = describe_large(path, _budget())
    assert described["limits"]["chunk_rows"] == 53
    assert len(described["preview"]) == 5
    assert {item["name"] for item in described["columns"]} == set(rich_train.columns)


def test_repeated_runs_are_deterministic(tmp_path, rich_train):
    path = _write(rich_train, tmp_path / "train.csv")
    first = audit_large(path, "target", _budget())
    second = audit_large(path, "target", _budget())
    assert _multiset(first.findings) == _multiset(second.findings)
    assert _same(first.audit, second.audit)
    assert _same(first.missingness.to_dict(), second.missingness.to_dict())
    assert first.skipped == second.skipped


def test_field_and_record_limits_are_enforced_before_parsing(tmp_path):
    path = tmp_path / "train.csv"
    path.write_text(
        "uid,blob,target\n" + "".join(f"u{i},{'x' * 2000},0\n" for i in range(30)),
        encoding="utf-8",
    )
    with pytest.raises(ScaleError) as exc:
        audit_large(path, "target", _budget(max_field_bytes=1024))
    assert exc.value.kind == "input" and "field limit" in exc.value.message
    with pytest.raises(ScaleError) as exc:
        describe_large(path, _budget(max_field_bytes=1024))
    assert exc.value.kind == "input" and "field limit" in exc.value.message

    wide = tmp_path / "wide.csv"
    header = ",".join(["uid"] + [f"c{i}" for i in range(60)] + ["target"])
    row = ",".join(["u"] + ["x" * 100] * 60 + ["0"])
    wide.write_text(header + "\n" + "\n".join([row] * 20) + "\n", encoding="utf-8")
    with pytest.raises(ScaleError) as exc:
        audit_large(
            wide,
            "target",
            _budget(max_field_bytes=4096, max_record_bytes=4096),
        )
    assert exc.value.kind == "input" and "record limit" in exc.value.message


def test_memory_and_disk_failures_keep_the_resource_vocabulary(
    tmp_path, rich_train, monkeypatch
):
    path = _write(rich_train, tmp_path / "train.csv")

    def boom(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr("leaklens.scale.audit.probe", boom)
    with pytest.raises(ScaleError) as exc:
        audit_large(path, "target", _budget())
    assert exc.value.kind == "memory"
    with pytest.raises(ScaleError) as exc:
        describe_large(path, _budget())
    assert exc.value.kind == "memory"

    import errno

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "no space left")

    monkeypatch.setattr("leaklens.scale.audit.probe", full)
    with pytest.raises(ScaleError) as exc:
        audit_large(path, "target", _budget())
    assert exc.value.kind == "disk" and "disk space" in exc.value.message


def test_memory_admission_refuses_a_budget_per_machine(
    tmp_path, rich_train, monkeypatch
):
    path = _write(rich_train, tmp_path / "train.csv")
    monkeypatch.setattr("leaklens.scale.budget.total_memory_bytes", lambda: 40 * MIB)
    with pytest.raises(ScaleError) as exc:
        audit_large(path, "target", _budget())
    assert exc.value.kind == "memory"
    assert "three quarters" in exc.value.message
