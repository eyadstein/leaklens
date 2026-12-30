import json

import numpy as np
import pandas as pd
import pytest

from leaklens.cli import main
from leaklens.leakage import (
    Finding,
    dtype_drift,
    scan,
    score,
    split_overlap,
    temporal_overlap,
)


def _df(n=600, seed=0):
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    y = (x + r.normal(scale=1.5, size=n) > 0).astype(int)
    return pd.DataFrame({"x": x, "noise": r.normal(size=n), "y": y})


def test_clean_has_no_high():
    assert not [f for f in scan(_df(), "y") if f.severity == "high"]


def test_target_leak_detected():
    d = _df()
    d["leak"] = d["y"] * 2.0
    assert any(f.column == "leak" and f.severity == "high" for f in scan(d, "y"))


def test_id_like_detected():
    d = _df()
    d["uid"] = [f"u{i}" for i in range(len(d))]
    assert any(f.kind == "id_like" for f in scan(d, "y"))


def test_unique_numeric_measurement_is_not_id_like():
    d = _df()
    d["score"] = np.arange(len(d), dtype=np.int64) * 3
    assert not [f for f in scan(d, "y") if f.kind == "id_like"]


def test_unique_float_measurement_is_not_id_like():
    d = _df()
    d["price"] = np.arange(len(d)) * 1.5
    assert not [f for f in scan(d, "y") if f.kind == "id_like"]


def test_timestamp_counter_is_not_id_like():
    d = _df()
    d["epoch_seconds"] = np.arange(len(d), dtype=np.int64) * 60 + 1_700_000_000
    assert not [f for f in scan(d, "y") if f.kind == "id_like"]


def test_declared_time_column_is_not_id_like():
    d = _df()
    d["when"] = pd.date_range("2024-01-01", periods=len(d), freq="h").astype(str)
    # The caller declared the role, so a string timestamp is not an identifier.
    assert not [f for f in scan(d, "y", exclude=("when",)) if f.kind == "id_like"]
    # Without the declaration the same column is still reported, so the
    # exclusion is scoped to what the caller declared.
    assert any(f.kind == "id_like" and f.column == "when" for f in scan(d, "y"))


@pytest.mark.parametrize("name", ["when", "signed_up_at", "event_ts", "created_at"])
def test_any_declared_time_column_name_is_excluded_from_id_like(name):
    d = _df()
    d[name] = pd.date_range("2024-01-01", periods=len(d), freq="h").astype(str)
    d["reference"] = [f"r{i}" for i in range(len(d))]
    flagged = {f.column for f in scan(d, "y", exclude=(name,)) if f.kind == "id_like"}
    # The declared column is exempt; a different unique string is still one.
    assert flagged == {"reference"}


@pytest.mark.parametrize(
    "name",
    ["customer_id", "uuid", "guid", "key", "index", "idx", "row_id", "row"],
)
def test_numeric_identifier_names_stay_id_like(name):
    d = _df()
    d[name] = np.arange(len(d), dtype=np.int64)
    fs = [f for f in scan(d, "y") if f.kind == "id_like"]
    assert fs and fs[0].column == name and fs[0].severity == "medium"


def test_string_id_detail_states_evidence_only():
    d = _df()
    d["uid"] = [f"u{i}" for i in range(len(d))]
    detail = next(f for f in scan(d, "y") if f.kind == "id_like").detail
    assert "100.0% unique values" in detail and "one value per row" in detail
    assert "likely an identifier" not in detail


def test_numeric_id_detail_names_the_name_evidence():
    d = _df()
    d["customer_id"] = np.arange(len(d), dtype=np.int64)
    detail = next(f for f in scan(d, "y") if f.kind == "id_like").detail
    assert "identifier-like name" in detail


def test_split_overlap():
    d = _df()
    assert split_overlap(d.iloc[:400], d.iloc[300:])


def test_dtype_drift_reports_numeric_object_mismatch_as_diagnostic():
    train = pd.DataFrame({"x": pd.Series([1, 2, 3], dtype="int64"), "y": [0, 1, 0]})
    test = pd.DataFrame(
        {"x": pd.Series(["v1", "v2", "v3"], dtype="object"), "y": [0, 1, 0]}
    )
    findings = dtype_drift(train, test)
    assert len(findings) == 1
    finding = findings[0]
    assert finding.kind == "dtype_drift"
    assert finding.column == "x"
    assert finding.severity == "low"
    assert finding.diagnostic is True
    assert "int64" in finding.detail and "object" in finding.detail
    assert score(findings) == 100
    evidence = finding.to_dict()["evidence"][0]
    assert evidence["source"] == "split"
    assert evidence["location"] == "x"
    assert evidence["observed"] == "train=int64, test=object"


def test_dtype_drift_identical_dtypes_produce_no_finding():
    train = pd.DataFrame({"x": [1, 2], "label": ["a", "b"]})
    test = pd.DataFrame({"x": [3, 4], "label": ["c", "d"]})
    assert dtype_drift(train, test) == []


def test_dtype_drift_accepts_integer_widths_as_equivalent():
    train = pd.DataFrame({"x": pd.Series([1, 2], dtype="int64")})
    test = pd.DataFrame({"x": pd.Series([3, 4], dtype="int32")})
    assert dtype_drift(train, test) == []


def test_dtype_drift_ignores_numeric_widening():
    train = pd.DataFrame({"x": pd.Series([1, 2], dtype="int64")})
    test = pd.DataFrame({"x": pd.Series([3.0, 4.0], dtype="float64")})
    assert dtype_drift(train, test) == []


def test_dtype_drift_accepts_nullable_numeric_as_equivalent():
    train = pd.DataFrame({"x": pd.Series([1, 2], dtype="Int64")})
    test = pd.DataFrame({"x": pd.Series([3, 4], dtype="int64")})
    assert dtype_drift(train, test) == []


def test_dtype_drift_reports_bool_against_numeric():
    train = pd.DataFrame({"x": [True, False]})
    test = pd.DataFrame({"x": [0, 1]})
    findings = dtype_drift(train, test)
    assert len(findings) == 1
    assert findings[0].column == "x"
    assert "bool" in findings[0].detail and "int64" in findings[0].detail


def test_dtype_drift_accepts_bool_and_nullable_bool_as_equivalent():
    train = pd.DataFrame({"x": [True, False]})
    test = pd.DataFrame({"x": pd.Series([True, False], dtype="boolean")})
    assert dtype_drift(train, test) == []


def test_dtype_drift_only_compares_shared_columns():
    train = pd.DataFrame({"x": [1, 2], "only_train": ["a", "b"]})
    test = pd.DataFrame({"x": [3, 4], "only_test": [1.5, 2.5]})
    assert dtype_drift(train, test) == []


def test_dtype_drift_is_deterministic_and_keeps_train_column_order():
    train = pd.DataFrame({"a": [1, 2], "b": [1, 2]})
    test = pd.DataFrame({"b": ["x", "y"], "a": ["1", "2"]})
    first = [finding.to_dict() for finding in dtype_drift(train, test)]
    second = [finding.to_dict() for finding in dtype_drift(train, test)]
    assert first == second
    assert [finding["column"] for finding in first] == ["a", "b"]


def test_cli_reports_dtype_drift_without_failing_the_gate(tmp_path, capsys):
    rng = np.random.default_rng(0)
    n = 80
    train = pd.DataFrame({"x": rng.integers(1000, 2000, n), "y": rng.integers(0, 2, n)})
    test = pd.DataFrame(
        {"x": [f"v{index}" for index in range(n)], "y": rng.integers(0, 2, n)}
    )
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    assert (
        main(
            [
                str(train_path),
                "--test",
                str(test_path),
                "--target",
                "y",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    drift = [item for item in payload["findings"] if item["kind"] == "dtype_drift"]
    assert len(drift) == 1
    assert drift[0]["column"] == "x"
    assert drift[0]["diagnostic"] is True
    test_dtype = str(pd.read_csv(test_path)["x"].dtype)
    assert "int64" in drift[0]["detail"] and test_dtype in drift[0]["detail"]
    assert payload["trust_score"] == 100


def test_cli_silent_when_train_and_test_dtypes_match(tmp_path, capsys):
    rng = np.random.default_rng(1)
    n = 80
    train = pd.DataFrame({"x": rng.integers(1000, 2000, n), "y": rng.integers(0, 2, n)})
    test = pd.DataFrame({"x": rng.integers(3000, 4000, n), "y": rng.integers(0, 2, n)})
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    assert (
        main(
            [
                str(train_path),
                "--test",
                str(test_path),
                "--target",
                "y",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert not [item for item in payload["findings"] if item["kind"] == "dtype_drift"]


def test_temporal_overlap():
    tr = pd.DataFrame({"t": pd.date_range("2024-02-01", periods=10)})
    te = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=10)})
    assert temporal_overlap(tr, te, "t")
    assert not temporal_overlap(te, tr, "t")


def test_temporal_overlap_mixed_awareness():
    """A tz-aware export and a naive export must be comparable, not raise."""
    tr = pd.DataFrame({"t": ["2024-01-01T00:00:00+00:00", "2024-01-05T00:00:00+00:00"]})
    te = pd.DataFrame({"t": ["2024-01-02T00:00:00", "2024-01-06T00:00:00"]})
    fs = temporal_overlap(tr, te, "t")
    assert fs and fs[0].kind == "temporal_leakage"
    assert fs[0].severity == "high"


def test_temporal_overlap_compares_instants_not_clock_text():
    """02:00+02:00 is 00:00Z, before the test window; naive text would say overlap."""
    tr = pd.DataFrame({"t": ["2024-01-01T02:00:00+02:00"]})
    te = pd.DataFrame({"t": ["2024-01-01T01:00:00+00:00"]})
    assert temporal_overlap(tr, te, "t") == []


def test_temporal_overlap_coerces_unparseable_values():
    tr = pd.DataFrame({"t": ["2025-01-01", "not-a-date"]})
    te = pd.DataFrame({"t": ["2025-01-02", "also-bad"]})
    assert temporal_overlap(tr, te, "t") == []


def test_temporal_overlap_all_nat_is_empty():
    tr = pd.DataFrame({"t": ["not-a-date", "junk"]})
    te = pd.DataFrame({"t": ["junk", "more junk"]})
    assert temporal_overlap(tr, te, "t") == []


def test_temporal_overlap_keeps_naive_rendering():
    """Both columns naive: the message must stay naive (no synthetic UTC offset)."""
    tr = pd.DataFrame({"t": pd.date_range("2024-02-01", periods=3)})
    te = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=3)})
    detail = temporal_overlap(tr, te, "t")[0].detail
    assert "2024-02-03" in detail and "2024-01-01" in detail
    assert "+00:00" not in detail


def test_cli_mixed_timezone_reports_finding_without_traceback(tmp_path):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    pd.DataFrame(
        {
            "t": ["2024-01-01T00:00:00+00:00", "2024-01-05T00:00:00+00:00"],
            "v": [1, 3],
            "y": [0, 1],
        }
    ).to_csv(train, index=False)
    pd.DataFrame(
        {"t": ["2024-01-02T00:00:00", "2024-01-06T00:00:00"], "v": [4, 6], "y": [0, 1]}
    ).to_csv(test, index=False)
    # exit 1 because the high temporal finding is real, not because of a traceback
    assert main([str(train), "--test", str(test), "--target", "y", "--time", "t"]) == 1


def test_cli_offset_aware_pair_without_overlap_exits_clean(tmp_path):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    pd.DataFrame(
        {
            "t": ["2024-01-01T02:00:00+02:00", "2024-01-02T02:00:00+02:00"],
            "v": [1, 3],
            "y": [0, 1],
        }
    ).to_csv(train, index=False)
    pd.DataFrame(
        {
            "t": ["2024-01-03T00:00:00+00:00", "2024-01-04T00:00:00+00:00"],
            "v": [4, 6],
            "y": [0, 1],
        }
    ).to_csv(test, index=False)
    assert main([str(train), "--test", str(test), "--target", "y", "--time", "t"]) == 0


def test_cli_declared_time_column_is_not_reported_as_an_identifier(tmp_path, capsys):
    d = _df()
    d["when"] = pd.date_range("2024-01-01", periods=len(d), freq="h").astype(str)
    path = tmp_path / "d.csv"
    d.to_csv(path, index=False)
    assert main([str(path), "--target", "y", "--time", "when"]) == 0
    assert "id_like :: when" not in capsys.readouterr().out


def test_cli_declared_time_column_keeps_temporal_findings(tmp_path, capsys):
    # Excluding the declared time column from the identifier probe must not
    # remove the temporal check itself.
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    n = 60
    pd.DataFrame(
        {
            "signed_up_at": pd.date_range("2024-01-01", periods=n, freq="h").astype(
                str
            ),
            "x": np.arange(n, dtype=float),
            "y": [0, 1] * (n // 2),
        }
    ).to_csv(train, index=False)
    pd.DataFrame(
        {
            "signed_up_at": pd.date_range("2024-01-02", periods=n, freq="h").astype(
                str
            ),
            "x": np.arange(n, dtype=float),
            "y": [0, 1] * (n // 2),
        }
    ).to_csv(test, index=False)

    assert (
        main(
            [str(train), "--test", str(test), "--target", "y", "--time", "signed_up_at"]
        )
        == 1
    )
    out = capsys.readouterr().out
    assert "temporal_leakage" in out
    assert "id_like :: signed_up_at" not in out


def test_cli_unknown_target_column_exits_two_without_a_traceback(tmp_path, capsys):
    path = tmp_path / "d.csv"
    pd.DataFrame({"x": [1, 2, 3], "y": [0, 1, 0]}).to_csv(path, index=False)
    assert main([str(path), "--target", "nope"]) == 2
    err = capsys.readouterr().err
    assert "target column 'nope' not found" in err
    assert "Traceback" not in err


def test_cli_empty_target_column_exits_two(tmp_path, capsys):
    path = tmp_path / "d.csv"
    pd.DataFrame({"x": [1, 2, 3], "y": [None, None, None]}).to_csv(path, index=False)
    assert main([str(path), "--target", "y"]) == 2
    err = capsys.readouterr().err
    assert "target column 'y' has no values" in err
    assert "Traceback" not in err


def test_cli_empty_target_in_test_file_is_not_a_label_conflict(tmp_path, capsys):
    # An unlabelled test file must not turn every overlap into a conflict and
    # fail the gate; the overlap is still reported, without the label claim.
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    pd.DataFrame({"x": [1, 1, 2, 2], "y": [0, 0, 1, 1]}).to_csv(train, index=False)
    pd.DataFrame({"x": [1, 2], "y": [None, None]}).to_csv(test, index=False)

    assert main([str(train), "--test", str(test), "--target", "y"]) == 0
    out = capsys.readouterr().out
    assert "different label" not in out


def test_cli_unknown_time_column_exits_two_in_either_file(tmp_path, capsys):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    pd.DataFrame({"t": ["2024-01-01", "2024-01-02"], "y": [0, 1]}).to_csv(
        train, index=False
    )
    pd.DataFrame({"t": ["2024-01-03", "2024-01-04"], "y": [0, 1]}).to_csv(
        test, index=False
    )
    assert main([str(train), "--target", "y", "--time", "nope"]) == 2
    assert "time column 'nope' not found" in capsys.readouterr().err

    pd.DataFrame({"o": [1, 2], "y": [0, 1]}).to_csv(test, index=False)
    assert main([str(train), "--test", str(test), "--target", "y", "--time", "t"]) == 2
    assert f"not found in {test}" in capsys.readouterr().err


def test_cli_missing_dataset_exits_two_without_a_traceback(tmp_path, capsys):
    missing = tmp_path / "nope.csv"
    assert main([str(missing), "--target", "y"]) == 2
    err = capsys.readouterr().err
    assert "cannot read dataset" in err
    assert str(missing) in err
    assert "Traceback" not in err


def test_cli_missing_test_dataset_exits_two(tmp_path, capsys):
    train = tmp_path / "train.csv"
    pd.DataFrame({"v": [1, 2], "y": [0, 1]}).to_csv(train, index=False)
    absent = tmp_path / "absent.csv"
    assert main([str(train), "--test", str(absent), "--target", "y"]) == 2
    err = capsys.readouterr().err
    assert "cannot read dataset" in err and str(absent) in err


def test_cli_unreadable_dataset_exits_two(tmp_path, capsys):
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    assert main([str(empty), "--target", "y"]) == 2
    err = capsys.readouterr().err
    assert "cannot read dataset" in err
    assert "Traceback" not in err


def test_cli_streaming_missing_dataset_exits_two(tmp_path, capsys):
    train = tmp_path / "train.csv"
    pd.DataFrame({"v": [1, 2], "y": [0, 1]}).to_csv(train, index=False)
    missing = tmp_path / "nope.csv"

    assert main([str(missing), "--target", "y", "--stream", "always"]) == 2
    assert "cannot read dataset" in capsys.readouterr().err

    argv = [str(train), "--target", "y", "--stream", "always"]
    assert main([*argv, "--test", str(missing)]) == 2
    err = capsys.readouterr().err
    assert "cannot read dataset" in err and str(missing) in err


def test_score_and_cli(tmp_path):
    d = _df()
    d["leak"] = d["y"] * 2.0
    f = tmp_path / "d.csv"
    d.to_csv(f, index=False)
    assert score(scan(d, "y")) < 100
    assert main([str(f), "--target", "y"]) == 1


@pytest.mark.parametrize("severity", ["critical", "High", "", " info", "high "])
def test_a_finding_refuses_a_severity_outside_the_vocabulary(severity):
    """The severity decides the score and the exit gate; it cannot be a typo."""
    with pytest.raises(ValueError, match="high, medium or low"):
        Finding(severity, "target_leakage", "leak", "detail")


@pytest.mark.parametrize("severity", [None, 3, b"high", ["high"]])
def test_a_finding_refuses_a_non_string_severity(severity):
    with pytest.raises(ValueError, match="high, medium or low"):
        Finding(severity, "target_leakage", "leak", "detail")


def test_every_accepted_severity_keeps_its_weight_and_serialisation():
    findings = [
        Finding("high", "target_leakage", "a", "d"),
        Finding("medium", "id_like", "b", "d"),
        Finding("low", "parse_error", "c", "d"),
    ]

    assert score(findings) == 100 - 35 - 15 - 5
    assert [f.to_dict()["severity"] for f in findings] == ["high", "medium", "low"]
    assert all(len(f.fingerprint) == 64 for f in findings)


def test_diagnostics_stay_free_at_every_severity():
    assert score([Finding("high", "drift", "x", "d", diagnostic=True)]) == 100


def test_score_keeps_its_defensive_default_for_foreign_findings():
    class Foreign:
        severity = "critical"
        diagnostic = False

    assert score([Foreign()]) == 100


def test_single_feature_leaks_skips_uncrossvalidatable_columns(monkeypatch):
    """A column whose cross-validation raises must be skipped, not crash the scan."""
    from leaklens import leakage

    d = _df(n=600)
    real = leakage.cross_val_score
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:  # first candidate column raises
            raise ValueError("cannot fit")
        return real(*args, **kwargs)

    monkeypatch.setattr(leakage, "cross_val_score", flaky)
    findings = leakage.single_feature_leaks(d, "y", threshold=0.99)
    # Must not raise, and must still be able to run the remaining columns.
    assert isinstance(findings, list)


def test_id_like_carries_structured_evidence():
    d = _df()
    d["uid"] = [f"u{i}" for i in range(len(d))]
    finding = next(f for f in scan(d, "y") if f.kind == "id_like")
    evidence = finding.to_dict()["evidence"]
    assert evidence and evidence[0]["source"] == "data"
    assert evidence[0]["kind"] == "statistic"
    assert "unique values" in evidence[0]["observed"]
    assert evidence[0]["location"] == "uid"


def test_evidence_never_copies_a_raw_cell_value():
    d = _df()
    sentinel = "SENTINEL-9f3"
    d["account_id"] = [f"{sentinel}-{i}" for i in range(len(d))]
    blob = json.dumps([f.to_dict()["evidence"] for f in scan(d, "y")])
    assert sentinel not in blob
