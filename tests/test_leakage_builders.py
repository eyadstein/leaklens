"""The shared finding builders are the contract between the in-memory and
large-dataset engines.

Each builder was extracted from a detector, so these tests pin the exact
severity, kind, detail and evidence text that the detectors produced before the
extraction.  A drift here would silently change findings in one engine only.
"""

from __future__ import annotations

import pandas as pd
import pytest

from leaklens.leakage import (
    categorical_target_finding,
    dtype_drift_finding,
    feature_overlap_finding,
    group_overlap_finding,
    group_risk_finding,
    id_like_finding,
    near_duplicate_finding,
    split_overlap_finding,
    temporal_overlap_finding,
)


def _shape(finding):
    return {
        "severity": finding.severity,
        "kind": finding.kind,
        "column": finding.column,
        "detail": finding.detail,
        "evidence": [item.to_dict() for item in finding.evidence],
    }


def test_id_like_finding_numeric_and_text():
    numeric = _shape(id_like_finding("row_id", 1.0, True))
    assert numeric["severity"] == "medium"
    assert numeric["kind"] == "id_like"
    assert numeric["detail"] == (
        "100.0% unique values; identifier-like name and one value per row"
    )
    assert numeric["evidence"][0]["expected"] == (
        "below 98% unique values for a feature"
    )
    text = _shape(id_like_finding("email", 0.99, False))
    assert text["detail"] == "99.0% unique values; one value per row"


def test_categorical_target_finding_severity_threshold():
    high = _shape(categorical_target_finding("status", 0.95, 3, 120))
    assert high["severity"] == "high"
    assert high["detail"] == (
        "category almost determines target (entropy reduction=0.95, "
        "3 categories in 120 rows); the column likely encodes the target"
    )
    medium = _shape(categorical_target_finding("status", 0.85, 3, 120))
    assert medium["severity"] == "medium"


def test_split_overlap_finding():
    shape = _shape(split_overlap_finding(25, 100))
    assert shape["severity"] == "high"
    assert shape["detail"] == "25 test rows (25.0%) also appear in train"
    assert shape["evidence"][0]["observed"] == "25 of 100 test rows shared"


def test_temporal_overlap_finding():
    shape = _shape(temporal_overlap_finding("signup", "2024-06-01", "2024-01-01"))
    assert shape["severity"] == "high"
    assert shape["kind"] == "temporal_leakage"
    assert shape["detail"] == ("train extends to 2024-06-01 but test starts 2024-01-01")


def test_dtype_drift_finding_is_an_unscored_diagnostic():
    finding = dtype_drift_finding("x", "int64", "object")
    assert _shape(finding) == {
        "severity": "low",
        "kind": "dtype_drift",
        "column": "x",
        "detail": "dtype int64 in train but object in test",
        "evidence": [
            {
                "source": "split",
                "kind": "statistic",
                "description": "a shared column has a different dtype in train and test",
                "location": "x",
                "observed": "train=int64, test=object",
                "expected": "the same dtype in both splits",
            }
        ],
    }
    assert finding.diagnostic is True


def test_group_risk_finding():
    shape = _shape(group_risk_finding("customer_id", 0.82))
    assert shape["severity"] == "medium"
    assert shape["detail"] == (
        "82% of rows share a customer_id with other rows; a random split "
        "leaks entities, split by group"
    )


def test_group_overlap_finding():
    shape = _shape(group_overlap_finding("customer_id", 4, 30, 50))
    assert shape["severity"] == "high"
    assert shape["detail"] == (
        "4 customer_id values in both splits (60.0% of test rows)"
    )


@pytest.mark.parametrize(
    "conflicts, expected_severity",
    [(0, "medium"), (2, "high")],
)
def test_feature_overlap_finding_exact_path(conflicts, expected_severity):
    shape = _shape(
        feature_overlap_finding(
            shared=6,
            examined=50,
            total_test=50,
            total_train=50,
            sampled=False,
            conflicts=conflicts,
        )
    )
    assert shape["severity"] == expected_severity
    assert shape["kind"] == "feature_overlap"
    if conflicts:
        assert shape["detail"].startswith("2 test rows share a feature vector")
    else:
        assert shape["detail"].startswith(
            "6 test rows (12.0%) share an identical feature vector"
        )


def test_feature_overlap_finding_singular_row():
    shape = _shape(
        feature_overlap_finding(
            shared=1,
            examined=40,
            total_test=40,
            total_train=40,
            sampled=False,
            conflicts=0,
        )
    )
    assert shape["detail"].startswith("1 test row (2.5%)")


def test_feature_overlap_finding_sampled_path_names_the_sample():
    shape = _shape(
        feature_overlap_finding(
            shared=3,
            examined=200,
            total_test=9_000,
            total_train=8_000,
            sampled=True,
            conflicts=0,
        )
    )
    assert "deterministic sample of 9000 test and 8000 train rows" in shape["detail"]
    assert shape["evidence"][0]["observed"].endswith("(deterministic sample)")


def test_near_duplicate_finding_exact_and_sampled():
    exact = _shape(
        near_duplicate_finding(
            matches=4, examined=50, total_test=50, total_train=50, sampled=False
        )
    )
    assert exact["severity"] == "medium"
    assert exact["detail"].startswith("4 test rows (8.0%) match a train row")
    assert exact["evidence"][0]["observed"] == "4 of 50 test rows matched"
    sampled = _shape(
        near_duplicate_finding(
            matches=2, examined=100, total_test=5_000, total_train=4_000, sampled=True
        )
    )
    assert "deterministic sample of 5000 test and 4000 train rows" in sampled["detail"]
    assert (
        sampled["evidence"][0]["observed"]
        == "2 of 100 examined test rows matched (5000 declared)"
    )


def test_builders_are_used_by_the_detectors(monkeypatch):
    """The detectors must not re-inline a Finding literal."""
    from leaklens import leakage

    calls = []
    original = leakage.id_like_finding

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(leakage, "id_like_finding", spy)
    frame = pd.DataFrame({"row_id": range(50), "value": range(50)})
    findings = leakage.id_like(frame, None)
    assert findings and calls


def test_feature_overlap_detector_matches_builder_output():
    train = pd.DataFrame({"a": [1, 2, 3, 4], "y": [0, 1, 0, 1]})
    test = pd.DataFrame({"a": [3, 4, 5, 6], "y": [0, 1, 0, 1]})
    findings = _shape(
        __import__("leaklens.leakage", fromlist=["feature_overlap"]).feature_overlap(
            train, test, target="y"
        )[0]
    )
    expected = _shape(
        feature_overlap_finding(
            shared=2,
            examined=4,
            total_test=4,
            total_train=4,
            sampled=False,
            conflicts=0,
        )
    )
    assert findings == expected
