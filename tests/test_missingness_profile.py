"""A chunked missingness accumulator must give the in-memory report exactly.

The scale engine never sees a whole frame; it feeds ``MissingnessStats`` one
chunk at a time.  These tests run both paths on the same data and compare the
report, including the finding text and the skip counts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from leaklens.missingness import (
    MissingnessSettings,
    MissingnessStats,
    audit_missingness,
    report_from_stats,
    stats_from_frame,
)


def _chunked(df, target, *, test=None, group=None, chunk_rows=7):
    stats = MissingnessStats()
    frames = [("train", df)]
    if test is not None:
        frames.append(("test", test))
    for role, frame in frames:
        for start in range(0, len(frame), chunk_rows):
            stats.add_frame(
                frame.iloc[start : start + chunk_rows].copy(),
                target=target,
                group=group,
                role=role,
            )
    distinct = {
        str(name): int(df[name].nunique(dropna=True))
        for name in df.columns
        if name != target and name != group
    }
    target_distinct = (
        int(df[target].nunique(dropna=True)) if target in df.columns else 0
    )
    return stats.apply_distinct(distinct, target_distinct).finish()


def _kinds(report):
    return sorted((finding.kind, finding.column) for finding in report.findings)


def _compare(df, target, *, test=None, group=None, settings=None):
    whole = audit_missingness(df, target, test=test, group=group, settings=settings)
    chunked = report_from_stats(_chunked(df, target, test=test, group=group), settings)
    assert chunked.to_dict() == whole.to_dict()
    assert _kinds(chunked) == _kinds(whole)
    assert [f.to_dict() for f in chunked.findings] == [
        f.to_dict() for f in whole.findings
    ]
    return whole


@pytest.fixture()
def rng():
    return np.random.default_rng(11)


def _base(rng, rows=900):
    return pd.DataFrame(
        {
            "x": rng.normal(0, 1, rows),
            "z": rng.integers(0, 5, rows).astype(float),
            "noise": rng.normal(0, 1, rows),
        }
    )


def test_numeric_target_signal_matches(rng):
    frame = _base(rng)
    missing = rng.random(len(frame)) < 0.25
    frame.loc[missing, "x"] = np.nan
    frame.loc[missing, "noise"] = np.nan
    frame["y"] = rng.normal(0, 1, len(frame)) + 2.0 * missing
    report = _compare(frame, "y")
    assert any(kind == "missingness_target_signal" for kind, _ in _kinds(report))


def test_categorical_target_signal_matches(rng):
    frame = _base(rng)
    frame["y"] = rng.choice(["no", "yes"], len(frame))
    frame.loc[frame["y"] == "yes", "x"] = np.nan
    report = _compare(frame, "y")
    assert any(kind == "missingness_target_signal" for kind, _ in _kinds(report))


def test_binary_integer_target_matches(rng):
    frame = _base(rng)
    frame["y"] = (rng.random(len(frame)) < 0.4).astype(int)
    frame.loc[frame["y"] == 1, "x"] = np.nan
    _compare(frame, "y")


def test_split_shift_matches(rng):
    train = _base(rng)
    test = _base(rng)
    train["y"] = rng.integers(0, 2, len(train))
    test["y"] = rng.integers(0, 2, len(test))
    test.loc[test.index[:400], "x"] = np.nan
    report = _compare(train, "y", test=test)
    assert any(kind == "missingness_split_shift" for kind, _ in _kinds(report))


def test_group_signal_matches(rng):
    frame = _base(rng)
    frame["entity"] = rng.integers(0, 6, len(frame))
    frame["y"] = rng.integers(0, 2, len(frame))
    frame.loc[frame["entity"] == 3, "x"] = np.nan
    report = _compare(frame, "y", group="entity")
    assert any(kind == "missingness_group_signal" for kind, _ in _kinds(report))


def test_constant_and_all_missing_columns_are_skipped(rng):
    frame = _base(rng)
    frame["y"] = rng.integers(0, 2, len(frame))
    frame["const"] = np.nan
    frame.loc[::2, "const"] = 1.0
    frame["empty"] = np.nan
    report = _compare(frame, "y")
    skipped = report.to_dict()["skipped"]
    assert skipped.get("constant", 0) >= 1
    assert skipped.get("all_missing", 0) >= 1


def test_small_dataset_is_insufficient(rng):
    frame = _base(rng, rows=50)
    frame["y"] = rng.integers(0, 2, 50)
    report = _compare(frame, "y")
    assert report.status == "insufficient_data"


def test_disabled_settings(rng):
    frame = _base(rng)
    frame["y"] = rng.integers(0, 2, len(frame))
    _compare(frame, "y", settings=MissingnessSettings(enabled=False))


def test_missing_target_column(rng):
    frame = _base(rng)
    report = _compare(frame, "not_there")
    assert report.status == "no_target"


def test_mixed_classes_and_nulls_do_not_change_class_counts(rng):
    frame = _base(rng)
    frame["y"] = rng.choice(["a", "b", "c", None], len(frame))
    frame.loc[frame["y"] == "c", "z"] = np.nan
    frame.loc[frame["y"].isna(), "z"] = np.nan
    _compare(frame, "y")


def test_target_with_nulls_matches(rng):
    frame = _base(rng)
    frame["y"] = rng.normal(10, 2, len(frame))
    frame.loc[rng.random(len(frame)) < 0.2, "y"] = np.nan
    frame.loc[rng.random(len(frame)) < 0.2, "x"] = np.nan
    _compare(frame, "y")


def test_many_class_target_is_skipped_identically(rng):
    frame = _base(rng, rows=400)
    frame["y"] = rng.integers(0, 900, len(frame)).astype(str)
    frame.loc[frame.index[:120], "x"] = np.nan
    report = _compare(frame, "y")
    assert report.to_dict()["skipped"].get("target_classes_too_small", 0) >= 1


def test_stats_carry_no_raw_values(rng):
    frame = _base(rng)
    frame["y"] = rng.integers(0, 2, len(frame))
    frame.loc[frame.index[:100], "x"] = np.nan
    stats = stats_from_frame(frame, "y")
    for column in stats.columns.values():
        assert column.class_total is not None
        for key in column.class_total:
            assert isinstance(key, str)
    serialized = repr(stats.group_sizes)
    assert "nan" not in serialized.lower()
