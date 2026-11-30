from __future__ import annotations

import numpy as np
import pytest

from leaklens.scale.budget import ResourceBudget, ScaleError
from leaklens.scale.digests import (
    DigestFile,
    contains,
    count_members,
    distinct_count,
    intersection_count,
    intersection_file,
    pair_entropy,
    pair_key,
    scan_runs,
    sorted_all,
    sorted_unique,
    unique_from_sorted,
)


@pytest.fixture()
def workdir(tmp_path):
    return tmp_path


def _budget(block_values=64):
    budget = ResourceBudget(memory_bytes=32 * 1024 * 1024)
    return budget


def _filled(tmp_path, name, values):
    digest = DigestFile(tmp_path / name)
    digest.append(np.asarray(values, dtype=np.uint64))
    digest.close()
    return digest


def test_distinct_count_equals_numpy_unique_across_blocks(tmp_path):
    rng = np.random.default_rng(0)
    values = rng.integers(0, 500_000, 2_000_000, dtype=np.int64)
    digest = _filled(tmp_path, "v.u64", values)
    budget = ResourceBudget(memory_bytes=32 * 1024 * 1024)
    assert budget.block_values < values.size  # several sorted runs
    assert distinct_count(digest, tmp_path, budget, "v") == int(np.unique(values).size)


def test_distinct_count_on_empty_file(tmp_path):
    digest = DigestFile(tmp_path / "empty.u64")
    assert distinct_count(digest, tmp_path, _budget(), "empty") == 0


def test_sorted_unique_merges_many_small_blocks(monkeypatch, tmp_path):
    """A merge must stream runs, not load them: many tiny blocks, many levels."""
    rng = np.random.default_rng(3)
    values = rng.integers(0, 200, 600, dtype=np.int64)
    digest = _filled(tmp_path, "v.u64", values)
    monkeypatch.setattr(ResourceBudget, "block_values", property(lambda self: 7))
    path, count = sorted_unique(digest, tmp_path, _budget(), "v")
    expected = np.unique(values)
    assert count == expected.size
    np.testing.assert_array_equal(np.fromfile(path, dtype=np.uint64), expected)


def test_sorted_unique_collapses_a_constant_column(monkeypatch, tmp_path):
    """Every step filters against the carried value; nothing may be duplicated."""
    digest = _filled(tmp_path, "c.u64", np.zeros(50, dtype=np.uint64))
    monkeypatch.setattr(ResourceBudget, "block_values", property(lambda self: 3))
    path, count = sorted_unique(digest, tmp_path, _budget(), "c")
    assert count == 1
    np.testing.assert_array_equal(np.fromfile(path, dtype=np.uint64), [0])


def test_sorted_all_merges_many_small_blocks(monkeypatch, tmp_path):
    rng = np.random.default_rng(4)
    values = rng.integers(0, 50, 400, dtype=np.int64)
    digest = _filled(tmp_path, "a.u64", values)
    monkeypatch.setattr(ResourceBudget, "block_values", property(lambda self: 5))
    path = sorted_all(digest, tmp_path, _budget(), "a")
    np.testing.assert_array_equal(np.fromfile(path, dtype=np.uint64), np.sort(values))


def test_intersection_counts_duplicates_once_per_side(tmp_path):
    left = _filled(tmp_path, "a.u64", [1, 2, 2, 3, 9])
    right = _filled(tmp_path, "b.u64", [2, 2, 3, 4])
    left_sorted, _ = sorted_unique(left, tmp_path, _budget(), "a")
    right_sorted, _ = sorted_unique(right, tmp_path, _budget(), "b")
    assert intersection_count(left_sorted, right_sorted, 2) == 2
    empty = DigestFile(tmp_path / "none.u64")
    empty_sorted, _ = sorted_unique(empty, tmp_path, _budget(), "none")
    assert intersection_count(left_sorted, empty_sorted, 2) == 0


def test_intersection_spans_many_blocks(tmp_path):
    left = _filled(tmp_path, "a.u64", list(range(0, 1000, 2)))
    right = _filled(tmp_path, "b.u64", list(range(0, 1000, 4)))
    left_sorted, _ = sorted_unique(left, tmp_path, _budget(), "a")
    right_sorted, _ = sorted_unique(right, tmp_path, _budget(), "b")
    assert intersection_count(left_sorted, right_sorted, 7) == 250


def test_contains_matches_numpy_isin():
    sorted_values = np.array([1, 4, 9, 20], dtype=np.uint64)
    probe = np.array([0, 1, 5, 9, 20, 21], dtype=np.uint64)
    np.testing.assert_array_equal(
        contains(sorted_values, probe), np.isin(probe, sorted_values)
    )
    np.testing.assert_array_equal(
        contains(np.array([], dtype=np.uint64), probe), np.zeros(6, dtype=bool)
    )


def test_pair_key_is_stable_and_separates_order():
    a = pair_key(np.array([1, 2]), np.array([10, 10]))
    b = pair_key(np.array([1, 2]), np.array([10, 10]))
    c = pair_key(np.array([10, 1]), np.array([1, 10]))
    np.testing.assert_array_equal(a, b)
    assert a[0] != c[0]


def test_pair_entropy_matches_the_in_memory_entropy():
    # three categories, each pure, two labels
    values = np.array([1, 1, 2, 2, 3, 3], dtype=np.uint64)
    labels = np.array([0, 0, 1, 1, 0, 0], dtype=np.uint64)
    unique, conditional, base = pair_entropy(values, labels, max_values=100)
    assert unique == 3
    assert conditional == pytest.approx(0.0, abs=1e-12)
    assert base == pytest.approx(0.636514, abs=1e-5)


def test_pair_entropy_for_random_labels_is_near_base():
    rng = np.random.default_rng(1)
    values = rng.integers(0, 1000, 20_000).astype(np.uint64)
    labels = rng.integers(0, 2, 20_000).astype(np.uint64)
    _, conditional, base = pair_entropy(values, labels, max_values=1_000_000)
    assert 0.6 < conditional / base <= 1.0


def test_pair_entropy_refuses_above_the_budget():
    values = np.arange(10, dtype=np.uint64)
    labels = np.zeros(10, dtype=np.uint64)
    with pytest.raises(ScaleError) as exc:
        pair_entropy(values, labels, max_values=5)
    assert exc.value.kind == "memory"


def test_digest_file_delete_removes_the_file(tmp_path):
    digest = _filled(tmp_path, "x.u64", [1, 2, 3])
    digest.delete()
    assert not digest.path.exists()


def test_blocks_are_read_after_close(tmp_path):
    digest = _filled(tmp_path, "x.u64", range(10))
    digest.close()
    assert sum(block.size for block in digest.blocks(3)) == 10


def test_sorted_all_keeps_duplicates_and_is_sorted(tmp_path):
    values = np.array([5, 1, 5, 3, 1, 9, 3, 3], dtype=np.uint64)
    digest = _filled(tmp_path, "all.u64", values)
    budget = ResourceBudget(memory_bytes=32 * 1024 * 1024)
    path = sorted_all(digest, tmp_path, budget, "all")
    np.testing.assert_array_equal(np.fromfile(path, dtype=np.uint64), np.sort(values))


def test_scan_runs_matches_numpy_run_lengths(tmp_path):
    values = np.array([1, 1, 2, 4, 4, 4, 9], dtype=np.uint64)
    path = sorted_all(_filled(tmp_path, "r.u64", values), tmp_path, _budget(), "r")
    # A block smaller than the file exercises the cross-block carry.
    stats = scan_runs(path, 3)
    unique, counts = np.unique(values, return_counts=True)
    assert stats.distinct == unique.size
    assert stats.total == values.size
    assert stats.singletons == int((counts == 1).sum())
    assert stats.smallest == int(counts.min())
    assert stats.sum_count_log_count == pytest.approx(
        float(np.sum(counts * np.log(counts))), abs=1e-9
    )


def test_scan_runs_on_empty_file(tmp_path):
    empty = DigestFile(tmp_path / "empty.u64")
    path = sorted_all(empty, tmp_path, _budget(), "empty")
    stats = scan_runs(path, 4)
    assert (stats.distinct, stats.total, stats.singletons, stats.smallest) == (
        0,
        0,
        0,
        0,
    )
    assert stats.sum_count_log_count == 0.0


def test_count_members_counts_every_matching_row(tmp_path):
    probes = _filled(tmp_path, "p.u64", [1, 2, 2, 3, 8, 9])
    reference = _filled(tmp_path, "ref.u64", [2, 3, 9, 10])
    sorted_ref, _ = sorted_unique(reference, tmp_path, _budget(), "ref")
    assert count_members(probes.path, sorted_ref, 2) == 4


def test_count_members_spans_blocks_on_both_sides(tmp_path):
    probes = _filled(tmp_path, "p.u64", range(100))
    reference = _filled(tmp_path, "ref.u64", range(0, 100, 7))
    sorted_ref, _ = sorted_unique(reference, tmp_path, _budget(), "ref")
    assert count_members(probes.path, sorted_ref, 5) == 15


def test_unique_from_sorted_deduplicates_across_blocks(tmp_path):
    values = np.repeat(np.arange(10, dtype=np.uint64), 3)
    sorted_path = sorted_all(
        _filled(tmp_path, "u.u64", values), tmp_path, _budget(), "u"
    )
    target = tmp_path / "unique.u64"
    path, count = unique_from_sorted(sorted_path, target, 4)
    assert count == 10
    np.testing.assert_array_equal(np.fromfile(path, dtype=np.uint64), np.arange(10))


def test_intersection_file_writes_the_sorted_intersection(tmp_path):
    left, _ = sorted_unique(
        _filled(tmp_path, "a.u64", [1, 2, 2, 3, 9]), tmp_path, _budget(), "a"
    )
    right, _ = sorted_unique(
        _filled(tmp_path, "b.u64", [2, 3, 3, 4]), tmp_path, _budget(), "b"
    )
    target = tmp_path / "shared.u64"
    assert intersection_file(left, right, target, 2) == 2
    np.testing.assert_array_equal(np.fromfile(target, dtype=np.uint64), [2, 3])
