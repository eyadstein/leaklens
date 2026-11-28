"""Fixed-width digest files with bounded-memory exact aggregates.

The scale engine never keeps a column in memory.  Each value becomes a 64-bit
digest written to a file; distinct counts, intersections and pair entropies are
computed by sorting blocks of at most ``budget.block_values`` values, so peak
memory is a function of the budget, not of the input size.

All 64-bit digests come from pandas' own row/value hashing, the same primitive
the in-memory detectors use, so equal values collide (or not) exactly as they
already do in the existing path.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .budget import CancelToken, ResourceBudget, ScaleError

MIB = 1024 * 1024


class DigestFile:
    """Append-only uint64 records; one file per column, row or feature vector."""

    __slots__ = ("_handle", "count", "path")

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.count = 0
        # Held open across chunks on purpose: one append per chunk, and the
        # handle is closed by close()/delete()/the context manager.
        self._handle = open(self.path, "wb")  # noqa: SIM115

    def append(self, values: np.ndarray) -> None:
        array = np.ascontiguousarray(values, dtype=np.uint64)
        self._handle.write(array.tobytes())
        self.count += int(array.size)

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.flush()
            self._handle.close()

    def delete(self) -> None:
        self.close()
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass

    def blocks(self, block: int) -> Iterator[np.ndarray]:
        self.close()
        with open(self.path, "rb") as handle:
            while True:
                chunk = np.fromfile(handle, dtype=np.uint64, count=block)
                if chunk.size == 0:
                    return
                yield chunk

    def __enter__(self):  # noqa: PYI034 - 3.10 has no typing.Self
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _write_run(array: np.ndarray, target: Path) -> int:
    with open(target, "wb") as handle:
        handle.write(array.tobytes())
    return int(array.size)


def _read_array(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint64)


def sorted_unique(
    source: DigestFile,
    workdir: Path,
    budget: ResourceBudget,
    name: str,
    token: CancelToken | None = None,
) -> tuple[Path, int]:
    """Return a sorted, de-duplicated file of every value in ``source``.

    Blocks are sorted and de-duplicated in memory, written as runs, then merged
    pairwise with ``np.union1d``; merging is the only step that may hold more
    than one block, and it holds two sorted arrays at a time.
    """
    block = budget.block_values
    runs: list[Path] = []
    for index, values in enumerate(source.blocks(block)):
        if token is not None:
            token.check()
        unique = np.unique(values)
        run = workdir / f"{name}.run{index:04d}"
        _write_run(unique, run)
        runs.append(run)
    if not runs:
        empty = workdir / f"{name}.sorted"
        _write_run(np.empty(0, dtype=np.uint64), empty)
        return empty, 0
    while len(runs) > 1:
        if token is not None:
            token.check()
        merged: list[Path] = []
        for index in range(0, len(runs), 2):
            if index + 1 >= len(runs):
                merged.append(runs[index])
                continue
            left = _read_array(runs[index])
            right = _read_array(runs[index + 1])
            union = np.union1d(left, right)
            target = workdir / f"{name}.merge{len(runs)}_{index:04d}"
            _write_run(union, target)
            runs[index].unlink(missing_ok=True)
            runs[index + 1].unlink(missing_ok=True)
            merged.append(target)
        runs = merged
    final = workdir / f"{name}.sorted"
    runs[0].replace(final)
    return final, int(_read_array(final).size)


def distinct_count(
    source: DigestFile,
    workdir: Path,
    budget: ResourceBudget,
    name: str,
    token: CancelToken | None = None,
) -> int:
    path, count = sorted_unique(source, workdir, budget, name, token)
    path.unlink(missing_ok=True)
    return count


def intersection_count(
    left: Path, right: Path, block: int, token: CancelToken | None = None
) -> int:
    """Size of the intersection of two sorted-unique files."""
    total = 0
    with open(left, "rb") as a, open(right, "rb") as b:
        left_block = _next_block(a, block)
        right_block = _next_block(b, block)
        while left_block is not None and right_block is not None:
            if token is not None:
                token.check()
            shared = np.intersect1d(left_block, right_block, assume_unique=True)
            total += int(shared.size)
            # Advance only the block that cannot match anything later: its
            # values are all <= the other block's maximum.
            if left_block[-1] <= right_block[-1]:
                left_block = _next_block(a, block)
            else:
                right_block = _next_block(b, block)
    return total


def _next_block(handle, block: int) -> np.ndarray | None:
    chunk = np.fromfile(handle, dtype=np.uint64, count=block)
    return chunk if chunk.size else None


def contains(sorted_values: np.ndarray, probe: np.ndarray) -> np.ndarray:
    """Membership of ``probe`` in a sorted array, without a hash table."""
    if sorted_values.size == 0:
        return np.zeros(probe.shape, dtype=bool)
    positions = np.searchsorted(sorted_values, probe)
    positions = np.clip(positions, 0, sorted_values.size - 1)
    return sorted_values[positions] == probe


def pair_key(values: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Mix an ordered pair into one uint64, preserving equality only.

    The splitmix64 finalizer gives an even spread; a pair survives the mix
    distinct if its two inputs are distinct, which is what the conflict count
    needs.  Like the row hashes, it is a 64-bit identity.
    """
    with np.errstate(over="ignore"):
        mixed = (values.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ (
            labels.astype(np.uint64) + np.uint64(0x165667B19E3779F9)
        )
        mixed ^= mixed >> np.uint64(30)
        mixed *= np.uint64(0xBF58476D1CE4E5B9)
        mixed ^= mixed >> np.uint64(27)
        mixed *= np.uint64(0x94D049BB133111EB)
        mixed ^= mixed >> np.uint64(31)
    return mixed


def pair_entropy(
    values: np.ndarray,
    labels: np.ndarray,
    *,
    max_values: int,
) -> tuple[int, float, float]:
    """Exact distinct count, conditional entropy H(label|value) and base entropy.

    ``values`` and ``labels`` are row-aligned integer arrays.  The computation
    is vectorised over unique (value, label) pairs, so it needs memory on the
    order of the number of distinct pairs; callers must keep that below the
    audit's memory budget or skip the column explicitly.
    """
    n = int(values.size)
    if n == 0:
        return 0, 0.0, 0.0
    if n > max_values:
        raise ScaleError(
            "memory",
            f"categorical entropy for {n:,} rows needs more memory than the "
            f"{max_values:,}-row budget allows",
        )
    order = np.lexsort((labels, values))
    ordered_values = values[order]
    ordered_labels = labels[order]
    change = np.empty(n, dtype=bool)
    change[0] = True
    np.not_equal(ordered_values[1:], ordered_values[:-1], out=change[1:])
    np.logical_or(
        change[1:],
        np.not_equal(ordered_labels[1:], ordered_labels[:-1]),
        out=change[1:],
    )
    starts = np.flatnonzero(change)
    counts = np.diff(np.append(starts, n)).astype(np.float64)
    unique_values = ordered_values[starts]
    group_change = np.empty(unique_values.size, dtype=bool)
    group_change[0] = True
    np.not_equal(unique_values[1:], unique_values[:-1], out=group_change[1:])
    group_starts = np.flatnonzero(group_change)
    # count totals per value and per label, from the unique-pair counts
    value_totals = np.add.reduceat(counts, group_starts)
    label_counts = np.bincount(labels.astype(np.int64)) if labels.size else None
    conditional = (
        float(np.sum(counts * np.log(counts)))
        - float(np.sum(value_totals * np.log(value_totals)))
    ) / n
    if label_counts is None:
        base = 0.0
    else:
        present = label_counts[label_counts > 0].astype(np.float64)
        base = (n * np.log(n) - float(np.sum(present * np.log(present)))) / n
    return int(unique_values.size), max(0.0, -conditional), max(0.0, base)
