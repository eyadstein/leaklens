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

import math
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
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


def _fill(handle, block: int, keep: np.ndarray | None = None) -> np.ndarray | None:
    """Refill a sorted buffer to at most ``block`` values, or None at EOF."""
    if keep is not None and keep.size:
        want = block - int(keep.size)
        if want > 0:
            more = np.fromfile(handle, dtype=np.uint64, count=want)
            if more.size:
                return np.concatenate([keep, more])
        return keep
    chunk = np.fromfile(handle, dtype=np.uint64, count=block)
    return chunk if chunk.size else None


def _merge_unique(
    sources: list[Path],
    target: Path,
    block: int,
    token: CancelToken | None = None,
) -> None:
    """Union every sorted-unique run in one streaming pass.

    Each run gets an equal share of the block budget, so memory stays a
    function of ``block`` however many runs there are, and the merge reads and
    writes the values once instead of once per pairwise level.

    shortcut: every run is opened at once, which is at most ``rows //
    block_values`` handles (100 at the 25 M row cap); add a fan-in cap if
    ``max_rows`` ever grows far beyond that.
    """
    per = max(1, block // max(len(sources), 1))
    with ExitStack() as stack:
        handles = [stack.enter_context(open(path, "rb")) for path in sources]
        buffers = [_fill(handle, per) for handle in handles]
        last: int | None = None
        with open(target, "wb") as out:
            while True:
                if token is not None:
                    token.check()
                live = [index for index, buf in enumerate(buffers) if buf is not None]
                if not live:
                    return
                hi = min(int(buffers[index][-1]) for index in live)
                pieces = [buffers[index][buffers[index] <= hi] for index in live]
                for index, piece in zip(live, pieces):
                    buffers[index] = _fill(
                        handles[index], per, buffers[index][buffers[index] > hi]
                    )
                merged = np.unique(np.concatenate(pieces))
                if last is not None:
                    merged = merged[merged > np.uint64(last)]
                if merged.size:
                    out.write(merged.tobytes())
                    last = int(merged[-1])


def _merge_all(
    sources: list[Path],
    target: Path,
    block: int,
    token: CancelToken | None = None,
) -> None:
    """Merge every sorted run keeping duplicates, one shared block of memory."""
    per = max(1, block // max(len(sources), 1))
    with ExitStack() as stack:
        handles = [stack.enter_context(open(path, "rb")) for path in sources]
        buffers = [_fill(handle, per) for handle in handles]
        with open(target, "wb") as out:
            while True:
                if token is not None:
                    token.check()
                live = [index for index, buf in enumerate(buffers) if buf is not None]
                if not live:
                    return
                hi = min(int(buffers[index][-1]) for index in live)
                pieces = [buffers[index][buffers[index] <= hi] for index in live]
                for index, piece in zip(live, pieces):
                    buffers[index] = _fill(
                        handles[index], per, buffers[index][buffers[index] > hi]
                    )
                merged = np.concatenate(pieces)
                merged.sort()
                out.write(merged.tobytes())


def sorted_unique(
    source: DigestFile,
    workdir: Path,
    budget: ResourceBudget,
    name: str,
    token: CancelToken | None = None,
) -> tuple[Path, int]:
    """Return a sorted, de-duplicated file of every value in ``source``.

    Blocks are sorted and de-duplicated in memory, written as runs, then merged
    in one streaming pass over all of them, so peak memory depends on
    ``budget.block_values`` rather than on the input size or the run count.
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
    final = workdir / f"{name}.sorted"
    if len(runs) > 1:
        _merge_unique(runs, final, block, token)
        for run in runs:
            run.unlink(missing_ok=True)
    else:
        runs[0].replace(final)
    return final, int(final.stat().st_size // 8)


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
        floor: int | None = None
        while left_block is not None and right_block is not None:
            if token is not None:
                token.check()
            window = (
                left_block
                if floor is None
                else left_block[left_block > np.uint64(floor)]
            )
            shared = np.intersect1d(window, right_block, assume_unique=True)
            total += int(shared.size)
            # Advance only the block that cannot match anything later: its
            # values are all <= the other block's maximum.
            if left_block[-1] <= right_block[-1]:
                left_block = _next_block(a, block)
                floor = None
            else:
                # A value shared across the right block boundary is counted
                # once: everything up to it has already been matched.
                floor = int(right_block[-1])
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


def sorted_all(
    source: DigestFile,
    workdir: Path,
    budget: ResourceBudget,
    name: str,
    token: CancelToken | None = None,
) -> Path:
    """Sort every value (duplicates kept) with bounded per-run memory.

    :func:`sorted_unique` is enough for membership tests, but a group or
    entropy pass needs the multiplicity of each value, so this keeps the
    duplicates and :func:`scan_runs` turns them into counts.  The runs are
    merged in one streaming pass, as in :func:`sorted_unique`.
    """
    block = budget.block_values
    runs: list[Path] = []
    for index, values in enumerate(source.blocks(block)):
        if token is not None:
            token.check()
        ordered = values.copy()
        ordered.sort()
        run = workdir / f"{name}.run{index:04d}"
        _write_run(ordered, run)
        runs.append(run)
    if not runs:
        empty = workdir / f"{name}.sorted"
        _write_run(np.empty(0, dtype=np.uint64), empty)
        return empty
    final = workdir / f"{name}.sorted"
    if len(runs) > 1:
        _merge_all(runs, final, block, token)
        for run in runs:
            run.unlink(missing_ok=True)
    else:
        runs[0].replace(final)
    return final


def unique_from_sorted(
    path: Path, target: Path, block: int, token: CancelToken | None = None
) -> tuple[Path, int]:
    """De-duplicate a sorted file by streaming it, with no hash set."""
    count = 0
    with open(path, "rb") as handle, open(target, "wb") as out:
        previous: int | None = None
        while True:
            chunk = np.fromfile(handle, dtype=np.uint64, count=block)
            if chunk.size == 0:
                break
            if token is not None:
                token.check()
            if previous is not None:
                # The file is sorted, so the repeated value can only be a
                # prefix; drop every copy, not just the first one.
                start = int(np.searchsorted(chunk, np.uint64(previous), side="right"))
                if start >= chunk.size:
                    continue
                chunk = chunk[start:]
            change = np.empty(chunk.size, dtype=bool)
            change[0] = True
            np.not_equal(chunk[1:], chunk[:-1], out=change[1:])
            unique = chunk[change]
            out.write(unique.tobytes())
            previous = int(chunk[-1])
            count += int(unique.size)
    return target, count


@dataclass(frozen=True)
class RunStats:
    """Everything run-length counting can say about one sorted file."""

    distinct: int
    total: int
    singletons: int
    smallest: int
    sum_count_log_count: float


def scan_runs(path: Path, block: int, token: CancelToken | None = None) -> RunStats:
    """Run lengths of a sorted file: distinct, singleton and entropy sums.

    ``sum_count_log_count`` is ``sum(c * ln c)`` over run counts, computed a
    block at a time; the only carry between blocks is one run, so memory stays
    at one block.
    """
    distinct = total = singletons = 0
    smallest = 0
    seen_any = False
    terms: list[float] = []
    pending_value: int | None = None
    pending_count = 0
    with open(path, "rb") as handle:
        while True:
            chunk = np.fromfile(handle, dtype=np.uint64, count=block)
            if chunk.size == 0:
                break
            if token is not None:
                token.check()
            total += int(chunk.size)
            change = np.empty(chunk.size, dtype=bool)
            change[0] = True
            np.not_equal(chunk[1:], chunk[:-1], out=change[1:])
            starts = np.flatnonzero(change)
            counts = np.diff(np.append(starts, chunk.size)).astype(np.int64)
            if pending_value is not None and chunk[0] == pending_value:
                counts[0] += pending_count
            elif pending_value is not None:
                distinct += 1
                singletons += 1 if pending_count == 1 else 0
                smallest = (
                    pending_count if not seen_any else min(smallest, pending_count)
                )
                seen_any = True
                terms.append(float(pending_count) * math.log(pending_count))
            if counts.size > 1:
                head = counts[:-1]
                distinct += int(head.size)
                singletons += int(np.count_nonzero(head == 1))
                block_smallest = int(head.min())
                smallest = (
                    block_smallest if not seen_any else min(smallest, block_smallest)
                )
                seen_any = True
                terms.append(float(np.sum(head * np.log(head.astype(np.float64)))))
            pending_value = int(chunk[-1])
            pending_count = int(counts[-1])
    if pending_value is not None:
        distinct += 1
        singletons += 1 if pending_count == 1 else 0
        smallest = pending_count if not seen_any else min(smallest, pending_count)
        terms.append(float(pending_count) * math.log(pending_count))
    return RunStats(
        distinct=distinct,
        total=total,
        singletons=singletons,
        smallest=smallest,
        sum_count_log_count=math.fsum(terms),
    )


def count_members(
    probe_path: Path,
    sorted_path: Path,
    block: int,
    token: CancelToken | None = None,
) -> int:
    """Rows of ``probe_path`` whose value is in the sorted set, with duplicates."""
    total = 0
    with open(probe_path, "rb") as probes, open(sorted_path, "rb") as reference:
        left = _next_block(probes, block)
        right = _next_block(reference, block)
        floor: int | None = None
        while left is not None and right is not None:
            if token is not None:
                token.check()
            # Values at or below the previous right block's maximum were
            # already tested against a block that contained them.
            window = left if floor is None else left[left > np.uint64(floor)]
            total += int(contains(right, window).sum())
            if left[-1] <= right[-1]:
                left = _next_block(probes, block)
                floor = None
            else:
                floor = int(right[-1])
                right = _next_block(reference, block)
    return total


def intersection_file(
    left: Path,
    right: Path,
    target: Path,
    block: int,
    token: CancelToken | None = None,
) -> int:
    """Write the sorted-unique intersection of two sorted-unique files."""
    total = 0
    with (
        open(left, "rb") as a,
        open(right, "rb") as b,
        open(target, "wb") as out,
    ):
        left_block = _next_block(a, block)
        right_block = _next_block(b, block)
        floor: int | None = None
        while left_block is not None and right_block is not None:
            if token is not None:
                token.check()
            window = (
                left_block
                if floor is None
                else left_block[left_block > np.uint64(floor)]
            )
            shared = np.intersect1d(window, right_block, assume_unique=True)
            out.write(shared.tobytes())
            total += int(shared.size)
            if left_block[-1] <= right_block[-1]:
                left_block = _next_block(a, block)
                floor = None
            else:
                floor = int(right_block[-1])
                right_block = _next_block(b, block)
    return total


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
