"""A complete dataset audit that never holds the dataset in memory.

The engine is two streaming passes per file plus disk-backed exact
aggregates:

* **Probe** resolves each column's whole-file dtype (see :mod:`.inputs`), so a
  value hashes the same in every chunk as it would in a one-piece parse.
* **Ingest** appends one ``uint64`` digest per cell to per-column files, plus
  the full-row, shared-row, feature-vector and normalised-row digests and the
  target/group digests.  It also keeps null counts, a capped target
  cross-tab, the exact pandas sample rows for ``single_feature_leaks`` and the
  timestamp extents.
* **Grouping** folds each column file into an exact distinct count and, when
  that column can encode the target, folds the same digests with the target's
  class digests into exact ``(value, label)`` pairs.  Nothing is parsed again,
  so the file is read twice in total however many candidates it has.

Every finding text, severity and evidence entry comes from the shared builders
in :mod:`leaklens.leakage`, and the audit section uses the same key names as
:func:`leaklens.audit.audit`, so ``leakage.score()`` and ``assemble.build()``
stay the only scoring and policy path.

What is exact and what is not:

* Distinct counts, duplicate rows, split/feature/near-duplicate overlap,
  group risk/overlap, temporal overlap, missingness and entropy are exact
  over the whole file.
* ``single_feature_leaks`` keeps its own documented 20,000-row bound in both
  engines; the scale engine reproduces pandas' exact sampled positions, so its
  result equals the in-memory result.
* ``feature_overlap`` and ``near_duplicate_overlap`` sample above 50,000 and
  20,000 rows in the in-memory engine; the scale engine examines every row.
  Datasets small enough for the in-memory engine are below those bounds, so
  the two engines agree there.
* ``target_distribution`` is omitted (and reported in ``skipped``) when the
  target has more than 10,000 distinct values, because storing the value
  labels is unbounded; ``minority_rate`` stays exact.
* Timestamps are parsed per chunk.  A column mixing several date formats can
  infer a different format at a chunk boundary than in one pass; a single
  consistent format parses identically.
* Two distinct cells can share a 64-bit digest; that is the same identity
  assumption the in-memory row hashing already makes.
"""

from __future__ import annotations

import functools
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..leakage import (
    ID_NAME,
    Finding,
    categorical_target_finding,
    dtype_drift_types,
    feature_overlap_finding,
    group_overlap_finding,
    group_risk,
    group_risk_finding,
    id_like_finding,
    near_duplicate_finding,
    normalized_labels,
    single_feature_leaks,
    split_overlap_finding,
    target_composition_leaks,
    temporal_overlap_finding,
)
from ..missingness import (
    MissingnessReport,
    MissingnessSettings,
    MissingnessStats,
    report_from_stats,
)
from ..readers import parse_na_values
from ..upload_guard import _MAX_COLUMN_NAME_CHARS, _PREVIEW_ROWS, _safe_cell
from .budget import (
    MIB,
    CancelToken,
    Deadline,
    ProgressFn,
    ResourceBudget,
    ScaleError,
    TempWorkspace,
    disk_error,
    no_progress,
    planned_temp_bytes,
    preflight,
    preflight_memory,
)
from .digests import (
    DigestFile,
    count_members,
    distinct_count,
    intersection_file,
    pair_key,
    scan_runs,
    sorted_all,
    sorted_unique,
    unique_from_sorted,
)
from .inputs import (
    Schema,
    iter_chunks,
    probe,
    read_head,
    scan_record_limits,
    validate_prefix,
)

# single_feature_leaks' own bound, mirrored so the sample it receives is
# already sampled and it never re-samples differently.
_SAMPLE_ROWS = 20_000
# near_duplicate_overlap's own column bound.
_NEARDUP_MAX_COLUMNS = 64
# Distinct target values stored for target_distribution.
_TARGET_VALUE_CAP = 10_000
_MAX_DTYPE_CHARS = 40
_NULL_LABEL = np.uint64(0xFFFFFFFFFFFFFFFF)
_MARKER = "\x00leaklens_ordinal"


class _Stages:
    """Wall-clock per engine phase, reported in ``summary["timings"]``.

    Marks are taken at phase boundaries rather than by wrapping each phase, so
    the measurement is a handful of ``time.monotonic`` calls and nothing else.
    """

    def __init__(self) -> None:
        self._last = time.monotonic()
        self.seconds: dict[str, float] = {}

    def mark(self, name: str, exclude: float = 0.0) -> None:
        now = time.monotonic()
        self.seconds[name] = round(now - self._last - exclude, 3)
        self._last = now

    def add(self, name: str, seconds: float) -> None:
        """Record a phase measured inside another one, like the candidate folds."""
        self.seconds[name] = round(self.seconds.get(name, 0.0) + seconds, 3)


def _translate_resource_errors(fn):
    """Turn raw OS/memory failures into the closed :class:`ScaleError` kinds.

    A disk that fills up mid-sort or an allocation that fails must reach the
    caller as a resource outcome, never as an uncaught ``OSError``/500.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ScaleError:
            raise
        except MemoryError:
            raise ScaleError(
                "memory",
                "the audit ran out of memory; lower --memory-mb or audit a "
                "smaller file",
            ) from None
        except OSError as exc:
            raise disk_error(exc) from None

    return wrapper


@dataclass
class ScaleAudit:
    """The result of a large audit; only serialisable data leaves the engine."""

    findings: list[Finding]
    audit: dict[str, Any]
    missingness: MissingnessReport
    summary: dict[str, Any]
    skipped: dict[str, str] = field(default_factory=dict)
    engine: str = "leaklens.scale"


@dataclass(frozen=True)
class _Plan:
    target: str
    has_test: bool
    shared: tuple[str, ...]
    features: tuple[str, ...]
    numeric_both: frozenset[str]
    neardup: bool
    group: str | None
    time: str | None


@dataclass
class _TimeTrack:
    latest: Any = None
    earliest: Any = None
    naive: bool = True
    seen: bool = False


@dataclass
class _TrainResult:
    rows: int
    nulls: dict[str, int]
    target_counts: dict[Any, int] | None
    target_nonnull: int
    sample: pd.DataFrame
    time: _TimeTrack
    stats: MissingnessStats


@dataclass
class _TestResult:
    rows: int
    feature_hits: int
    group_tracked: bool
    time: _TimeTrack


def _dtype_kind(dtype: str) -> str:
    """The ``Series.dtype.kind`` letter for a resolved schema dtype."""
    name = dtype.lower()
    if name.startswith("datetime"):
        return "M"
    if name.startswith("timedelta"):
        return "m"
    if name.startswith("uint"):
        return "u"
    if name.startswith("int"):
        return "i"
    if name.startswith("float"):
        return "f"
    if name.startswith("complex"):
        return "c"
    if name == "bool":
        return "b"
    return "O"


def _is_numeric(dtype: str) -> bool:
    # pandas' ``is_numeric_dtype`` counts bool, and so does the detector.
    return _dtype_kind(dtype) in "iufb"


def _hash_frame(frame: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    if not columns:
        # pandas 2 raises on a zero-column frame while pandas 3 returns one
        # constant per row; every row must hash equal either way, because that
        # is what split/near-duplicate parity with the in-memory engine means.
        return np.zeros(len(frame), dtype=np.uint64)
    selected = frame if len(columns) == frame.shape[1] else frame[list(columns)]
    return pd.util.hash_pandas_object(selected, index=False).to_numpy(dtype=np.uint64)


def _hash_series(series: pd.Series) -> np.ndarray:
    return pd.util.hash_pandas_object(series, index=False).to_numpy(dtype=np.uint64)


def _class_labels(series: pd.Series) -> np.ndarray:
    """One digest per row; null is its own class, as ``astype('category')``."""
    values = _hash_series(series)
    mask = series.isna().to_numpy(dtype=bool)
    if mask.any():
        values = values.copy()
        values[mask] = _NULL_LABEL
    return values


def _normalise(
    frame: pd.DataFrame, columns: tuple[str, ...], numeric: frozenset[str]
) -> pd.DataFrame:
    """Case/whitespace/number normalisation, exactly as the detector does it."""
    norm = frame[list(columns)].copy()
    for name in columns:
        if name in numeric:
            norm[name] = norm[name].round(4)
        else:
            norm[name] = norm[name].astype(str).str.strip().str.lower()
    return norm


def _contains(sorted_values: np.ndarray, probe: np.ndarray) -> np.ndarray:
    if sorted_values.size == 0:
        return np.zeros(probe.shape, dtype=bool)
    positions = np.searchsorted(sorted_values, probe)
    positions = np.clip(positions, 0, sorted_values.size - 1)
    return sorted_values[positions] == probe


def _select(ordinals: np.ndarray, wanted: np.ndarray | None) -> np.ndarray:
    if wanted is None:
        return np.ones(ordinals.shape, dtype=bool)
    if wanted.size == 0:
        return np.zeros(ordinals.shape, dtype=bool)
    positions = np.searchsorted(wanted, ordinals)
    np.clip(positions, 0, wanted.size - 1, out=positions)
    return wanted[positions] == ordinals


def _track_time(track: _TimeTrack, series: pd.Series, latest: bool) -> None:
    """Accumulate one chunk's timestamp extent and offset-naive flag."""
    track.seen = True
    try:
        naive = (
            getattr(pd.to_datetime(series, errors="coerce").dtype, "tz", None) is None
        )
    except (TypeError, ValueError):
        naive = False
    track.naive = track.naive and naive
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    value = parsed.max() if latest else parsed.min()
    if pd.isna(value):
        return
    current = track.latest if latest else track.earliest
    if current is None or (value > current if latest else value < current):
        if latest:
            track.latest = value
        else:
            track.earliest = value


class _Sink:
    """Named digest files in one workspace, all closed together."""

    def __init__(self, workspace: TempWorkspace) -> None:
        self.workspace = workspace
        self.files: dict[str, DigestFile] = {}
        self._counter = 0

    def add(self, name: str) -> DigestFile:
        path = self.workspace.file(f"{name}-{self._counter:04d}.u64")
        self._counter += 1
        try:
            handle = DigestFile(path)
        except OSError as exc:  # too many open files, permissions, full disk
            raise ScaleError(
                "disk",
                f"cannot open a temporary digest file ({exc}); lower "
                "--max-columns or --temp-mb, or free disk space",
            ) from None
        self.files[name] = handle
        return handle

    def __getitem__(self, name: str) -> DigestFile:
        return self.files[name]

    def drop(self, name: str) -> None:
        handle = self.files.pop(name, None)
        if handle is not None:
            handle.delete()

    def close(self) -> None:
        """Flush every handle so the files can be read back by path."""
        for handle in self.files.values():
            handle.close()

    def close_all(self) -> None:
        self.close()
        self.files.clear()


def _train_pass(
    path: Path,
    schema: Schema,
    plan: _Plan,
    sink: _Sink,
    *,
    wanted: np.ndarray | None,
    class_file: DigestFile | None,
    budget: ResourceBudget,
    token: CancelToken,
    deadline: Deadline,
    progress: ProgressFn,
    na_values: tuple[str, ...] | None = None,
    keep_default_na: bool = True,
) -> _TrainResult:
    columns = schema.columns
    target = plan.target
    row_file = sink.add("rows")
    column_files = {
        name: sink.add(f"col{index:05d}") for index, name in enumerate(columns)
    }
    shared_file = sink.add("shared") if plan.has_test else None
    label_file = sink.add("labels") if plan.has_test else None
    feature_file = sink.add("features") if plan.has_test else None
    pair_file = sink.add("pairs") if plan.has_test else None
    neardup_file = sink.add("neardup") if plan.neardup else None
    group_file = sink.add("group") if plan.group in columns else None
    nulls = {name: 0 for name in columns}
    target_counts: dict[Any, int] | None = {}
    stats = MissingnessStats()
    time_track = _TimeTrack()
    parts: list[pd.DataFrame] = []
    rows = 0
    target_seen = 0
    for chunk in iter_chunks(
        path,
        schema,
        budget,
        token,
        deadline,
        progress,
        na_values=na_values,
        keep_default_na=keep_default_na,
    ):
        token.check()
        deadline.check()
        rows += len(chunk)
        if rows > schema.rows:
            raise ScaleError("parse", f"{path.name} grew while it was being read")
        row_file.append(_hash_frame(chunk, columns))
        if class_file is not None:
            # The same per-row class digests the conditional-entropy detector
            # needs, written once here instead of re-derived per candidate.
            class_file.append(_class_labels(chunk[target]))
        if shared_file is not None:
            shared_file.append(_hash_frame(chunk, plan.shared))
            labels = _hash_series(normalized_labels(chunk[target]))
            label_file.append(labels)
            if feature_file is not None:
                features = _hash_frame(chunk, plan.features)
                feature_file.append(features)
                pair_file.append(pair_key(features, labels))
        if neardup_file is not None:
            normalised = _normalise(chunk, plan.features, plan.numeric_both)
            neardup_file.append(_hash_frame(normalised, plan.features))
        for name in columns:
            series = chunk[name]
            mask = series.isna().to_numpy(dtype=bool)
            missing = int(mask.sum())
            nulls[name] += missing
            column_files[name].append(
                _hash_series(series if not missing else series[~mask])
            )
        if target_counts is not None:
            for key, value in chunk[target].dropna().value_counts().items():
                clean = key.item() if hasattr(key, "item") else key
                target_counts[clean] = target_counts.get(clean, 0) + int(value)
                if len(target_counts) > _TARGET_VALUE_CAP:
                    target_counts = None
                    break
        valid = ~chunk[target].isna().to_numpy(dtype=bool)
        if valid.any():
            ordinals = np.flatnonzero(valid) + target_seen
            target_seen += int(ordinals.size)
            chosen = _select(ordinals, wanted)
            if chosen.any():
                selected = chunk.iloc[np.flatnonzero(valid)[chosen]].copy()
                selected[_MARKER] = ordinals[chosen]
                parts.append(selected)
        if group_file is not None:
            series = chunk[plan.group]
            mask = series.isna().to_numpy(dtype=bool)
            group_file.append(_hash_series(series if not mask.any() else series[~mask]))
        stats.add_frame(chunk, target=target, group=plan.group, role="train")
        if plan.time is not None:
            _track_time(time_track, chunk[plan.time], latest=True)
    if rows != schema.rows or target_seen != schema.target_rows:
        raise ScaleError(
            "parse",
            f"{path.name} changed while it was being read ({rows} rows now, "
            f"{schema.rows} when probed)",
        )
    if parts:
        sample = pd.concat(parts, ignore_index=True).sort_values(_MARKER)
        if wanted is not None:
            collected = sample[_MARKER].to_numpy()
            sample = sample.iloc[np.searchsorted(collected, wanted)]
        sample = sample.drop(columns=[_MARKER]).reset_index(drop=True)
    else:
        sample = pd.DataFrame(
            {
                name: pd.Series(dtype=dtype)
                for name, dtype in zip(columns, schema.dtypes)
            }
        )
    return _TrainResult(
        rows=rows,
        nulls=nulls,
        target_counts=target_counts,
        target_nonnull=target_seen,
        sample=sample,
        time=time_track,
        stats=stats,
    )


def _test_pass(
    path: Path,
    schema: Schema,
    plan: _Plan,
    sink: _Sink,
    *,
    known_features: np.ndarray | None,
    group_enabled: bool,
    budget: ResourceBudget,
    token: CancelToken,
    deadline: Deadline,
    progress: ProgressFn,
    stats: MissingnessStats,
    na_values: tuple[str, ...] | None = None,
    keep_default_na: bool = True,
) -> _TestResult:
    shared_file = sink.add("test_shared")
    feature_file = sink.add("test_features")
    pair_file = sink.add("test_pairs") if known_features is not None else None
    neardup_file = sink.add("test_neardup") if plan.neardup else None
    group_file = sink.add("test_group") if group_enabled else None
    time_track = _TimeTrack()
    rows = 0
    hits = 0
    for chunk in iter_chunks(
        path,
        schema,
        budget,
        token,
        deadline,
        progress,
        na_values=na_values,
        keep_default_na=keep_default_na,
    ):
        token.check()
        deadline.check()
        rows += len(chunk)
        if rows > schema.rows:
            raise ScaleError("parse", f"{path.name} grew while it was being read")
        shared_file.append(_hash_frame(chunk, plan.shared))
        features = _hash_frame(chunk, plan.features)
        feature_file.append(features)
        if neardup_file is not None:
            normalised = _normalise(chunk, plan.features, plan.numeric_both)
            neardup_file.append(_hash_frame(normalised, plan.features))
        if known_features is not None:
            hit = _contains(known_features, features)
            hits += int(hit.sum())
            if pair_file is not None and hit.any():
                # An unlabelled test row cannot conflict with a train label.
                values = chunk[plan.target]
                labelled = hit & values.notna().to_numpy(dtype=bool)
                if labelled.any():
                    labels = _hash_series(normalized_labels(values[labelled]))
                    pair_file.append(pair_key(features[labelled], labels))
        if group_file is not None:
            series = chunk[plan.group]
            mask = series.isna().to_numpy(dtype=bool)
            group_file.append(_hash_series(series if not mask.any() else series[~mask]))
        stats.add_frame(chunk, target=plan.target, group=plan.group, role="test")
        if plan.time is not None:
            _track_time(time_track, chunk[plan.time], latest=False)
    if rows != schema.rows:
        raise ScaleError(
            "parse",
            f"{path.name} changed while it was being read ({rows} rows now, "
            f"{schema.rows} when probed)",
        )
    return _TestResult(
        rows=rows,
        feature_hits=hits,
        group_tracked=group_file is not None,
        time=time_track,
    )


def _id_like_findings(
    schema: Schema, target: str, distinct: dict[str, int]
) -> list[Finding]:
    if schema.rows < 50:
        return []
    out: list[Finding] = []
    for name, dtype in zip(schema.columns, schema.dtypes):
        if name == target:
            continue
        kind = _dtype_kind(dtype)
        if kind not in "OSUiuf":
            continue
        numeric = kind in "iuf"
        if numeric and not ID_NAME.search(str(name)):
            continue
        ratio = distinct[name] / schema.rows
        if ratio >= 0.98:
            out.append(id_like_finding(name, ratio, numeric, 0.98))
    return out


def _class_entropy(
    classes: DigestFile,
    rows: int,
    budget: ResourceBudget,
    workspace: TempWorkspace,
    token: CancelToken,
) -> float | None:
    """Entropy of the target's classes in nats, or None for a single class."""
    path = sorted_all(classes, workspace.path, budget, "classes", token)
    try:
        stats = scan_runs(path, budget.block_values, token)
    finally:
        path.unlink(missing_ok=True)
    if stats.distinct < 2:
        return None
    base = (rows * math.log(rows) - stats.sum_count_log_count) / rows
    return base if base > 0 else None


def _categorical_candidate(
    schema: Schema, train: _TrainResult, name: str, dtype: str, unique: int
) -> bool:
    """The candidate rule: a complete, low-cardinality object column."""
    if schema.rows < 50 or _dtype_kind(dtype) != "O":
        return False
    if unique < 10 or unique * 2 > schema.rows:
        return False
    return not train.nulls[name]


def _categorical_finding(
    name: str,
    position: int,
    values: DigestFile,
    classes: DigestFile,
    rows: int,
    base: float,
    budget: ResourceBudget,
    workspace: TempWorkspace,
    sink: _Sink,
    token: CancelToken,
    deadline: Deadline,
    skipped: dict[str, str],
) -> Finding | None:
    """One exact conditional-entropy gain, from the digests ingest wrote.

    ``values`` is the column's own digest file, still in row order, so pairing
    it with the class digests needs no parse and no re-hash.  The pair file is
    the only new temporary: its multiplicity sort gives the joint entropy, and
    the value file's gives the marginal.
    """
    changed = f"categorical_target_leaks:{name}"
    if values.count != rows or classes.count != rows:
        skipped[changed] = "the column changed while it was being read"
        return None
    deadline.check()
    pair_name = f"pair{position:05d}"
    pair_file = sink.add(pair_name)
    pair_path: Path | None = None
    try:
        class_blocks = classes.blocks(budget.block_values)
        for block in values.blocks(budget.block_values):
            token.check()
            class_block = next(class_blocks, None)
            if class_block is None or class_block.size != block.size:
                skipped[changed] = "the column changed while it was being read"
                return None
            pair_file.append(pair_key(block, class_block))
        pair_path = sorted_all(pair_file, workspace.path, budget, pair_name, token)
    finally:
        sink.drop(pair_name)
    value_path = sorted_all(
        values, workspace.path, budget, f"values{position:05d}", token
    )
    try:
        value_stats = scan_runs(value_path, budget.block_values, token)
        pair_stats = scan_runs(pair_path, budget.block_values, token)
    finally:
        value_path.unlink(missing_ok=True)
        pair_path.unlink(missing_ok=True)
    if value_stats.total != rows:
        skipped[changed] = "the column changed while it was being read"
        return None
    conditional = (
        value_stats.sum_count_log_count - pair_stats.sum_count_log_count
    ) / rows
    gain = 1.0 - max(0.0, conditional) / base
    if gain < 0.8:
        return None
    return categorical_target_finding(name, gain, value_stats.distinct, rows)


def _audit_payload(
    schema: Schema,
    nulls: dict[str, int],
    distinct: dict[str, int],
    *,
    duplicate_rows: int,
    target: str,
    target_counts: dict[Any, int] | None,
    target_nonnull: int,
    smallest_class: int,
) -> dict[str, Any]:
    rows = schema.rows
    payload: dict[str, Any] = {
        "rows": rows,
        "cols": schema.column_count,
        "duplicate_rows": duplicate_rows,
        "null_rate": {
            name: round(nulls[name] / rows, 4) for name in schema.columns if nulls[name]
        },
        "cardinality": {name: int(distinct[name]) for name in schema.columns},
    }
    if target in schema.columns:
        if target_counts is not None and target_counts:
            total = sum(target_counts.values())
            ordered = sorted(
                target_counts.items(), key=lambda item: (-item[1], str(item[0]))
            )
            payload["target_distribution"] = {
                str(key): round(value / total, 4) for key, value in ordered
            }
            payload["minority_rate"] = round(min(target_counts.values()) / total, 6)
        elif target_counts is not None:
            # Every target cell is null: pandas' value_counts is empty.
            payload["target_distribution"] = {}
            payload["minority_rate"] = float("nan")
        else:
            payload["minority_rate"] = round(smallest_class / target_nonnull, 6)
    return payload


@_translate_resource_errors
def audit_large(
    train_path: str | Path,
    target: str,
    budget: ResourceBudget | None = None,
    *,
    test_path: str | Path | None = None,
    time_col: str | None = None,
    group_col: str | None = None,
    threshold: float = 0.95,
    token: CancelToken | None = None,
    progress: ProgressFn | None = None,
    settings: MissingnessSettings | None = None,
    na_values: object = None,
    keep_default_na: bool = True,
) -> ScaleAudit:
    """Audit one dataset (and optional test split) without loading it.

    Raises :class:`ScaleError` when an input, memory, disk or time budget is
    exceeded, when the stream cannot be parsed, or when the caller cancels.
    A failed audit never returns a partial result.
    """
    try:
        na_values = parse_na_values(na_values)
    except (TypeError, ValueError) as exc:
        raise ScaleError("input", str(exc)) from None
    if not isinstance(keep_default_na, bool):
        raise ScaleError("input", "keep_default_na must be true or false")
    started = time.monotonic()
    stages = _Stages()
    budget = budget or ResourceBudget()
    preflight_memory(budget)
    token = token or CancelToken()
    deadline = Deadline(budget.timeout_seconds)
    train = Path(train_path)
    test = Path(test_path) if test_path is not None else None
    total_bytes = train.stat().st_size + (test.stat().st_size if test else 0)
    if total_bytes > budget.max_total_bytes:
        raise ScaleError(
            "input",
            f"the audit covers {total_bytes / MIB:.1f} MiB across "
            f"{2 if test else 1} file(s), over the "
            f"{budget.max_total_bytes / MIB:.1f} MiB combined limit; raise "
            "--max-total-mb or audit fewer files",
        )
    validate_prefix(train)
    train_limits = scan_record_limits(train, budget, token, deadline)
    test_limits = None
    if test is not None:
        validate_prefix(test)
        test_limits = scan_record_limits(test, budget, token, deadline)
    train_schema = probe(
        train,
        budget,
        token,
        deadline,
        target=target,
        record_bytes=train_limits.record_bytes,
        na_values=na_values,
        keep_default_na=keep_default_na,
    )
    if target not in train_schema.columns:
        raise ScaleError("input", f"target column {target!r} not found in {train.name}")
    if time_col is not None and time_col not in train_schema.columns:
        raise ScaleError("input", f"time column {time_col!r} not found in {train.name}")
    test_schema = (
        probe(
            test,
            budget,
            token,
            deadline,
            record_bytes=test_limits.record_bytes,
            na_values=na_values,
            keep_default_na=keep_default_na,
        )
        if test is not None
        else None
    )
    if (
        time_col is not None
        and test_schema is not None
        and time_col not in test_schema.columns
    ):
        raise ScaleError("input", f"time column {time_col!r} not found in {test.name}")
    stages.mark("probe")
    train_kinds = dict(zip(train_schema.columns, train_schema.dtypes))
    shared: tuple[str, ...] = ()
    features: tuple[str, ...] = ()
    numeric_both: frozenset[str] = frozenset()
    if test_schema is not None:
        shared = tuple(
            name for name in train_schema.columns if name in test_schema.columns
        )
        features = tuple(name for name in shared if name != target)
        test_kinds = dict(zip(test_schema.columns, test_schema.dtypes))
        numeric_both = frozenset(
            name
            for name in features
            if _is_numeric(train_kinds[name]) and _is_numeric(test_kinds[name])
        )
    neardup = test_schema is not None and 0 < len(features) <= _NEARDUP_MAX_COLUMNS
    plan = _Plan(
        target=target,
        has_test=test_schema is not None,
        shared=shared,
        features=features,
        numeric_both=numeric_both,
        neardup=neardup,
        group=group_col,
        time=time_col,
    )
    needed = planned_temp_bytes(train_schema.rows, train_schema.column_count)
    if needed > budget.temp_bytes:
        raise ScaleError(
            "disk",
            f"this dataset needs about {needed / MIB:.0f} MiB of temporary "
            f"space but the temp budget is {budget.temp_bytes / MIB:.0f} MiB; "
            "raise --temp-mb or audit a smaller file",
        )
    preflight(
        budget,
        Path(budget.temp_dir) if budget.temp_dir else Path(tempfile.gettempdir()),
        needed,
    )
    report = progress or no_progress
    workspace = TempWorkspace(budget)
    sink = _Sink(workspace)
    skipped: dict[str, str] = {}
    try:
        wanted = None
        if train_schema.target_rows > _SAMPLE_ROWS:
            wanted = (
                np.random.RandomState(0)
                .permutation(train_schema.target_rows)[:_SAMPLE_ROWS]
                .copy()
            )
        wanted_sorted = np.sort(wanted) if wanted is not None else None
        if test_schema is not None and len(features) > _NEARDUP_MAX_COLUMNS:
            skipped["near_duplicate_overlap"] = (
                f"more than {_NEARDUP_MAX_COLUMNS} shared feature columns"
            )
        # Only a complete object column can be a conditional-entropy
        # candidate, so only such a file has class digests to pair with.
        class_file = None
        if train_schema.rows >= 50 and any(
            name != target and _dtype_kind(dtype) == "O"
            for name, dtype in zip(train_schema.columns, train_schema.dtypes)
        ):
            class_file = sink.add("classes")
        train_result = _train_pass(
            train,
            train_schema,
            plan,
            sink,
            wanted=wanted_sorted,
            class_file=class_file,
            budget=budget,
            token=token,
            deadline=deadline,
            progress=report,
            na_values=na_values,
            keep_default_na=keep_default_na,
        )
        sink.close()
        stages.mark("ingest")
        token.check()
        workspace.check()
        distinct: dict[str, int] = {}
        target_key = ""
        categorical: list[tuple[int, Finding]] = []
        categorical_seconds = 0.0
        class_base = None
        if class_file is not None:
            fold = time.monotonic()
            class_base = _class_entropy(
                class_file, train_schema.rows, budget, workspace, token
            )
            categorical_seconds += time.monotonic() - fold
        for index, (name, dtype) in enumerate(
            zip(train_schema.columns, train_schema.dtypes)
        ):
            key = f"col{index:05d}"
            distinct[name] = distinct_count(
                sink[key], workspace.path, budget, key, token
            )
            if name == target:
                target_key = key
                continue
            if (
                class_file is not None
                and class_base is not None
                and _categorical_candidate(
                    train_schema, train_result, name, dtype, distinct[name]
                )
            ):
                fold = time.monotonic()
                finding = _categorical_finding(
                    name,
                    index,
                    sink[key],
                    class_file,
                    train_schema.rows,
                    class_base,
                    budget,
                    workspace,
                    sink,
                    token,
                    deadline,
                    skipped,
                )
                categorical_seconds += time.monotonic() - fold
                if finding is not None:
                    categorical.append((index, finding))
            sink.drop(key)
        duplicate_rows = train_schema.rows - distinct_count(
            sink["rows"], workspace.path, budget, "rows", token
        )
        sink.drop("rows")
        group_sorted = None
        group_stats = None
        if "group" in sink.files:
            group_all = sorted_all(
                sink["group"], workspace.path, budget, "group", token
            )
            sink.drop("group")
            group_stats = scan_runs(group_all, budget.block_values, token)
            group_sorted, _ = unique_from_sorted(
                group_all,
                workspace.file("group-unique.u64"),
                budget.block_values,
                token,
            )
            group_all.unlink(missing_ok=True)
        stages.add("categorical", categorical_seconds)
        stages.mark("distinct", exclude=categorical_seconds)
        token.check()
        workspace.check()
        test_result = None
        known_features = None
        train_pair_path = None
        train_neardup_path = None
        feature_path = None
        if test_schema is not None and features:
            feature_path, feature_count = sorted_unique(
                sink["features"], workspace.path, budget, "features", token
            )
            train_pair_path, _ = sorted_unique(
                sink["pairs"], workspace.path, budget, "pairs", token
            )
            if feature_count * 8 <= max(budget.memory_bytes // 2, 8 * MIB):
                known_features = np.fromfile(feature_path, dtype=np.uint64)
            if neardup:
                train_neardup_path, _ = sorted_unique(
                    sink["neardup"], workspace.path, budget, "neardup", token
                )
        elif test_schema is not None:
            skipped["feature_overlap"] = "no shared feature columns"
        sink.drop("labels")
        if test_schema is not None:
            group_enabled = (
                group_sorted is not None
                and group_col is not None
                and group_col in test_schema.columns
            )
            test_result = _test_pass(
                test,
                test_schema,
                plan,
                sink,
                known_features=known_features,
                group_enabled=group_enabled,
                budget=budget,
                token=token,
                deadline=deadline,
                progress=report,
                stats=train_result.stats,
                na_values=na_values,
                keep_default_na=keep_default_na,
            )
            sink.close()
        stages.mark("test")
        token.check()
        workspace.check()
        findings: list[Finding] = []
        if train_schema.column_count > 1:
            findings.extend(
                single_feature_leaks(train_result.sample, target, threshold)
            )
            findings.extend(target_composition_leaks(train_result.sample, target))
        findings.extend(_id_like_findings(train_schema, target, distinct))
        categorical.sort(key=lambda item: item[0])
        findings.extend(finding for _index, finding in categorical)
        workspace.check()
        if test_schema is not None and test_result is not None:
            findings.extend(
                dtype_drift_types(
                    train_schema.columns,
                    train_schema.dtypes,
                    test_schema.columns,
                    test_schema.dtypes,
                )
            )
            shared_sorted, _ = sorted_unique(
                sink["shared"], workspace.path, budget, "shared", token
            )
            shared_hits = count_members(
                sink["test_shared"].path, shared_sorted, budget.block_values, token
            )
            if shared_hits:
                findings.append(split_overlap_finding(shared_hits, test_result.rows))
            elif features:
                hits = test_result.feature_hits
                if known_features is None and feature_path is not None:
                    # Too many distinct train feature vectors to hold in
                    # memory: count membership from the file instead of
                    # silently reporting no overlap.
                    hits = count_members(
                        sink["test_features"].path,
                        feature_path,
                        budget.block_values,
                        token,
                    )
                    skipped["feature_overlap_conflicts"] = (
                        "the train feature set is larger than half the memory budget"
                    )
                conflicts = 0
                if known_features is not None and "test_pairs" in sink.files:
                    pair_sorted, pair_count = sorted_unique(
                        sink["test_pairs"],
                        workspace.path,
                        budget,
                        "test_pairs",
                        token,
                    )
                    shared_pairs = _intersection_count(
                        pair_sorted, train_pair_path, workspace, budget, token
                    )
                    pair_sorted.unlink(missing_ok=True)
                    conflicts = pair_count - shared_pairs
                if hits:
                    findings.append(
                        feature_overlap_finding(
                            shared=hits,
                            examined=test_result.rows,
                            total_test=test_result.rows,
                            total_train=train_schema.rows,
                            sampled=False,
                            conflicts=max(conflicts, 0),
                        )
                    )
                elif train_neardup_path is not None and "test_neardup" in sink.files:
                    matches = count_members(
                        sink["test_neardup"].path,
                        train_neardup_path,
                        budget.block_values,
                        token,
                    )
                    if matches:
                        findings.append(
                            near_duplicate_finding(
                                matches=matches,
                                examined=test_result.rows,
                                total_test=test_result.rows,
                                total_train=train_schema.rows,
                                sampled=False,
                            )
                        )
            if plan.time is not None:
                overlap = _temporal_finding(
                    time_col, train_result.time, test_result.time
                )
                if overlap is not None:
                    findings.append(overlap)
        if group_col is not None:
            if group_col not in train_schema.columns:
                findings.extend(group_risk(pd.DataFrame(), group_col))
            elif group_sorted is not None and group_stats is not None:
                share = (group_stats.total - group_stats.singletons) / max(
                    train_schema.rows, 1
                )
                if share >= 0.5:
                    findings.append(group_risk_finding(group_col, share))
            if (
                group_sorted is not None
                and test_result is not None
                and test_result.group_tracked
            ):
                test_group_sorted, _ = sorted_unique(
                    sink["test_group"],
                    workspace.path,
                    budget,
                    "test_group",
                    token,
                )
                shared_groups_path = workspace.file("shared-groups.u64")
                shared_groups = intersection_file(
                    group_sorted,
                    test_group_sorted,
                    shared_groups_path,
                    budget.block_values,
                    token,
                )
                if shared_groups:
                    affected = count_members(
                        sink["test_group"].path,
                        shared_groups_path,
                        budget.block_values,
                        token,
                    )
                    findings.append(
                        group_overlap_finding(
                            group_col, shared_groups, affected, test_result.rows
                        )
                    )
                shared_groups_path.unlink(missing_ok=True)
        stages.mark("overlaps")
        train_result.stats.apply_distinct(
            {
                name: distinct[name]
                for name in train_schema.columns
                if name != target and name != group_col
            },
            distinct.get(target, 0),
        )
        missing_report = report_from_stats(train_result.stats, settings)
        findings.extend(missing_report.findings)
        smallest = 0
        if train_result.target_counts is None and train_result.target_nonnull:
            target_path = sorted_all(
                sink[target_key], workspace.path, budget, "target", token
            )
            smallest = scan_runs(target_path, budget.block_values, token).smallest
            target_path.unlink(missing_ok=True)
        if target_key:
            sink.drop(target_key)
        stages.mark("detectors")
        audit = _audit_payload(
            train_schema,
            train_result.nulls,
            distinct,
            duplicate_rows=duplicate_rows,
            target=target,
            target_counts=train_result.target_counts,
            target_nonnull=train_result.target_nonnull,
            smallest_class=smallest,
        )
        if train_result.target_counts is None:
            skipped["target_distribution"] = (
                f"target has more than {_TARGET_VALUE_CAP:,} distinct values"
            )
        peak = workspace.peak
        stages.mark("payload")
        summary = {
            "engine": "leaklens.scale",
            "rows": train_schema.rows,
            "columns": train_schema.column_count,
            "files": 2 if test_schema is not None else 1,
            "input_bytes": total_bytes,
            "chunk_rows": budget.chunk_rows,
            "duration_ms": int((time.monotonic() - started) * 1000),
            "timings": stages.seconds,
            "temp_bytes": peak,
            "sample_rows": {"single_feature_leaks": len(train_result.sample)},
            "test_rows": test_result.rows if test_result is not None else None,
            "budget": budget.public_dict(),
        }
        return ScaleAudit(
            findings=findings,
            audit=audit,
            missingness=missing_report,
            summary=summary,
            skipped=skipped,
        )
    finally:
        sink.close_all()
        workspace.cleanup()


def _intersection_count(
    left: Path,
    right: Path,
    workspace: TempWorkspace,
    budget: ResourceBudget,
    token: CancelToken,
) -> int:
    """Sorted-unique intersection size of two sorted-unique digest files."""
    target = workspace.file("intersection.u64")
    try:
        return intersection_file(left, right, target, budget.block_values, token)
    finally:
        target.unlink(missing_ok=True)


def _temporal_finding(
    time_col: str, train: _TimeTrack, test: _TimeTrack
) -> Finding | None:
    if not train.seen or not test.seen:
        return None
    latest = train.latest
    earliest = test.earliest
    if latest is None or earliest is None:
        return None
    if train.naive and test.naive:
        latest = latest.tz_localize(None)
        earliest = earliest.tz_localize(None)
    if latest > earliest:
        return temporal_overlap_finding(time_col, latest, earliest)
    return None


@_translate_resource_errors
def describe_large(
    path: str | Path,
    budget: ResourceBudget | None = None,
    *,
    token: CancelToken | None = None,
    progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """Bounded metadata and preview for the workspace inspector."""
    budget = budget or ResourceBudget()
    preflight_memory(budget)
    token = token or CancelToken()
    deadline = Deadline(budget.timeout_seconds)
    source = Path(path)
    validate_prefix(source)
    limits = scan_record_limits(source, budget, token, deadline)
    schema = probe(
        source,
        budget,
        token,
        deadline,
        record_bytes=limits.record_bytes,
    )
    needed = planned_temp_bytes(schema.rows, schema.column_count)
    if needed > budget.temp_bytes:
        raise ScaleError(
            "disk",
            f"inspecting this dataset needs about {needed / MIB:.0f} MiB of "
            f"temporary space but the temp budget is "
            f"{budget.temp_bytes / MIB:.0f} MiB; raise --temp-mb",
        )
    preflight(
        budget,
        Path(budget.temp_dir) if budget.temp_dir else Path(tempfile.gettempdir()),
        needed,
    )
    report = progress or no_progress
    workspace = TempWorkspace(budget)
    sink = _Sink(workspace)
    try:
        for index in range(schema.column_count):
            sink.add(f"col{index:05d}")
        nulls = {name: 0 for name in schema.columns}
        rows = 0
        for chunk in iter_chunks(source, schema, budget, token, deadline, report):
            token.check()
            rows += len(chunk)
            for index, name in enumerate(schema.columns):
                series = chunk[name]
                mask = series.isna().to_numpy(dtype=bool)
                nulls[name] += int(mask.sum())
                sink[f"col{index:05d}"].append(
                    _hash_series(series if not mask.any() else series[~mask])
                )
        if rows != schema.rows:
            raise ScaleError("parse", f"{source.name} changed while it was being read")
        sink.close()
        distinct = {
            name: distinct_count(
                sink[f"col{index:05d}"],
                workspace.path,
                budget,
                f"col{index:05d}",
                token,
            )
            for index, name in enumerate(schema.columns)
        }
        workspace.check()
    finally:
        sink.close_all()
        workspace.cleanup()
    columns = [
        {
            "name": str(name)[:_MAX_COLUMN_NAME_CHARS],
            "dtype": str(dtype)[:_MAX_DTYPE_CHARS],
            "null_rate": round(nulls[name] / rows, 4),
            "unique": int(distinct[name]),
        }
        for name, dtype in zip(schema.columns, schema.dtypes)
    ]
    candidates = [
        item["name"]
        for item in columns
        if 1 < item["unique"] <= 20
        and item["unique"] < max(2, int(rows * 0.95))
        and item["null_rate"] < 0.5
    ][:12]
    preview = [
        {str(column): _safe_cell(value) for column, value in row.items()}
        for row in read_head(source, _PREVIEW_ROWS)
    ]
    return {
        "rows": rows,
        "columns": columns,
        "preview": preview,
        "target_candidates": candidates,
        "limits": budget.public_dict(),
    }
