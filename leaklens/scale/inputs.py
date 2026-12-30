"""Chunked dataset reading with whole-file dtype resolution.

A 1 GiB CSV cannot be parsed into one frame on an 8 GB laptop, so it is read
in chunks.  Chunked reads have one correctness trap: pandas infers a dtype per
chunk, so a column that is integer in the first chunk and contains an empty
cell in the third would become ``int64`` in one chunk and ``float64`` in
another, and the hashes of equal rows would diverge from a whole-file parse.

The fix is one bounded inference pass (:func:`probe`) that merges the chunk
dtypes with pandas' own whole-file rules, then a second pass that casts every
chunk to the resolved dtype.  Values, column order and null semantics are the
ones ``read_dataset`` produces; only the memory profile differs.
"""

from __future__ import annotations

import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..readers import parse_na_values
from .budget import (
    CancelToken,
    Deadline,
    ProgressFn,
    ResourceBudget,
    ScaleError,
    no_progress,
)

MIB = 1024 * 1024
_SCAN_BLOCK = 1024 * 1024
_QUOTE = 34
_NEWLINE = 10
_QUOTE_RUN_CAP = 4096


@dataclass(frozen=True)
class RecordLimits:
    """Largest field and logical record measured by :func:`scan_record_limits`."""

    field_bytes: int = 0
    record_bytes: int = 0


STREAMABLE_SUFFIXES = frozenset(
    {".csv", ".tsv", ".txt", ".jsonl", ".ndjson", ".parquet"}
)
IN_MEMORY_SUFFIXES = frozenset({".json", ".xlsx", ".feather"})

_MAX_COLUMN_NAME_CHARS = 120
_CONTROL_NAME = set(range(0x20)) | {0x7F}


@dataclass(frozen=True)
class Schema:
    """Resolved column names and dtypes for one stream."""

    columns: tuple[str, ...]
    dtypes: tuple[str, ...]
    delimiter: str = ","
    rows: int = 0
    byte_count: int = 0
    # Non-null target rows, needed to reproduce pandas' sample positions.
    target_rows: int = 0
    # Largest logical record measured before parsing; 0 means "not measured".
    max_record_bytes: int = 0

    @property
    def column_count(self) -> int:
        return len(self.columns)


def suffix(path: Path | str) -> str:
    text = str(path)
    dot = text.rfind(".")
    slash = max(text.rfind("/"), text.rfind("\\"))
    return text[dot:].lower() if dot > slash else ""


def streamable(path: Path | str) -> bool:
    return suffix(path) in STREAMABLE_SUFFIXES


def _reject_archive_input(path: Path) -> None:
    """Fail closed on gzip/ZIP content instead of parsing it as text."""
    ext = suffix(path)
    if ext in {".gz", ".zip"}:
        raise ScaleError(
            "format",
            f"{path.name}: compressed archive input is not supported by the "
            "streaming engine; extract it or use --stream never",
        )
    try:
        with open(path, "rb") as handle:
            head = handle.read(8)
    except OSError:
        return
    if head[:2] == b"\x1f\x8b" or (
        head[:4] in {b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"}
        and zipfile.is_zipfile(path)
    ):
        raise ScaleError(
            "format",
            f"{path.name}: compressed archive input is not supported by "
            "the streaming engine; extract it or use --stream never",
        )


def _require_streamable(path: Path) -> str:
    ext = suffix(path)
    if ext in STREAMABLE_SUFFIXES:
        _reject_archive_input(path)
        return ext
    if ext in IN_MEMORY_SUFFIXES:
        raise ScaleError(
            "format",
            f"{ext} input must be parsed in one piece; the streaming engine "
            "accepts CSV, TSV, JSON Lines, Parquet. Convert it to CSV or raise "
            "--max-bytes and use --stream never.",
        )
    _reject_archive_input(path)
    # The CLI has always treated an unknown suffix as CSV.
    return ".csv"


def _na_options(
    na_values: object, keep_default_na: object
) -> tuple[tuple[str, ...] | None, bool]:
    try:
        normalized = parse_na_values(na_values)
    except (TypeError, ValueError) as exc:
        raise ScaleError("input", str(exc)) from None
    if not isinstance(keep_default_na, bool):
        raise ScaleError("input", "keep_default_na must be true or false")
    return normalized, keep_default_na


def _read_chunks(
    path: Path,
    ext: str,
    chunk_rows: int,
    delimiter: str,
    *,
    columns: list[str] | None = None,
    na_values: tuple[str, ...] | None = None,
    keep_default_na: bool = True,
) -> Iterator[pd.DataFrame]:
    """Yield parsed chunks without dtype casting."""
    na_kwargs: dict[str, object] = {}
    if na_values is not None or not keep_default_na:
        if ext not in {".csv", ".tsv"}:
            raise ScaleError(
                "format",
                f"NA declaration only applies to CSV and TSV input, not {ext}",
            )
        na_kwargs["keep_default_na"] = keep_default_na
        if na_values is not None:
            na_kwargs["na_values"] = list(na_values)
    try:
        if ext in {".csv", ".txt"}:
            yield from pd.read_csv(
                path,
                chunksize=chunk_rows,
                sep=delimiter,
                on_bad_lines="error",
                low_memory=False,
                **na_kwargs,
            )
        elif ext == ".tsv":
            yield from pd.read_csv(
                path,
                chunksize=chunk_rows,
                sep="\t",
                on_bad_lines="error",
                low_memory=False,
                **na_kwargs,
            )
        elif ext in {".jsonl", ".ndjson"}:
            yield from pd.read_json(path, lines=True, chunksize=chunk_rows)
        elif ext == ".parquet":
            yield from _parquet_chunks(path, chunk_rows)
        else:  # pragma: no cover - guarded by _require_streamable
            raise ScaleError("format", f"{ext} is not streamable")
    except ScaleError:
        raise
    except pd.errors.EmptyDataError:
        raise ScaleError("parse", f"the file is empty: {path.name}") from None
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        detail = " ".join(str(exc).split())[:300]
        raise ScaleError(
            "parse", f"{path.name} could not be parsed: {detail}"
        ) from None


def _parquet_chunks(path: Path, chunk_rows: int) -> Iterator[pd.DataFrame]:
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        raise ScaleError(
            "format",
            'Parquet input needs pyarrow: pip install "leaklens-ml[parquet]"',
        ) from None
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=chunk_rows):
        frame = batch.to_pandas()
        if not frame.empty:
            yield frame


def _merge_dtype(seen: list[str]) -> str:
    """Pandas' whole-file dtype rule applied to the dtypes of every chunk."""
    names = set(seen)
    integer = {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}
    floating = {"float16", "float32", "float64"}
    if names <= integer:
        return "int64"
    if names <= integer | floating:
        return "float64"
    if names == {"bool"}:
        return "bool"
    if all(name.startswith("datetime64") for name in names):
        return "datetime64[ns]"
    if names == {"string"}:
        return "string"
    if names <= {"str", "string", "object"}:
        return "str" if "str" in names else "object"
    if len(names) == 1:
        # Parquet and JSON Lines can yield extension dtypes (Int64, category,
        # boolean); keep them so dtype comparisons match the in-memory parse.
        return next(iter(names))
    return "object"


def _cast_chunk(
    frame: pd.DataFrame, schema: Schema, rows_before: int, path: Path
) -> pd.DataFrame:
    for name, target in zip(schema.columns, schema.dtypes):
        current = frame[name].dtype
        if str(current) == target:
            continue
        try:
            if target == "int64":
                frame[name] = frame[name].astype("int64")
            elif target == "float64":
                frame[name] = frame[name].astype("float64")
            elif target == "bool":
                frame[name] = frame[name].astype("bool")
            elif target == "datetime64[ns]":
                frame[name] = pd.to_datetime(frame[name])
            elif target == "str":
                frame[name] = frame[name].astype("str")
            else:
                frame[name] = frame[name].astype("object")
        except (TypeError, ValueError):
            raise ScaleError(
                "parse",
                f"{path.name}: column {name!r} changes type near row "
                f"{rows_before + 1:,} ({current} vs {target}); the streaming "
                "engine needs one consistent type per column",
            ) from None
    return frame


def _validate_columns(columns: list[str], budget: ResourceBudget, path: Path) -> None:
    seen: set[str] = set()
    for raw in columns:
        name = str(raw)
        if not name or any(ord(ch) in _CONTROL_NAME for ch in name):
            raise ScaleError(
                "input",
                f"{path.name}: a column name is empty or has control characters",
            )
        if len(name) > _MAX_COLUMN_NAME_CHARS:
            raise ScaleError(
                "input",
                f"{path.name}: column names must be at most "
                f"{_MAX_COLUMN_NAME_CHARS} characters",
            )
        if name in seen:
            raise ScaleError("input", f"{path.name}: duplicate column name {name!r}")
        seen.add(name)
    if len(columns) > budget.max_columns:
        raise ScaleError(
            "input",
            f"{path.name} has {len(columns):,} columns; the limit is "
            f"{budget.max_columns:,} (raise --max-columns)",
        )


def _quote_toggles(block: np.ndarray) -> np.ndarray:
    """One toggle at the last quote of every odd-length quote run.

    ``""`` inside a quoted field is an escaped quote (two quotes, no state
    change); a run of three is an escaped quote plus a real toggle.  Runs never
    span blocks because :func:`scan_record_limits` extends a block that ends on
    a quote.
    """
    quote = block == _QUOTE
    if not quote.any():
        return np.zeros(block.size, dtype=np.uint8)
    previous = np.empty_like(quote)
    previous[0] = False
    previous[1:] = quote[:-1]
    starts = quote & ~previous
    run_index = np.cumsum(starts) - 1
    counts = np.bincount(run_index[quote])
    following = np.empty_like(quote)
    following[:-1] = quote[1:]
    following[-1] = False
    last = quote & ~following
    toggles = np.zeros(block.size, dtype=np.uint8)
    toggles[last] = (counts % 2).astype(np.uint8)[run_index[last]]
    return toggles


def scan_record_limits(
    path: Path,
    budget: ResourceBudget,
    token: CancelToken | None = None,
    deadline: Deadline | None = None,
) -> RecordLimits:
    """Measure the largest field and logical record before pandas parses.

    CSV quoting is respected, so a delimiter or newline inside a quoted field
    does not split it, and a field that spans physical lines is measured as one
    record.  JSON Lines has no quoted newlines, so each physical line is one
    record and the field cap does not apply.  Parquet is columnar and is not
    scanned; its values are already bounded by the chunk budget.
    """
    path = Path(path)
    ext = suffix(path)
    # This is the first module to read the file, so a missing input must be an
    # input error here, not the OSError -> disk translation of the entry points.
    if not path.is_file():
        raise ScaleError("input", f"{path.name} was not found or is not a file")
    _reject_archive_input(path)
    size = path.stat().st_size
    # The per-file cap belongs here too; probe repeats the check for callers
    # that skip the record scan.
    if size > budget.max_bytes:
        raise ScaleError(
            "input",
            f"{path.name} is {size / MIB:.1f} MiB, larger than the "
            f"{budget.max_bytes / MIB:.1f} MiB per-file limit",
        )
    if ext == ".parquet":
        return RecordLimits()
    json_lines = ext in {".jsonl", ".ndjson"}
    delimiter = ord("\t") if ext == ".tsv" else ord(",")
    max_field = 0
    max_record = 0
    field_carry = 0
    record_carry = 0
    state = 0
    consumed = 0
    with open(path, "rb") as handle:
        while True:
            if token is not None:
                token.check()
            if deadline is not None:
                deadline.check()
            block = handle.read(_SCAN_BLOCK)
            if not block:
                break
            if not json_lines and block.endswith(b'"'):
                extra = b""
                while block.endswith(b'"') and len(extra) < _QUOTE_RUN_CAP:
                    more = handle.read(1)
                    if not more:
                        break
                    extra += more
                if block.endswith(b'"') and len(extra) >= _QUOTE_RUN_CAP:
                    raise ScaleError(
                        "input",
                        f"{path.name}: a field contains an implausible run of "
                        "quote characters",
                    )
                block += extra
            array = np.frombuffer(block, dtype=np.uint8)
            if json_lines:
                newlines = np.flatnonzero(array == _NEWLINE)
                if newlines.size:
                    first = record_carry + int(newlines[0])
                    gaps = np.diff(newlines) - 1 if newlines.size > 1 else None
                    max_record = max(
                        max_record,
                        first,
                        int(gaps.max()) if gaps is not None else 0,
                    )
                    record_carry = array.size - int(newlines[-1]) - 1
                else:
                    record_carry += array.size
                max_record = max(max_record, record_carry)
            else:
                toggles = _quote_toggles(array)
                parity = (np.cumsum(toggles, dtype=np.int64) + state) & 1
                boundaries = np.flatnonzero(
                    ((array == delimiter) | (array == _NEWLINE)) & (parity == 0)
                )
                if boundaries.size:
                    first = field_carry + int(boundaries[0])
                    gaps = np.diff(boundaries) - 1 if boundaries.size > 1 else None
                    max_field = max(
                        max_field,
                        first,
                        int(gaps.max()) if gaps is not None else 0,
                    )
                    field_carry = array.size - int(boundaries[-1]) - 1
                else:
                    field_carry += array.size
                max_field = max(max_field, field_carry)
                newlines = np.flatnonzero((array == _NEWLINE) & (parity == 0))
                if newlines.size:
                    first = record_carry + int(newlines[0])
                    gaps = np.diff(newlines) - 1 if newlines.size > 1 else None
                    max_record = max(
                        max_record,
                        first,
                        int(gaps.max()) if gaps is not None else 0,
                    )
                    record_carry = array.size - int(newlines[-1]) - 1
                else:
                    record_carry += array.size
                max_record = max(max_record, record_carry)
                state = int(parity[-1]) if parity.size else state
            consumed += array.size
            if max_field > budget.max_field_bytes:
                raise ScaleError(
                    "input",
                    f"{path.name}: a field is larger than the "
                    f"{budget.max_field_bytes / MIB:g} MiB field limit (before "
                    f"byte {consumed:,}); raise --max-field-mb or fix the record",
                )
            if max_record > budget.max_record_bytes:
                raise ScaleError(
                    "input",
                    f"{path.name}: a record is larger than the "
                    f"{budget.max_record_bytes / MIB:g} MiB record limit (before "
                    f"byte {consumed:,}); raise --max-record-mb or fix the record",
                )
    if max_record > budget.memory_bytes:
        raise ScaleError(
            "memory",
            f"{path.name}: a single record is {max_record / MIB:.1f} MiB, larger "
            f"than the {budget.memory_bytes / MIB:.0f} MiB memory budget; raise "
            "--memory-mb or fix the record",
        )
    return RecordLimits(field_bytes=max_field, record_bytes=max_record)


def probe(
    path: Path,
    budget: ResourceBudget,
    token: CancelToken | None = None,
    deadline: Deadline | None = None,
    *,
    target: str | None = None,
    record_bytes: int = 0,
    na_values: object = None,
    keep_default_na: bool = True,
) -> Schema:
    """One bounded pass resolving dtypes and counting rows.

    The pass is what makes chunked hashing equal whole-file hashing; it also
    measures the file against the row, column, byte and time budgets before
    any detector runs.  When ``target`` is given it also counts the non-null
    target rows, which the sampling detector needs before the ingest pass.
    """
    na_values, keep_default_na = _na_options(na_values, keep_default_na)
    path = Path(path)
    ext = _require_streamable(path)
    size = path.stat().st_size
    if size == 0:
        raise ScaleError("parse", f"the file is empty: {path.name}")
    if size > budget.max_bytes:
        raise ScaleError(
            "input",
            f"{path.name} is {size / MIB:.1f} MiB, larger than the "
            f"{budget.max_bytes / MIB:.1f} MiB per-file limit",
        )
    rows = 0
    target_rows = 0
    dtypes: list[list[str]] = []
    columns: list[str] = []
    for chunk in _read_chunks(
        path,
        ext,
        min(budget.chunk_rows, 200_000),
        ",",
        na_values=na_values,
        keep_default_na=keep_default_na,
    ):
        if token is not None:
            token.check()
        if deadline is not None:
            deadline.check()
        if not columns:
            columns = [str(name) for name in chunk.columns]
            if not columns:
                raise ScaleError("parse", f"{path.name} has no columns")
            _validate_columns(columns, budget, path)
            dtypes = [[] for _ in columns]
        elif [str(name) for name in chunk.columns] != columns:
            raise ScaleError(
                "parse", f"{path.name}: the column header changes partway through"
            )
        rows += len(chunk)
        if target is not None and target in chunk.columns:
            target_rows += int(chunk[target].notna().sum())
        if rows > budget.max_rows:
            raise ScaleError(
                "input",
                f"{path.name} has more than {budget.max_rows:,} rows; raise "
                "--max-rows or split the file",
            )
        for index, name in enumerate(chunk.columns):
            dtypes[index].append(str(chunk[name].dtype))
    if not columns:
        raise ScaleError("parse", f"{path.name} has no data rows")
    return Schema(
        columns=tuple(columns),
        dtypes=tuple(_merge_dtype(seen) for seen in dtypes),
        delimiter=",",
        rows=rows,
        byte_count=size,
        target_rows=target_rows,
        max_record_bytes=record_bytes,
    )


def iter_chunks(
    path: Path,
    schema: Schema,
    budget: ResourceBudget,
    token: CancelToken | None = None,
    deadline: Deadline | None = None,
    progress: ProgressFn | None = None,
    *,
    na_values: object = None,
    keep_default_na: bool = True,
) -> Iterator[pd.DataFrame]:
    """Yield chunks cast to ``schema`` and charge them against the budgets."""
    na_values, keep_default_na = _na_options(na_values, keep_default_na)
    path = Path(path)
    ext = _require_streamable(path)
    rows = 0
    report = progress or no_progress
    # ``chunk_rows`` is a ceiling: a wide frame of 100k rows can be many
    # hundreds of MiB, so the effective chunk shrinks to fit the memory budget.
    chunk_rows = min(
        budget.chunk_rows,
        max(1_000, budget.memory_bytes // (32 * max(schema.column_count, 1))),
    )
    if schema.max_record_bytes > 0:
        # A measured record size is the tightest bound: one chunk of these
        # records must still fit the working-memory budget.
        chunk_rows = min(
            chunk_rows, max(1, budget.memory_bytes // schema.max_record_bytes)
        )
    for chunk in _read_chunks(
        path,
        ext,
        chunk_rows,
        schema.delimiter,
        na_values=na_values,
        keep_default_na=keep_default_na,
    ):
        if token is not None:
            token.check()
        if deadline is not None:
            deadline.check()
        if [str(name) for name in chunk.columns] != list(schema.columns):
            raise ScaleError(
                "parse", f"{path.name}: the column header changes partway through"
            )
        chunk = _cast_chunk(chunk, schema, rows, path)
        rows += len(chunk)
        if rows > budget.max_rows:
            raise ScaleError(
                "input",
                f"{path.name} has more than {budget.max_rows:,} rows; raise "
                "--max-rows or split the file",
            )
        report(rows, int(schema.byte_count * rows / max(schema.rows, 1)))
        yield chunk


def read_head(path: Path, count: int = 5) -> list[dict[str, object]]:
    """The first ``count`` rows as plain dicts, bounded, for previews."""
    path = Path(path)
    ext = _require_streamable(path)
    out: list[dict[str, object]] = []
    for chunk in _read_chunks(path, ext, max(count, 1), ","):
        for record in chunk.head(count - len(out)).to_dict(orient="records"):
            out.append({str(key): value for key, value in record.items()})
        if len(out) >= count:
            break
    return out


def preview_bytes(path: Path, limit: int = 128 * 1024) -> bytes:
    with open(path, "rb") as handle:
        return handle.read(limit)


def validate_prefix(path: Path, limit: int = 128 * 1024) -> None:
    """Cheap content check for a path that will be streamed, not parsed whole.

    The delimiter check matches what the readers actually do (comma for CSV,
    tab for TSV), so a semicolon file cannot pass validation and then arrive
    as a single column.
    """
    head = preview_bytes(path, limit)
    _reject_archive_input(Path(path))
    ext = suffix(path)
    if ext == ".parquet":
        if not head.startswith(b"PAR1"):
            raise ScaleError("format", f"{path.name} is not a Parquet file")
        return
    try:
        text = head.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ScaleError("format", f"{path.name} is not UTF-8 text") from None
    if "\x00" in text:
        raise ScaleError("format", f"{path.name} looks binary, not delimited text")
    if ext in {".jsonl", ".ndjson"}:
        first = next((line for line in text.splitlines() if line.strip()), "")
        if not first.lstrip().startswith("{"):
            raise ScaleError("format", f"{path.name} is not JSON Lines")
        return
    lines = [line for line in text.splitlines() if line.strip()][:50]
    if not lines:
        raise ScaleError("parse", f"{path.name} is empty")
    delimiter = "\t" if ext == ".tsv" else ","
    # A one-column file is legitimate; a file whose header uses a different
    # common separator is the mistake this check exists to catch.
    if delimiter not in lines[0] and any(other in lines[0] for other in (";", "|")):
        raise ScaleError(
            "format",
            f"{path.name} is not {delimiter!r}-separated; save the dataset as a "
            "comma CSV, a tab TSV or JSON Lines",
        )
