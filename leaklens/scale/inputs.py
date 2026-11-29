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

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .budget import (
    CancelToken,
    Deadline,
    ProgressFn,
    ResourceBudget,
    ScaleError,
    no_progress,
)

MIB = 1024 * 1024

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


def _require_streamable(path: Path) -> str:
    ext = suffix(path)
    if ext in STREAMABLE_SUFFIXES:
        return ext
    if ext in IN_MEMORY_SUFFIXES:
        raise ScaleError(
            "format",
            f"{ext} input must be parsed in one piece; the streaming engine "
            "accepts CSV, TSV, JSON Lines, Parquet. Convert it to CSV or raise "
            "--max-bytes and use --stream never.",
        )
    # The CLI has always treated an unknown suffix as CSV.
    return ".csv"


def _read_chunks(
    path: Path,
    ext: str,
    chunk_rows: int,
    delimiter: str,
    *,
    columns: list[str] | None = None,
) -> Iterator[pd.DataFrame]:
    """Yield parsed chunks without dtype casting."""
    try:
        if ext in {".csv", ".txt"}:
            yield from pd.read_csv(
                path,
                chunksize=chunk_rows,
                sep=delimiter,
                on_bad_lines="error",
                low_memory=False,
            )
        elif ext == ".tsv":
            yield from pd.read_csv(
                path,
                chunksize=chunk_rows,
                sep="\t",
                on_bad_lines="error",
                low_memory=False,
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
    if names <= {"str", "string", "object"}:
        return "str" if "str" in names else "object"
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


def probe(
    path: Path,
    budget: ResourceBudget,
    token: CancelToken | None = None,
    deadline: Deadline | None = None,
    *,
    target: str | None = None,
) -> Schema:
    """One bounded pass resolving dtypes and counting rows.

    The pass is what makes chunked hashing equal whole-file hashing; it also
    measures the file against the row, column, byte and time budgets before
    any detector runs.  When ``target`` is given it also counts the non-null
    target rows, which the sampling detector needs before the ingest pass.
    """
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
    for chunk in _read_chunks(path, ext, min(budget.chunk_rows, 200_000), ","):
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
    )


def iter_chunks(
    path: Path,
    schema: Schema,
    budget: ResourceBudget,
    token: CancelToken | None = None,
    deadline: Deadline | None = None,
    progress: ProgressFn | None = None,
) -> Iterator[pd.DataFrame]:
    """Yield chunks cast to ``schema`` and charge them against the budgets."""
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
    for chunk in _read_chunks(path, ext, chunk_rows, schema.delimiter):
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
