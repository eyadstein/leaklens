from __future__ import annotations

import csv
import functools
import importlib.util
import os

import pandas as pd

from .archive import (
    DEFAULT_LIMITS,
    ArchiveFormatError,
    DatasetLimitError,
    check_zip_entry_path,
    open_archive,
    read_header_line,
)
from .archive import suffix as archive_suffix


class SheetSelectionError(ValueError):
    """Raised when ``--sheet`` names no sheet, or more than one case-insensitively."""


class UnsupportedFormatError(ValueError):
    """Raised when a dataset suffix names no supported format.

    There is deliberately no CSV fallback: guessing turned a typo or a binary
    file into a confident-looking audit of the wrong parse (Phase 48).
    """


def _match_sheet(sheet_names, requested):
    """Resolve a sheet name exactly, then case-insensitively if unambiguous."""
    if requested in sheet_names:
        return requested
    folded = [name for name in sheet_names if name.casefold() == requested.casefold()]
    if len(folded) == 1:
        return folded[0]
    available = ", ".join(repr(name) for name in sheet_names)
    if not folded:
        raise SheetSelectionError(
            f"sheet {requested!r} not found; available sheets: {available}"
        )
    raise SheetSelectionError(
        f"sheet {requested!r} is ambiguous; sheets differ only by case: "
        f"{', '.join(repr(name) for name in folded)}"
    )


def _read_excel(source, sheet=None, **kwargs):
    """Read the requested sheet (default: the first) and record what was skipped."""
    with pd.ExcelFile(source) as workbook:
        sheets = list(workbook.sheet_names)
    if not sheets:
        raise ValueError("workbook has no sheets")
    chosen = _match_sheet(sheets, sheet) if sheet is not None else sheets[0]
    if hasattr(source, "seek"):
        source.seek(0)
    frame = pd.read_excel(source, sheet_name=chosen, **kwargs)
    ignored = [name for name in sheets if name != chosen]
    if ignored:
        # The CLI turns this into one clean note; a warning from deep inside a
        # reader is noisy and the API has no stderr to show it on.
        frame.attrs["sheet"] = chosen
        frame.attrs["ignored_sheets"] = ignored
    return frame


# suffix -> (pandas reader, module needed for that format, extra that provides it)
_FORMATS = {
    ".csv": (pd.read_csv, None, None),
    ".tsv": (functools.partial(pd.read_csv, sep="\t"), None, None),
    ".json": (pd.read_json, None, None),
    ".jsonl": (pd.read_json, None, None),
    ".ndjson": (pd.read_json, None, None),
    ".parquet": (pd.read_parquet, "pyarrow", "parquet"),
    ".feather": (pd.read_feather, "pyarrow", "feather"),
    ".xlsx": (_read_excel, "openpyxl", "excel"),
}


MAX_CONTAINER_UNCOMPRESSED_BYTES = DEFAULT_LIMITS.max_uncompressed_bytes  # 256 MiB


def _available(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _suffix(source, name) -> str:
    text = name if name is not None else str(source)
    dot = text.rfind(".")
    slash = max(text.rfind("/"), text.rfind("\\"))
    if dot <= slash:
        return ""
    ext = text[dot:].lower()
    if ext == ".gz":
        # data.json.gz is JSON, not CSV: keep the inner suffix so dispatch and
        # nrows behave, and let the archive layer unwrap the gzip stream.
        inner_dot = text[:dot].rfind(".")
        if inner_dot > slash:
            return text[inner_dot:dot].lower() + ext
    return ext


def _inner_suffix(ext: str) -> str:
    while ext.endswith(".gz"):
        ext = ext[:-3]
    return ext


def _unsupported_format(ext: str) -> UnsupportedFormatError:
    if ext == ".xls":
        return UnsupportedFormatError(
            "legacy Excel .xls is not supported; "
            "save it as .xlsx (Excel: File > Save As) and retry"
        )
    if ext == ".gz":
        return UnsupportedFormatError(
            "compressed input needs a format suffix, for example data.csv.gz"
        )
    shown = ext or "no file extension"
    return UnsupportedFormatError(
        f"unsupported dataset format {shown}; supported: "
        f"{', '.join(_FORMATS)} (optionally .gz or .zip); rename or convert the file"
    )


def _check_zip_entry_path(filename: str, name: str) -> None:
    check_zip_entry_path(filename, name)


def _header_line(source, name=None, archive_limits=None):
    """Bounded first line of a text dataset through the archive boundary."""
    limits = archive_limits or DEFAULT_LIMITS
    display = name or (
        os.fspath(source)
        if isinstance(source, (str, os.PathLike))
        else getattr(source, "name", "upload") or "upload"
    )
    try:
        with open_archive(source, display, limits, seekable=False) as view:
            leaf_ext = archive_suffix(view.name)
            if leaf_ext not in {".csv", ".tsv"}:
                return None
            return read_header_line(
                view.file, display, limits.max_header_bytes, limits.chunk_bytes
            )
    except DatasetLimitError:
        raise
    except (ArchiveFormatError, OSError, ValueError, EOFError):
        return None


def _excel_header(source, sheet=None, archive_limits=None):
    """Header cells of the selected sheet, or None when it cannot be read."""
    try:
        import openpyxl
    except ImportError:
        return None
    limits = archive_limits or DEFAULT_LIMITS
    display = getattr(source, "name", None) or "workbook.xlsx"
    try:
        with open_archive(source, display, limits, seekable=True) as view:
            workbook = openpyxl.load_workbook(view.file, read_only=True, data_only=True)
            try:
                names = list(workbook.sheetnames)
                if not names:
                    return None
                chosen = _match_sheet(names, sheet) if sheet is not None else names[0]
                row = next(
                    workbook[chosen].iter_rows(max_row=1, values_only=True), None
                )
            finally:
                workbook.close()
    except Exception:  # noqa: BLE001 - the real reader reports the parse error
        return None
    if row is None:
        return None
    return ["" if cell is None else str(cell) for cell in row]


def duplicate_header_positions(source, name=None, sheet=None, *, archive_limits=None):
    """Original labels that occur more than once, with their 0-based positions.

    pandas silently renames a repeated CSV/TSV/XLSX header (``a`` becomes
    ``a.1``), so the parsed frame cannot distinguish a duplicate from a genuine
    column named ``a.1``.  Reading the raw header is the only reliable check.
    Formats with inherently unique keys, and undecodable headers, return ``{}``.
    """
    ext = _suffix(source, name)
    inner = _inner_suffix(ext)
    labels = None
    if inner in {".csv", ".tsv"}:
        line = _header_line(source, name, archive_limits)
        if line is None:
            return {}
        try:
            text = line.decode("utf-8-sig").rstrip("\r\n")
        except UnicodeDecodeError:
            return {}
        try:
            labels = next(
                csv.reader([text], delimiter="\t" if inner == ".tsv" else ",")
            )
        except (csv.Error, StopIteration):
            return {}
    elif inner == ".xlsx":
        labels = _excel_header(source, sheet, archive_limits)
    if not labels:
        return {}
    positions = {}
    for index, label in enumerate(labels):
        positions.setdefault(label, []).append(index)
    return {label: seen for label, seen in positions.items() if len(seen) > 1}


def read_dataset(source, name=None, max_rows=None, sheet=None, *, archive_limits=None):
    """Read a dataset from a path or an in-memory buffer, dispatching on suffix.

    A suffix that names no supported format is an error: there is deliberately
    no CSV fallback, because a typo or a binary file would otherwise be audited
    as a confident-looking CSV parse.  Compressed containers are opened through
    :mod:`leaklens.archive`, validated before pandas sees them and bounded by
    explicit source, decompression, ratio, nesting and member limits.
    Optional formats raise ImportError naming the extra that provides them.
    ``sheet`` selects an Excel worksheet by name (default: the first).

    When ``max_rows`` is set, text formats are read with ``nrows`` and the
    resulting frame is checked again.  Exceeding a limit raises
    :class:`DatasetLimitError`; malformed/unsafe archives raise
    :class:`ArchiveFormatError`.
    """
    limits = archive_limits or DEFAULT_LIMITS
    ext = _suffix(source, name)
    requested_inner = _inner_suffix(ext)
    chosen = requested_inner if requested_inner in _FORMATS else ext
    if chosen not in _FORMATS and requested_inner != ".zip" and ext != ".zip":
        raise _unsupported_format(ext)
    if chosen in _FORMATS:
        _, module, extra = _FORMATS[chosen]
        if module and not _available(module):
            raise ImportError(
                f'{ext} input needs {module}: pip install "leaklens-ml[{extra}]"'
            )
        if sheet is not None and chosen != ".xlsx":
            raise SheetSelectionError("--sheet only applies to .xlsx input")
    display_name = name or (
        os.fspath(source)
        if isinstance(source, (str, os.PathLike))
        else getattr(source, "name", "upload") or "upload"
    )
    with open_archive(source, display_name, limits, seekable=True) as view:
        leaf_name = view.name
        leaf_ext = archive_suffix(leaf_name)
        entry = _FORMATS.get(leaf_ext)
        if entry is None:
            if leaf_ext == ".zip":
                raise ArchiveFormatError(
                    f"{display_name}: compressed content has no dataset suffix "
                    f"({leaf_name!r}); name it with the inner format, "
                    "for example data.csv.gz"
                )
            # The archive layer only selects tabular members; this is defense
            # in depth so a member can never fall back to CSV.
            raise _unsupported_format(leaf_ext)
        reader, module, extra = entry
        if module and not _available(module):
            raise ImportError(
                f'{leaf_ext} input needs {module}: pip install "leaklens-ml[{extra}]"'
            )
        if sheet is not None and leaf_ext != ".xlsx":
            raise SheetSelectionError("--sheet only applies to .xlsx input")

        def tagged(frame):
            # The archive layer reports renamed containers; keep the note with
            # the frame instead of printing from deep inside a reader.
            if view.stats.warnings:
                frame.attrs["archive_warnings"] = list(view.stats.warnings)
            return frame

        read_kwargs = (
            {"sheet": sheet} if leaf_ext == ".xlsx" and sheet is not None else {}
        )
        if leaf_ext in {".csv", ".tsv"}:
            read_header_line(
                view.file,
                display_name,
                limits.max_header_bytes,
                limits.chunk_bytes,
            )
            view.file.seek(0)
        if leaf_ext in {".jsonl", ".ndjson"}:
            try:
                if max_rows is None:
                    return tagged(reader(view.file, lines=True))
                df = reader(view.file, lines=True, nrows=max_rows + 1)
            except ValueError as exc:
                raise ValueError(f"malformed JSON Lines input: {display_name}") from exc
            if max_rows is not None and len(df) > max_rows:
                raise DatasetLimitError(
                    f"too many rows (> {max_rows:,}): {display_name}"
                )
            return tagged(df)
        if leaf_ext == ".xlsx":
            try:
                df = reader(view.file, **read_kwargs)
            except (DatasetLimitError, SheetSelectionError, ImportError):
                raise
            except Exception as exc:  # noqa: BLE001 - clean archive error contract
                raise ArchiveFormatError(
                    f"{display_name}: corrupt .xlsx archive data: {exc}"
                ) from None
            if max_rows is not None and len(df) > max_rows:
                raise DatasetLimitError(
                    f"too many rows (> {max_rows:,}): {display_name}"
                )
            return tagged(df)
        if max_rows is None:
            return tagged(reader(view.file, **read_kwargs))
        if leaf_ext == ".csv":
            df = reader(view.file, nrows=max_rows + 1, **read_kwargs)
        else:
            # JSON, TSV, Parquet and Feather readers do not all honour nrows.
            df = reader(view.file, **read_kwargs)
        if len(df) > max_rows:
            raise DatasetLimitError(
                f"too many rows (> {max_rows:,}): {name or 'upload'}"
            )
        return tagged(df)
