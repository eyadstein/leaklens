from __future__ import annotations

import csv
import functools
import gzip
import importlib.util
import io
import os
import zipfile
import zlib

import pandas as pd


class DatasetLimitError(ValueError):
    """Raised when an uploaded dataset exceeds row or decompressed-size limits."""


class SheetSelectionError(ValueError):
    """Raised when ``--sheet`` names no sheet, or more than one case-insensitively."""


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


MAX_CONTAINER_UNCOMPRESSED_BYTES = 256 * 1024 * 1024  # 256 MiB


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
        # nrows behave, and let pandas infer the gzip layer from the path.
        inner_dot = text[:dot].rfind(".")
        if inner_dot > slash:
            return text[inner_dot:dot].lower() + ext
    return ext


def _sniff(source) -> bytes:
    """First four bytes of a path or buffer, leaving the buffer where it was."""
    if isinstance(source, (str, os.PathLike)):
        try:
            with open(source, "rb") as fh:
                return fh.read(4)
        except OSError:
            return b""  # let the normal reader report a missing file
    if hasattr(source, "getvalue"):
        return source.getvalue()[:4]
    position = source.tell()
    head = source.read(4)
    source.seek(position)
    return head


def _pick_zip_entry(archive, name):
    """Return the one data file in a ZIP, ignoring junk like __MACOSX and README."""
    files = [
        entry
        for entry in archive.namelist()
        if not entry.endswith("/")
        and not entry.startswith("__MACOSX/")
        and not os.path.basename(entry).startswith(".")
    ]
    if len(files) > 1:
        tabular = (".csv", ".tsv", ".json", ".jsonl", ".ndjson")
        files = [entry for entry in files if entry.lower().endswith(tabular)]
    if len(files) != 1:
        raise ValueError(
            f"{name}: expected one data file inside the ZIP, found {len(files)}"
        )
    return files[0]


def _unpack(source, name):
    """Decompress gzip or ZIP data.

    Returns (bytes, inner file name), or None when the data is not compressed.
    The type comes from the first bytes, not the file name. An .xlsx is a ZIP
    too, so it is left alone.
    """
    label = name or (source if isinstance(source, (str, os.PathLike)) else "upload")
    head = _sniff(source)
    is_gzip = head[:2] == b"\x1f\x8b"
    is_zip = head[:2] == b"PK" and not str(label).lower().endswith(".xlsx")
    if not (is_gzip or is_zip):
        return None
    if isinstance(source, (str, os.PathLike)):
        with open(source, "rb") as fh:
            raw = fh.read()
    elif hasattr(source, "getvalue"):
        raw = source.getvalue()
    else:
        source.seek(0)
        raw = source.read()
    limit = MAX_CONTAINER_UNCOMPRESSED_BYTES + 1
    try:
        if is_gzip:
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
                data = gz.read(limit)
            inner = (
                str(label)[:-3] if str(label).lower().endswith(".gz") else str(label)
            )
        else:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                inner = _pick_zip_entry(archive, label)
                data = archive.open(inner).read(limit)
    except (zipfile.BadZipFile, OSError, EOFError, zlib.error, RuntimeError) as exc:
        raise ValueError(f"cannot read compressed file {label}: {exc}") from None
    if len(data) > MAX_CONTAINER_UNCOMPRESSED_BYTES:
        raise DatasetLimitError(f"archive too large (>256 MiB decompressed): {label}")
    return data, inner


def _header_line(source, name=None):
    """First line of a text dataset, un-gzipping one layer when present."""
    ext = _suffix(source, name)
    try:
        if isinstance(source, (str, os.PathLike)):
            path = os.fspath(source)
            if ext.endswith(".gz"):
                with gzip.open(path, "rb") as fh:
                    return fh.readline()
            with open(path, "rb") as fh:
                return fh.readline()
        if isinstance(source, (bytes, bytearray, memoryview)):
            data = bytes(source)
        elif hasattr(source, "getvalue"):
            data = bytes(source.getvalue())
        else:
            return None
        if data[:2] == b"\x1f\x8b":
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
                return gz.readline()
        return data.partition(b"\n")[0]
    except (OSError, EOFError):
        return None


def _excel_header(source, sheet=None):
    """Header cells of the selected sheet, or None when it cannot be read."""
    try:
        import openpyxl
    except ImportError:
        return None
    try:
        if hasattr(source, "seek"):
            source.seek(0)
        workbook = openpyxl.load_workbook(source, read_only=True, data_only=True)
        try:
            names = list(workbook.sheetnames)
            if not names:
                return None
            chosen = _match_sheet(names, sheet) if sheet is not None else names[0]
            row = next(workbook[chosen].iter_rows(max_row=1, values_only=True), None)
        finally:
            workbook.close()
    except Exception:  # noqa: BLE001 - the real reader reports the parse error
        return None
    if row is None:
        return None
    return ["" if cell is None else str(cell) for cell in row]


def duplicate_header_positions(source, name=None, sheet=None):
    """Original labels that occur more than once, with their 0-based positions.

    pandas silently renames a repeated CSV/TSV/XLSX header (``a`` becomes
    ``a.1``), so the parsed frame cannot distinguish a duplicate from a genuine
    column named ``a.1``.  Reading the raw header is the only reliable check.
    Formats with inherently unique keys, and undecodable headers, return ``{}``.
    """
    try:
        packed = _unpack(source, name)
    except ValueError:
        return {}
    if packed:
        data, name = packed
        source = io.BytesIO(data)
    ext = _suffix(source, name)
    inner = ext.removesuffix(".gz")
    labels = None
    if inner in {".csv", ".tsv"}:
        line = _header_line(source, name)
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
        labels = _excel_header(source, sheet)
    if not labels:
        return {}
    positions = {}
    for index, label in enumerate(labels):
        positions.setdefault(label, []).append(index)
    return {label: seen for label, seen in positions.items() if len(seen) > 1}


def _iter_file(source):
    """Yield every byte a file-like (or path) source would expose, bounded.

    For in-memory buffers this slices the underlying bytearray without
    copying the whole archive. For real file objects we stream, but the
    caller here guarantees bounded size via MAX_CONTAINER_UNCOMPRESSED_BYTES
    accounting against the same cap, not by loading 256 MiB into memory.
    """
    if isinstance(source, (bytes, bytearray, memoryview)):
        yield bytes(source)
        return
    if hasattr(source, "getvalue"):
        try:
            raw = source.getvalue()  # type: ignore[no-any-return]
            if isinstance(raw, (bytes, bytearray)):
                yield bytes(raw)
                return
        except Exception:  # noqa: BLE001
            return
    if hasattr(source, "read"):
        try:
            pos = source.tell()  # type: ignore[attr-defined]
            chunk_size = 262_144
            while True:
                chunk = source.read(chunk_size)
                if not chunk:
                    break
                if isinstance(chunk, str):
                    chunk = chunk.encode()
                yield bytes(chunk)
            source.seek(pos)
        except Exception:  # noqa: BLE001
            return


def _check_zip_entry_path(filename: str, name: str) -> None:
    if filename.startswith(("/", "\\")) or (len(filename) > 2 and filename[1:2] == ":"):
        raise DatasetLimitError(
            f"archive entry outside extraction root: {name}:{filename}"
        )
    if ".." in filename.replace("\\", "/").split("/"):
        raise DatasetLimitError(f"archive entry traversal: {name}:{filename}")


def _check_zip_container(data: bytes, name: str) -> None:
    if data[:2] != b"PK":
        return
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            total = 0
            for info in zf.infolist():
                if info.is_dir():
                    continue
                total += info.file_size
                if total > MAX_CONTAINER_UNCOMPRESSED_BYTES:
                    raise DatasetLimitError(
                        f"archive too large (>256 MiB decompressed): {name}"
                    )
                _check_zip_entry_path(info.filename, name)
    except zipfile.BadZipFile:
        return
    except DatasetLimitError:
        raise
    except Exception:  # noqa: BLE001 - let the real parser report the error
        return


def _decompress_bounded(data: bytes, name: str, budget: int) -> tuple[bytes, int]:
    out = bytearray()
    # Bounded streaming decompression -- never call gzip.decompress()
    # which would materialize the full expansion before checking.
    stream = data
    layers = 0
    while stream[:2] == b"\x1f\x8b" and layers < 5:
        layers += 1
        with gzip.GzipFile(fileobj=io.BytesIO(stream)) as gz:
            layer_out = bytearray()
            while True:
                chunk = gz.read(1_048_576)
                if not chunk:
                    break
                layer_out.extend(chunk)
                if len(layer_out) > budget:
                    raise DatasetLimitError(
                        f"gzip archive too large (>256 MiB decompressed): {name}"
                    )
        if layer_out[:2] != b"\x1f\x8b":
            out.extend(layer_out)
            break
        out.extend(layer_out)
        stream = bytes(layer_out)
    return bytes(out), len(out)


def _check_gzip_container(data: bytes, name: str) -> None:
    if data[:2] != b"\x1f\x8b":
        return
    try:
        total = 0
        stream = data
        layers = 0
        while stream[:2] == b"\x1f\x8b" and layers < 5:
            layers += 1
            layer_out = bytearray()
            with gzip.GzipFile(fileobj=io.BytesIO(stream)) as gz:
                while True:
                    chunk = gz.read(1_048_576)
                    if not chunk:
                        break
                    layer_out.extend(chunk)
                    if total + len(layer_out) > MAX_CONTAINER_UNCOMPRESSED_BYTES:
                        raise DatasetLimitError(
                            f"gzip archive too large (>256 MiB decompressed): {name}"
                        )
            total += len(layer_out)
            if len(layer_out) < 2 or layer_out[:2] != b"\x1f\x8b":
                break
            stream = bytes(layer_out)
    except DatasetLimitError:
        raise
    except Exception:  # noqa: BLE001
        return


def read_dataset(source, name=None, max_rows=None, sheet=None):
    """Read a dataset from a path or an in-memory buffer, dispatching on suffix.

    An unknown or missing suffix falls back to CSV, which is what the CLI has
    always done for extensionless input. Optional formats raise ImportError
    naming the extra that provides them instead of a bare pandas error.
    ``sheet`` selects an Excel worksheet by name (default: the first sheet).

    Compressed containers (ZIP/gzip, which covers xlsx) are validated
    before pandas reads them on every call path, whether or not
    ``max_rows`` is supplied -- CLI and API inputs are both checked. When
    ``max_rows`` is also set, text formats are additionally read with
    ``nrows`` so a small compressed upload cannot expand into an
    unbounded DataFrame. Exceeding a limit raises :class:`DatasetLimitError`.
    """
    ext = _suffix(source, name)
    inner = ext.removesuffix(".gz")
    reader, module, extra = _FORMATS.get(ext) or _FORMATS.get(inner) or _FORMATS[".csv"]
    if module and not _available(module):
        raise ImportError(
            f'{ext} input needs {module}: pip install "leaklens-ml[{extra}]"'
        )
    if sheet is not None and inner != ".xlsx":
        raise SheetSelectionError("--sheet only applies to .xlsx input")
    read_kwargs = {"sheet": sheet} if inner == ".xlsx" and sheet is not None else {}
    display_name = name or (
        os.fspath(source)
        if isinstance(source, (str, os.PathLike))
        else getattr(source, "name", "upload") or "upload"
    )
    _check_stream_zip_and_gzip(source, display_name)
    packed = _unpack(source, name or display_name)
    if packed:
        # Read the decompressed bytes as if they had been uploaded under the
        # inner file name, so .tsv, .json and so on still pick their reader.
        data, inner_name = packed
        return read_dataset(io.BytesIO(data), inner_name, max_rows, sheet)
    if inner in {".jsonl", ".ndjson"}:
        try:
            if max_rows is None:
                return reader(source, lines=True)
            df = reader(source, lines=True, nrows=max_rows + 1)
        except ValueError as exc:
            raise ValueError(f"malformed JSON Lines input: {display_name}") from exc
        if max_rows is not None and len(df) > max_rows:
            raise DatasetLimitError(f"too many rows (> {max_rows:,}): {display_name}")
        return df
    if max_rows is None:
        return reader(source, **read_kwargs)
    effective = inner if inner in _FORMATS else ".csv"
    if effective == ".csv":
        df = reader(source, nrows=max_rows + 1, **read_kwargs)
    elif effective == ".json":
        # pd.read_json supports nrows= only with lines=True, which would
        # reject the default record-oriented JSON the API supports. Read
        # fully and check length after; the 8 MiB upload cap bounds this.
        df = reader(source, **read_kwargs)
    else:
        df = reader(source, **read_kwargs)
    if len(df) > max_rows:
        raise DatasetLimitError(f"too many rows (> {max_rows:,}): {name or 'upload'}")
    return df


def _check_stream_zip_and_gzip(source, name: str) -> None:
    """Run ZIP/gzip container checks without loading the whole archive twice."""
    if isinstance(source, (str, os.PathLike)):
        try:
            with open(os.fspath(source), "rb") as fh:
                prefix = fh.read(2)
                fh.seek(0)
                if prefix[:2] == b"PK":
                    with zipfile.ZipFile(fh) as zf:
                        total = 0
                        for info in zf.infolist():
                            if info.is_dir():
                                continue
                            total += info.file_size
                            if total > MAX_CONTAINER_UNCOMPRESSED_BYTES:
                                raise DatasetLimitError(
                                    f"archive too large (>256 MiB decompressed): {name}"
                                )
                            _check_zip_entry_path(info.filename, name)
                elif prefix[:2] == b"\x1f\x8b":
                    with gzip.GzipFile(fileobj=fh) as gz:
                        total = 0
                        while True:
                            chunk = gz.read(1_048_576)
                            if not chunk:
                                break
                            total += len(chunk)
                            if total > MAX_CONTAINER_UNCOMPRESSED_BYTES:
                                raise DatasetLimitError(
                                    f"gzip archive too large (>256 MiB decompressed): {name}"
                                )
        except DatasetLimitError:
            raise
        except Exception:  # noqa: BLE001 - let pandas report the real error
            return
        return
    for data in _iter_file(source):
        _check_zip_container(data, name)
        _check_gzip_container(data, name)
