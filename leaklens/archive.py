"""Bounded, validated reading of gzip and ZIP dataset containers.

Every archive entering LeakLens -- path, upload buffer or nested member -- is
opened through :func:`open_archive`.  Decompression is streamed through byte
budgets, ZIP central-directory metadata is checked before extraction, member
selection is deterministic (one supported tabular file, junk ignored) and
every failure is a domain error (:class:`ArchiveFormatError` or
:class:`DatasetLimitError`), never a raw ``BadZipFile``/``zlib`` traceback.
"""

from __future__ import annotations

import gzip
import io
import os
import stat
import struct
import tempfile
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import BinaryIO

MIB = 1024 * 1024
GZIP_MAGIC = b"\x1f\x8b"
ZIP_SIGNATURES = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
TABULAR_SUFFIXES = (
    ".csv",
    ".tsv",
    ".json",
    ".jsonl",
    ".ndjson",
    ".parquet",
    ".feather",
    ".xlsx",
)
_JUNK_BASENAMES = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})
_ZIP64_LOCATOR_SIG = b"PK\x06\x07"
_ZIP64_END_SIG = b"PK\x06\x06"
_ZIP64_LOCATOR_SIZE = 20
_ZIP64_END_SIZE = 56
_CENTRAL_ENTRY_SIZE = 46
_CENTRAL_BYTES_PER_MEMBER = 4096
# Suffixes whose reader would misparse JSON; content wins over these names.
_JSON_INCOMPATIBLE_SUFFIXES = frozenset({"", ".csv", ".tsv", ".zip", ".gz"})


class DatasetLimitError(ValueError):
    """Raised when an uploaded dataset exceeds row or decompressed-size limits."""


class ArchiveFormatError(ValueError):
    """A compressed dataset is malformed, unsafe or not selectable."""


@dataclass(frozen=True)
class ArchiveLimits:
    """Hard bounds applied to every archive layer and member."""

    max_source_bytes: int = 256 * MIB
    max_uncompressed_bytes: int = 256 * MIB
    max_depth: int = 3
    max_members: int = 4096
    max_header_bytes: int = MIB
    max_ratio: int = 1_000
    ratio_floor_bytes: int = 8 * MIB
    chunk_bytes: int = 64 * 1024
    spool_memory_bytes: int = MIB


DEFAULT_LIMITS = ArchiveLimits()


@dataclass
class ArchiveStats:
    layers: int = 0
    total_uncompressed: int = 0
    member_count: int = 0
    max_ratio: float = 0.0
    temp_files: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass
class ArchiveView:
    name: str
    file: BinaryIO
    stats: ArchiveStats
    layers: int


def suffix(name: str) -> str:
    """Lower-case last filename suffix, ignoring directory dots."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    dot = base.rfind(".")
    return base[dot:].lower() if dot > 0 else ""


def _is_candidate(name: str) -> bool:
    ext = suffix(name)
    if ext in TABULAR_SUFFIXES or ext == ".zip":
        return True
    if ext == ".gz":
        stem = name[:-3]
        while suffix(stem) == ".gz":
            stem = stem[:-3]
        return suffix(stem) in TABULAR_SUFFIXES or suffix(stem) == ".zip"
    return False


def _ignored_junk(name: str) -> bool:
    parts = name.replace("\\", "/").split("/")
    if "__MACOSX" in parts:
        return True
    base = parts[-1]
    return base in _JUNK_BASENAMES or base.startswith("._")


def check_zip_entry_path(filename: str, display: str) -> None:
    """Reject traversal, absolute paths, drive/UNC anchors and NUL bytes."""
    if not filename or "\x00" in filename:
        raise DatasetLimitError(
            f"{display}: archive entry has an unsafe archive path: {filename!r}"
        )
    normalized = filename.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise DatasetLimitError(
            f"{display}: archive entry outside extraction root "
            f"(unsafe archive path): {filename}"
        )
    parts = normalized.split("/")
    if ".." in parts:
        raise DatasetLimitError(
            f"{display}: archive entry traversal (unsafe archive path): {filename}"
        )
    if any(":" in part for part in parts):
        raise DatasetLimitError(
            f"{display}: archive entry has an unsafe archive path: {filename}"
        )


def _check_member_type(info: zipfile.ZipInfo, display: str) -> bool:
    """Return True for a directory; reject symlinks and special file types."""
    mode = (info.external_attr >> 16) & 0xFFFF
    file_type = stat.S_IFMT(mode)
    if stat.S_ISDIR(file_type) or info.is_dir() or info.filename.endswith("/"):
        return True
    if stat.S_ISLNK(file_type):
        raise DatasetLimitError(
            f"{display}: archive entry {info.filename!r} is a symbolic link"
        )
    if file_type not in (0, stat.S_IFREG):
        raise DatasetLimitError(
            f"{display}: archive entry {info.filename!r} has an unsupported member type"
        )
    return False


class _CountingReader:
    """Count compressed source bytes and enforce the source byte budget."""

    def __init__(self, raw, limits: ArchiveLimits, display: str):
        self.raw = raw
        self.limits = limits
        self.display = display
        self.total = 0

    def read(self, size=-1):
        data = self.raw.read(size)
        if data:
            self.total += len(data)
            if self.total > self.limits.max_source_bytes:
                raise DatasetLimitError(
                    f"{self.display}: compressed input exceeds "
                    f"{self.limits.max_source_bytes} bytes"
                )
        return data

    def readable(self):
        return True


class _BudgetStream:
    """Readable stream charging decompressed bytes to shared budgets."""

    def __init__(
        self,
        raw,
        limits: ArchiveLimits,
        stats: ArchiveStats,
        display: str,
        kind: str,
        *,
        compressed_size: int | None = None,
        counter: _CountingReader | None = None,
    ):
        self.raw = raw
        self.limits = limits
        self.stats = stats
        self.display = display
        self.kind = kind
        self.compressed_size = compressed_size
        self.counter = counter
        self.layer_total = 0

    def readable(self):
        return True

    def seekable(self):
        return False

    def _compressed_bytes(self) -> int:
        if self.compressed_size is not None and self.compressed_size > 0:
            return self.compressed_size
        if self.counter is not None:
            return self.counter.total
        return 0

    def _check_ratio(self) -> None:
        compressed = self._compressed_bytes()
        if compressed <= 0 or self.layer_total <= 0:
            return
        ratio = self.layer_total / compressed
        self.stats.max_ratio = max(self.stats.max_ratio, ratio)
        if (
            self.layer_total > self.limits.ratio_floor_bytes
            and ratio > self.limits.max_ratio
        ):
            raise DatasetLimitError(
                f"{self.display}: {self.kind} archive compression ratio "
                f"{ratio:.1f}:1 exceeds {self.limits.max_ratio}:1 "
                "(decompression bomb limit)"
            )

    def read(self, size=-1):
        if size is None or size < 0:
            chunks = []
            while True:
                part = self.read(self.limits.chunk_bytes)
                if not part:
                    break
                chunks.append(part)
            return b"".join(chunks)
        if size == 0:
            return b""
        request = min(size, self.limits.chunk_bytes)
        try:
            chunk = self.raw.read(request)
        except DatasetLimitError:
            raise
        except (
            gzip.BadGzipFile,
            EOFError,
            zlib.error,
            zipfile.BadZipFile,
            OSError,
            ValueError,
        ) as exc:
            raise ArchiveFormatError(
                f"{self.display}: corrupt {self.kind} archive data: {exc}"
            ) from None
        if not chunk:
            return b""
        chunk = bytes(chunk)
        self.layer_total += len(chunk)
        self.stats.total_uncompressed += len(chunk)
        self._check_ratio()
        if self.stats.total_uncompressed > self.limits.max_uncompressed_bytes:
            limit_mib = self.limits.max_uncompressed_bytes / MIB
            raise DatasetLimitError(
                f"{self.display}: {self.kind} archive expands beyond the "
                f"decompression limit (> {limit_mib:g} MiB decompressed)"
            )
        return chunk


class _BufferedSource:
    """Seek-aware wrapper with peek() so detection never consumes bytes."""

    def __init__(self, raw, *, seekable_override: bool | None = None):
        self.raw = raw
        self._seekable_override = seekable_override
        self._buf = bytearray()
        self._eof = False
        self.pos = 0
        try:
            self._start = raw.tell() if self.seekable() else 0
        except Exception:  # noqa: BLE001 - non-standard file-like
            self._start = 0

    @property
    def closed(self):
        return bool(getattr(self.raw, "closed", False))

    def readable(self):
        return True

    def seekable(self):
        if self._seekable_override is not None:
            return self._seekable_override
        fn = getattr(self.raw, "seekable", None)
        try:
            return bool(fn()) if fn is not None else False
        except Exception:  # noqa: BLE001 - non-standard file-like
            return False

    def peek(self, n: int) -> bytes:
        while len(self._buf) < n and not self._eof:
            chunk = self.raw.read(n - len(self._buf))
            if not chunk:
                self._eof = True
                break
            self._buf.extend(chunk)
        return bytes(self._buf[:n])

    def read(self, size=-1):
        if size is None or size < 0:
            return self.readall()
        if size == 0:
            return b""
        parts: list[bytes] = []
        remaining = size
        if self._buf:
            out = bytes(self._buf[:remaining])
            del self._buf[:remaining]
            self.pos += len(out)
            parts.append(out)
            remaining -= len(out)
        while remaining > 0 and not self._eof:
            data = self.raw.read(remaining)
            if not data:
                self._eof = True
                break
            data = bytes(data)
            self.pos += len(data)
            parts.append(data)
            remaining -= len(data)
        return b"".join(parts)

    def readall(self) -> bytes:
        chunks = []
        while True:
            part = self.read(64 * 1024)
            if not part:
                break
            chunks.append(part)
        return b"".join(chunks)

    def readline(self, size=-1) -> bytes:
        out = bytearray()
        limit = None if size is None or size < 0 else size
        while limit is None or len(out) < limit:
            request = 64 * 1024 if limit is None else min(64 * 1024, limit - len(out))
            chunk = self.read(request)
            if not chunk:
                break
            newline = chunk.find(b"\n")
            if newline == -1:
                out.extend(chunk)
                continue
            out.extend(chunk[: newline + 1])
            rest = chunk[newline + 1 :]
            if rest:
                self._buf[:0] = rest
                self.pos -= len(rest)
            break
        return bytes(out)

    def __iter__(self):
        return self

    def __next__(self):
        line = self.readline()
        if not line:
            raise StopIteration
        return line.decode("utf-8-sig")

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if not self.seekable():
            raise io.UnsupportedOperation("stream is not seekable")
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self.pos + offset
        elif whence == io.SEEK_END:
            self.raw.seek(0, io.SEEK_END)
            end = self.raw.tell() - self._start
            target = end + offset
        else:
            raise ValueError(f"unsupported whence {whence}")
        if target < 0:
            raise OSError(22, "Invalid argument")
        self._buf.clear()
        self._eof = False
        self.raw.seek(self._start + target)
        self.pos = target
        return target

    def close(self):
        # Only our own wrapper state is closed; owned raw handles are managed
        # by the open_archive ExitStack.
        self._buf.clear()


def _spool(
    stream,
    limits: ArchiveLimits,
    stats: ArchiveStats,
    stack: ExitStack,
    *,
    max_bytes: int | None = None,
) -> BinaryIO:
    # Closed by the enclosing ExitStack on every success and error path.
    tmp = tempfile.SpooledTemporaryFile(  # noqa: SIM115
        max_size=limits.spool_memory_bytes, mode="w+b"
    )
    stack.enter_context(tmp)
    stats.temp_files += 1
    written = 0
    while True:
        chunk = stream.read(limits.chunk_bytes)
        if not chunk:
            break
        written += len(chunk)
        if max_bytes is not None and written > max_bytes:
            raise DatasetLimitError(
                f"input exceeds {max_bytes} bytes before it can be validated"
            )
        tmp.write(chunk)
    tmp.seek(0)
    return tmp


def _ensure_seekable(
    stream, limits, stats, stack, *, max_bytes=None
) -> _BufferedSource:
    if isinstance(stream, _BufferedSource) and stream.seekable():
        return stream
    if hasattr(stream, "seekable") and stream.seekable():
        return _BufferedSource(stream)
    return _BufferedSource(
        _spool(stream, limits, stats, stack, max_bytes=max_bytes),
        seekable_override=True,
    )


def _read_classic_eocd(
    stream: _BufferedSource, size: int
) -> tuple[int, tuple[int, ...]] | None:
    """Locate the end-of-central-directory record exactly as zipfile does."""
    window = min(size, 65557)
    stream.seek(size - window)
    tail = stream.read(window)
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0 or len(tail) - pos < 22:
        return None
    # disk, cd disk, entries on disk, total entries, cd size, cd offset, comment
    fields = struct.unpack_from("<4H2LH", tail, pos + 4)
    return size - window + pos, fields


def _read_zip64_eocd(
    stream: _BufferedSource, size: int, eocd_at: int, display: str
) -> tuple[int, int, int] | None:
    """Return ZIP64 (entries, directory size, directory end), or None if absent."""
    locator_at = eocd_at - _ZIP64_LOCATOR_SIZE
    if locator_at < 0:
        return None
    stream.seek(locator_at)
    locator = stream.read(_ZIP64_LOCATOR_SIZE)
    if len(locator) != _ZIP64_LOCATOR_SIZE or locator[:4] != _ZIP64_LOCATOR_SIG:
        return None
    reloff = struct.unpack_from("<Q", locator, 8)[0]
    if reloff + _ZIP64_END_SIZE > size:
        raise ArchiveFormatError(
            f"{display}: malformed ZIP64 end-of-central-directory metadata"
        )
    stream.seek(reloff)
    record = stream.read(_ZIP64_END_SIZE)
    if len(record) != _ZIP64_END_SIZE or record[:4] != _ZIP64_END_SIG:
        raise ArchiveFormatError(
            f"{display}: malformed ZIP64 end-of-central-directory metadata"
        )
    entries = struct.unpack_from("<Q", record, 32)[0]
    cd_size = struct.unpack_from("<Q", record, 40)[0]
    cd_offset = struct.unpack_from("<Q", record, 48)[0]
    if cd_offset + cd_size != reloff:
        raise ArchiveFormatError(
            f"{display}: malformed ZIP64 end-of-central-directory metadata"
        )
    return entries, cd_size, reloff


def _precheck_zip_directory(
    stream: _BufferedSource, limits: ArchiveLimits, display: str
) -> None:
    """Bound the central directory before zipfile builds one ZipInfo per entry.

    The declared entry count is not trusted: ZIP64 sentinels (``0xFFFF`` /
    ``0xFFFFFFFF``) and a forged size let a small archive hide tens of
    thousands of members, and ``zipfile`` walks the declared directory size
    ignoring the count.  So the directory headers are counted under the member
    cap first, and the bytes ``zipfile`` will read are bounded too.
    """
    size = _source_size(stream)
    if size is None:
        return
    found = _read_classic_eocd(stream, size)
    if found is None:
        stream.seek(0)
        return
    eocd_at, fields = found
    entries: int | None = fields[3]
    cd_size = fields[4]
    cd_offset = fields[5]
    cd_end = eocd_at
    if entries == 0xFFFF or cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
        zip64 = _read_zip64_eocd(stream, size, eocd_at, display)
        if zip64 is not None:
            entries, cd_size, cd_end = zip64
        elif cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
            raise ArchiveFormatError(
                f"{display}: malformed ZIP64 end-of-central-directory metadata"
            )
        else:
            # A literal 0xFFFF count is legal without a ZIP64 record; the
            # header scan below is authoritative either way.
            entries = None
    if entries is not None and entries > limits.max_members:
        raise DatasetLimitError(
            f"{display}: archive has {entries} entries, more than "
            f"{limits.max_members} members (too many archive entries)"
        )
    directory_cap = max(4 * MIB, limits.max_members * _CENTRAL_BYTES_PER_MEMBER)
    if cd_size > directory_cap:
        raise DatasetLimitError(
            f"{display}: ZIP central directory is {cd_size} bytes, more than "
            f"{directory_cap} (too many archive entries)"
        )
    cd_start = cd_end - cd_size
    if cd_start < 0:
        raise ArchiveFormatError(f"{display}: malformed ZIP central directory metadata")
    stream.seek(cd_start)
    remaining = cd_size
    count = 0
    while remaining:
        if remaining < _CENTRAL_ENTRY_SIZE:
            raise ArchiveFormatError(
                f"{display}: malformed ZIP central directory entry"
            )
        header = stream.read(_CENTRAL_ENTRY_SIZE)
        if len(header) != _CENTRAL_ENTRY_SIZE or header[:4] != b"PK\x01\x02":
            raise ArchiveFormatError(
                f"{display}: malformed ZIP central directory entry"
            )
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", header, 28)
        entry_size = _CENTRAL_ENTRY_SIZE + name_len + extra_len + comment_len
        if entry_size > remaining:
            raise ArchiveFormatError(
                f"{display}: malformed ZIP central directory entry"
            )
        stream.seek(entry_size - _CENTRAL_ENTRY_SIZE, io.SEEK_CUR)
        remaining -= entry_size
        count += 1
        if count > limits.max_members:
            raise DatasetLimitError(
                f"{display}: archive has more than {limits.max_members} "
                "members (too many archive entries)"
            )
    stream.seek(0)


def _check_zip_structure(
    zf: zipfile.ZipFile,
    display: str,
    limits: ArchiveLimits,
    stats: ArchiveStats,
) -> list[zipfile.ZipInfo]:
    infos = zf.infolist()
    stats.member_count = max(stats.member_count, len(infos))
    if len(infos) > limits.max_members:
        raise DatasetLimitError(
            f"{display}: archive has {len(infos)} entries, more than "
            f"{limits.max_members} members (too many archive entries)"
        )
    seen: set[str] = set()
    total_declared = 0
    compressed_total = 0
    for info in infos:
        check_zip_entry_path(info.filename, display)
        is_dir = _check_member_type(info, display)
        if is_dir:
            continue
        if info.flag_bits & 0x1:
            raise DatasetLimitError(
                f"{display}: archive entry {info.filename!r} is encrypted; "
                "encrypted archives are not supported"
            )
        if info.filename in seen:
            raise DatasetLimitError(
                f"{display}: duplicate archive member name {info.filename!r}"
            )
        seen.add(info.filename)
        declared = max(0, int(info.file_size))
        compressed = max(0, int(info.compress_size))
        total_declared += declared
        compressed_total += compressed
        if total_declared > limits.max_uncompressed_bytes:
            limit_mib = limits.max_uncompressed_bytes / MIB
            raise DatasetLimitError(
                f"{display}: ZIP archive expands beyond the decompression "
                f"limit (> {limit_mib:g} MiB decompressed)"
            )
        if (
            declared > limits.ratio_floor_bytes
            and compressed > 0
            and declared / compressed > limits.max_ratio
        ):
            ratio = declared / compressed
            stats.max_ratio = max(stats.max_ratio, ratio)
            raise DatasetLimitError(
                f"{display}: archive compression ratio {ratio:.1f}:1 "
                f"exceeds {limits.max_ratio}:1 (decompression bomb limit)"
            )
    if (
        total_declared > limits.ratio_floor_bytes
        and compressed_total > 0
        and total_declared / compressed_total > limits.max_ratio
    ):
        ratio = total_declared / compressed_total
        stats.max_ratio = max(stats.max_ratio, ratio)
        raise DatasetLimitError(
            f"{display}: archive compression ratio {ratio:.1f}:1 "
            f"exceeds {limits.max_ratio}:1 (decompression bomb limit)"
        )
    return infos


def _open_zip_file(
    stream: _BufferedSource,
    display: str,
    limits: ArchiveLimits,
    stats: ArchiveStats,
    stack: ExitStack,
) -> zipfile.ZipFile:
    stream.seek(0)
    _precheck_zip_directory(stream, limits, display)
    try:
        zf = zipfile.ZipFile(stream, "r")
    except (zipfile.BadZipFile, OSError, EOFError, ValueError, RuntimeError) as exc:
        raise ArchiveFormatError(
            f"{display}: not a readable ZIP archive (corrupt or truncated): {exc}"
        ) from None
    stack.callback(zf.close)
    return zf


def _select_member(infos: list[zipfile.ZipInfo], display: str) -> zipfile.ZipInfo:
    entries = [
        info
        for info in infos
        if not info.is_dir()
        and not info.filename.endswith("/")
        and not _ignored_junk(info.filename)
    ]
    candidates = sorted(
        (info for info in entries if _is_candidate(info.filename)),
        key=lambda info: info.filename,
    )
    if not candidates:
        sample = ", ".join(
            repr(info.filename)
            for info in sorted(entries, key=lambda item: item.filename)[:5]
        )
        extra = f": {sample}" if sample else ""
        raise ArchiveFormatError(
            f"{display}: archive contains no supported tabular dataset "
            f"({len(entries)} other file(s){extra})"
        )
    if len(candidates) > 1:
        shown = ", ".join(repr(item.filename) for item in candidates[:10])
        more = f" ... and {len(candidates) - 10} more" if len(candidates) > 10 else ""
        raise ArchiveFormatError(
            f"{display}: archive is ambiguous: {len(candidates)} candidate "
            f"datasets: {shown}{more}"
        )
    return candidates[0]


def _open_zip_member(
    stream: _BufferedSource,
    display: str,
    limits: ArchiveLimits,
    stats: ArchiveStats,
    stack: ExitStack,
) -> tuple[BinaryIO, str]:
    zf = _open_zip_file(stream, display, limits, stats, stack)
    infos = _check_zip_structure(zf, display, limits, stats)
    selected = _select_member(infos, display)
    try:
        member = zf.open(selected, "r")
    except (
        zipfile.BadZipFile,
        NotImplementedError,
        RuntimeError,
        OSError,
        ValueError,
    ) as exc:
        raise ArchiveFormatError(
            f"{display}: cannot open ZIP archive member {selected.filename!r}: {exc}"
        ) from None
    stack.callback(member.close)
    layer = _BudgetStream(
        member,
        limits,
        stats,
        display,
        "ZIP",
        compressed_size=max(0, int(selected.compress_size)),
    )
    return layer, selected.filename


def _open_gzip_layer(
    stream: _BufferedSource,
    display: str,
    limits: ArchiveLimits,
    stats: ArchiveStats,
    stack: ExitStack,
    *,
    compressed_size: int | None,
) -> tuple[_BudgetStream, _CountingReader]:
    counter = _CountingReader(stream, limits, display)
    try:
        gz = gzip.GzipFile(fileobj=counter, mode="rb")
    except (gzip.BadGzipFile, OSError, EOFError, zlib.error) as exc:
        raise ArchiveFormatError(
            f"{display}: corrupt gzip archive data: {exc}"
        ) from None
    stack.callback(gz.close)
    layer = _BudgetStream(
        gz,
        limits,
        stats,
        display,
        "gzip",
        compressed_size=compressed_size,
        counter=counter,
    )
    return layer, counter


def _source_size(stream: _BufferedSource) -> int | None:
    if not stream.seekable():
        return None
    try:
        pos = stream.tell()
        stream.seek(0, io.SEEK_END)
        size = stream.tell()
        stream.seek(pos)
        return size
    except (OSError, ValueError):
        return None


def _looks_like_json(stream: _BufferedSource) -> bool:
    """True when the leaf starts like a JSON object or array, not CSV text."""
    head = stream.peek(64)
    if head.startswith(b"\xef\xbb\xbf"):
        head = head[3:]
    head = head.lstrip()
    if head[:1] not in (b"{", b"["):
        return False
    rest = head[1:].lstrip()
    first = rest[:1]
    return first in (b"", b'"', b"{", b"[", b"}", b"]", b"-") or first.isdigit()


@contextmanager
def open_archive(
    source,
    display_name: str | None = None,
    limits: ArchiveLimits = DEFAULT_LIMITS,
    *,
    seekable: bool = False,
) -> Iterator[ArchiveView]:
    """Open a path, bytes payload or file-like object as a bounded dataset.

    ``ArchiveView.file`` is a readable stream of the single selected dataset
    leaf.  When ``seekable`` is true plain seekable inputs stay zero-copy and
    decompressed leaves are spooled to a bounded, auto-deleted temp file.
    """
    stack = ExitStack()
    stats = ArchiveStats()
    try:
        if isinstance(source, (str, os.PathLike)):
            path = os.fspath(source)
            display = display_name or path
            raw = stack.enter_context(open(path, "rb"))  # noqa: SIM115
        elif isinstance(source, (bytes, bytearray, memoryview)):
            data = bytes(source)
            display = display_name or "upload"
            raw = io.BytesIO(data)
            stack.callback(raw.close)
        else:
            raw = source
            display = display_name or getattr(source, "name", "upload") or "upload"
        name = display
        current = _BufferedSource(raw)
        depth = 0
        # A gzip stream in a wrongly named file (e.g. gzip bytes named .zip)
        # is accepted with a warning; its decompressed content must not be
        # rejected for still carrying that outer suffix.
        waive_suffix_mismatch = False
        while True:
            ext = suffix(name)
            if ext == ".xlsx":
                if not current.seekable():
                    spooled = _spool(
                        current,
                        limits,
                        stats,
                        stack,
                        max_bytes=limits.max_uncompressed_bytes,
                    )
                    current = _BufferedSource(spooled, seekable_override=True)
                size = _source_size(current)
                if size is not None and size > limits.max_source_bytes:
                    raise DatasetLimitError(
                        f"{display}: compressed input exceeds "
                        f"{limits.max_source_bytes} bytes"
                    )
                head = current.peek(8)
                if head[:4] not in ZIP_SIGNATURES:
                    raise ArchiveFormatError(
                        f"{display}: not a readable .xlsx ZIP container "
                        "(corrupt or truncated)"
                    )
                zf = _open_zip_file(current, display, limits, stats, stack)
                _check_zip_structure(zf, display, limits, stats)
                current.seek(0)
                break

            head = current.peek(8)
            archive_kind = None
            waived = waive_suffix_mismatch
            waive_suffix_mismatch = False
            if head[:2] == GZIP_MAGIC:
                archive_kind = "gzip"
            elif len(head) >= 4 and head[:4] in ZIP_SIGNATURES:
                if not current.seekable():
                    spooled = _spool(
                        current,
                        limits,
                        stats,
                        stack,
                        max_bytes=limits.max_uncompressed_bytes,
                    )
                    current = _BufferedSource(spooled, seekable_override=True)
                current.seek(0)
                is_zip = zipfile.is_zipfile(current)
                current.seek(0)
                if is_zip:
                    archive_kind = "zip"
                elif ext == ".zip" and not waived:
                    raise ArchiveFormatError(
                        f"{display}: not a readable ZIP archive (corrupt or truncated)"
                    )
            elif ext == ".zip" and not waived:
                raise ArchiveFormatError(
                    f"{display}: not a readable ZIP archive (corrupt or truncated)"
                )
            elif ext == ".gz" and not waived:
                raise ArchiveFormatError(
                    f"{display}: not a gzip stream (missing gzip header)"
                )
            if archive_kind is None:
                break
            if depth >= limits.max_depth:
                raise ArchiveFormatError(
                    f"{display}: archive nesting deeper than {limits.max_depth} layers"
                )
            size = _source_size(current)
            if size is not None and size > limits.max_source_bytes:
                raise DatasetLimitError(
                    f"{display}: compressed input exceeds "
                    f"{limits.max_source_bytes} bytes"
                )
            if archive_kind == "gzip":
                if not name.lower().endswith(".gz"):
                    stats.warnings.append(
                        f"{display}: gzip content with non-.gz filename {name!r}"
                    )
                    waive_suffix_mismatch = True
                else:
                    name = name[:-3]
                layer, _counter = _open_gzip_layer(
                    current,
                    display,
                    limits,
                    stats,
                    stack,
                    compressed_size=size,
                )
                current = _BufferedSource(layer)
            else:
                layer, member_name = _open_zip_member(
                    current, display, limits, stats, stack
                )
                current = _BufferedSource(layer)
                name = member_name
            depth += 1

        if suffix(name) in _JSON_INCOMPATIBLE_SUFFIXES and _looks_like_json(current):
            raise ArchiveFormatError(
                f"{display}: content is JSON but the filename {name!r} "
                f"declares {suffix(name) or 'no extension'}; rename it to match "
                "its content"
            )
        stats.layers = depth
        if seekable and not current.seekable():
            current = _BufferedSource(
                _spool(
                    current,
                    limits,
                    stats,
                    stack,
                    max_bytes=limits.max_uncompressed_bytes,
                ),
                seekable_override=True,
            )
        if current.seekable():
            current.seek(0)
        yield ArchiveView(name=name, file=current, stats=stats, layers=depth)
    finally:
        stack.close()


def drain(stream: BinaryIO, chunk_bytes: int = 64 * 1024) -> int:
    total = 0
    while True:
        block = stream.read(chunk_bytes)
        if not block:
            return total
        total += len(block)


def validate_archive(
    source,
    display_name: str | None = None,
    limits: ArchiveLimits = DEFAULT_LIMITS,
) -> ArchiveStats:
    """Drain the selected dataset leaf, enforcing every container and byte limit."""
    with open_archive(source, display_name, limits) as view:
        drain(view.file, limits.chunk_bytes)
        return view.stats


def read_header_line(
    view_file: BinaryIO,
    display: str,
    max_bytes: int = DEFAULT_LIMITS.max_header_bytes,
    chunk_bytes: int = DEFAULT_LIMITS.chunk_bytes,
) -> bytes:
    """Read one text header line, rejecting a line longer than max_bytes."""
    if hasattr(view_file, "readline"):
        line = view_file.readline(max_bytes + 1)
        if len(line) > max_bytes:
            raise DatasetLimitError(f"{display}: header line exceeds {max_bytes} bytes")
        return bytes(line)
    out = bytearray()
    while len(out) <= max_bytes:
        chunk = view_file.read(min(chunk_bytes, max_bytes + 1 - len(out)))
        if not chunk:
            return bytes(out)
        newline = chunk.find(b"\n")
        if newline != -1:
            if len(out) + newline + 1 > max_bytes:
                raise DatasetLimitError(
                    f"{display}: header line exceeds {max_bytes} bytes"
                )
            out.extend(chunk[: newline + 1])
            return bytes(out)
        out.extend(chunk)
    raise DatasetLimitError(f"{display}: header line exceeds {max_bytes} bytes")


def zip_summary(
    data: bytes,
    display_name: str,
    limits: ArchiveLimits = DEFAULT_LIMITS,
) -> tuple[ArchiveStats, list[str]]:
    """Validate a ZIP package (used by the upload guard for .xlsx)."""
    stats = ArchiveStats()
    stack = ExitStack()
    try:
        current = _BufferedSource(io.BytesIO(data))
        if len(data) > limits.max_source_bytes:
            raise DatasetLimitError(
                f"{display_name}: compressed input exceeds "
                f"{limits.max_source_bytes} bytes"
            )
        if current.peek(4) not in ZIP_SIGNATURES:
            raise ArchiveFormatError(
                f"{display_name}: not a readable ZIP archive (corrupt or truncated)"
            )
        zf = _open_zip_file(current, display_name, limits, stats, stack)
        infos = _check_zip_structure(zf, display_name, limits, stats)
        return stats, [info.filename for info in infos]
    finally:
        stack.close()
