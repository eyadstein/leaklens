"""Resource budgets, temp workspace and cancellation for large audits.

Everything a scaled audit is allowed to consume is declared here: input size,
row and column counts, chunk size, memory for sorting blocks, temp disk, wall
clock.  The defaults are conservative for an 8 GB laptop: the audit itself is
designed to peak well under a gigabyte, and the temp budget is a ceiling that
is checked before any data is written.

Nothing in this module imports FastAPI or touches the network.  The temp
workspace is a private directory under the OS temp root (never the repository)
that is removed on exit, including on error and on cancellation.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

MIB = 1024 * 1024
GIB = 1024 * MIB

# A stale workspace is one this process cannot still own: the longest audit
# (24 h timeout) has expired, so only a crashed or killed job can be that old.
STALE_AFTER_SECONDS = 86_400.0
MARKER = ".leaklens-job"
# One sweep per temp root per process; a long-lived server with many custom
# roots stops adding after a small bound instead of growing without limit.
_SWEPT_ROOTS: set[str] = set()
_SWEEP_ROOT_CAP = 16

# Kinds are part of the public error contract: callers map them to exit codes
# and the workspace maps them to a state, so keep the vocabulary closed.
KINDS = frozenset({"input", "memory", "disk", "time", "cancelled", "parse", "format"})

RESERVE_BYTES = 256 * MIB


class ScaleError(RuntimeError):
    """A resource or input limit stopped the audit; never a partial result."""

    def __init__(self, kind: str, message: str):
        if kind not in KINDS:
            raise ValueError(f"unknown scale error kind: {kind}")
        super().__init__(message)
        self.kind = kind
        self.message = message


@dataclass(frozen=True)
class ResourceBudget:
    """Hard ceilings for one large audit.

    ``memory_bytes`` bounds the working set of any single sort/merge block;
    ``temp_bytes`` bounds every file the audit writes outside the input.
    """

    max_bytes: int = GIB
    max_total_bytes: int = 2 * GIB
    max_rows: int = 25_000_000
    max_columns: int = 500
    max_field_bytes: int = 1 * MIB
    max_record_bytes: int = 8 * MIB
    chunk_rows: int = 100_000
    memory_bytes: int = 512 * MIB
    temp_bytes: int = 4 * GIB
    timeout_seconds: float = 1_800.0
    temp_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.max_bytes < 1 * MIB:
            raise ScaleError("input", "max_bytes must be at least 1 MiB")
        if self.max_total_bytes < 1 * MIB:
            raise ScaleError("input", "max_total_bytes must be at least 1 MiB")
        if self.max_rows < 1:
            raise ScaleError("input", "max_rows must be at least 1")
        if self.max_columns < 2:
            raise ScaleError("input", "max_columns must be at least 2")
        if self.max_field_bytes < 1024:
            raise ScaleError("input", "max_field_bytes must be at least 1 KiB")
        if self.max_record_bytes < self.max_field_bytes:
            raise ScaleError(
                "input", "max_record_bytes must be at least max_field_bytes"
            )
        if self.max_record_bytes > 1024 * MIB:
            raise ScaleError("input", "max_record_bytes must be at most 1 GiB")
        if not 1 <= self.chunk_rows <= 1_000_000:
            raise ScaleError("input", "chunk_rows must be between 1 and 1,000,000")
        if self.memory_bytes < 32 * MIB:
            raise ScaleError("memory", "memory_bytes must be at least 32 MiB")
        if self.temp_bytes < 64 * MIB:
            raise ScaleError("disk", "temp_bytes must be at least 64 MiB")
        if not 0 < self.timeout_seconds <= 86_400.0:
            raise ScaleError(
                "time", "timeout_seconds must be greater than 0 and at most 86400"
            )

    @property
    def block_values(self) -> int:
        """uint64 values held by one sort block.

        Measured on the merge path (``np.union1d`` of two blocks) the transient
        is ~24x the block in bytes, so the divisor keeps the peak near the
        budget instead of a quarter of it.
        """
        return max(250_000, min(4_000_000, self.memory_bytes // 256))

    def replaced(self, **changes: object) -> ResourceBudget:
        return replace(self, **changes)

    def public_dict(self) -> dict[str, object]:
        return {
            "max_bytes": self.max_bytes,
            "max_total_bytes": self.max_total_bytes,
            "max_rows": self.max_rows,
            "max_columns": self.max_columns,
            "max_field_bytes": self.max_field_bytes,
            "max_record_bytes": self.max_record_bytes,
            "chunk_rows": self.chunk_rows,
            "memory_bytes": self.memory_bytes,
            "temp_bytes": self.temp_bytes,
            "timeout_seconds": self.timeout_seconds,
        }

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> ResourceBudget:
        source = os.environ if env is None else env
        return cls(
            max_bytes=_env_int(source, "LEAKLENS_SCALE_MAX_BYTES", GIB, MIB, 64 * GIB),
            max_total_bytes=_env_int(
                source, "LEAKLENS_SCALE_MAX_TOTAL_MB", 2 * 1024, 1, 64 * 1024
            )
            * MIB,
            max_rows=_env_int(
                source, "LEAKLENS_SCALE_MAX_ROWS", 25_000_000, 10, 2_000_000_000
            ),
            max_columns=_env_int(source, "LEAKLENS_SCALE_MAX_COLUMNS", 500, 2, 20_000),
            max_field_bytes=_env_int(source, "LEAKLENS_SCALE_MAX_FIELD_MB", 1, 1, 1024)
            * MIB,
            max_record_bytes=_env_int(
                source, "LEAKLENS_SCALE_MAX_RECORD_MB", 8, 1, 1024
            )
            * MIB,
            chunk_rows=_env_int(
                source, "LEAKLENS_SCALE_CHUNK_ROWS", 100_000, 1, 1_000_000
            ),
            memory_bytes=_env_int(source, "LEAKLENS_SCALE_MEMORY_MB", 512, 32, 8_192)
            * MIB,
            temp_bytes=_env_int(
                source, "LEAKLENS_SCALE_TEMP_MB", 4 * 1024, 64, 64 * 1024
            )
            * MIB,
            timeout_seconds=float(
                _env_int(source, "LEAKLENS_SCALE_TIMEOUT", 1_800, 1, 86_400)
            ),
        )


def _env_int(
    source: dict[str, str], key: str, default: int, low: int, high: int
) -> int:
    raw = source.get(key)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def total_memory_bytes() -> int | None:
    """Physical RAM when the platform can report it, otherwise ``None``.

    ``sysconf`` covers Linux and macOS; Windows uses ``GlobalMemoryStatusEx``.
    Unknown platforms simply skip the admission check rather than guess.
    """
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and size > 0:
            return int(pages) * int(size)
    except (AttributeError, ValueError, OSError):
        pass
    if sys.platform == "win32":
        try:
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        except (AttributeError, OSError):
            return None
    return None


def preflight_memory(budget: ResourceBudget) -> None:
    """Refuse a working-memory budget the machine cannot leave room for.

    This is an admission check, not an OS cap: it stops a 4 GiB budget on a
    4 GiB box from starting, while the engine itself stays bounded by
    construction.  Platforms that cannot report RAM skip the check.
    """
    total = total_memory_bytes()
    if not total:
        return
    if budget.memory_bytes > total * 3 // 4:
        raise ScaleError(
            "memory",
            f"the {budget.memory_bytes / MIB:.0f} MiB working-memory budget is "
            f"more than three quarters of this machine's {total / MIB:.0f} MiB; "
            "lower --memory-mb",
        )


def disk_error(exc: OSError) -> ScaleError:
    """Translate a filesystem failure into the closed resource vocabulary."""
    if exc.errno == errno.ENOSPC:
        detail = "temporary files ran out of disk space"
    elif exc.errno in {errno.EACCES, errno.EPERM, errno.EROFS}:
        detail = "temporary storage is not writable"
    else:
        detail = "temporary storage failed"
    return ScaleError(
        "disk",
        f"{detail} ({type(exc).__name__}); free disk space, raise --temp-mb, "
        "or pass a different --temp-dir",
    )


def sweep_stale(
    root: Path | None = None,
    *,
    max_age_seconds: float = STALE_AFTER_SECONDS,
    now: float | None = None,
) -> int:
    """Remove our own workspaces left behind by a killed process.

    Only directories carrying our marker, older than the longest possible
    audit, and never a symlink are touched.  An uncatchable kill cannot run
    cleanup, so this is the recovery path, not a substitute for ``finally``.
    """
    base = Path(root) if root is not None else Path(tempfile.gettempdir())
    if not base.is_dir():
        return 0
    cutoff = (time.time() if now is None else now) - max_age_seconds
    try:
        entries = list(base.glob("leaklens-scale-*"))
    except OSError:
        return 0
    removed = 0
    for entry in entries:
        try:
            if entry.is_symlink() or not entry.is_dir():
                continue
            marker = entry / MARKER
            if marker.is_symlink() or not marker.is_file():
                continue
            if marker.stat().st_mtime > cutoff:
                continue
            if (
                "leaklens-scale"
                not in marker.read_text(encoding="utf-8", errors="replace")[:200]
            ):
                continue
        except OSError:
            continue
        shutil.rmtree(entry, ignore_errors=True)
        removed += 1
    return removed


def _sweep_once(root: Path | None) -> None:
    key = str(root) if root is not None else ""
    if key in _SWEPT_ROOTS or len(_SWEPT_ROOTS) >= _SWEEP_ROOT_CAP:
        return
    _SWEPT_ROOTS.add(key)
    # sweep_stale swallows its own filesystem errors; it must never block an audit.
    sweep_stale(root)


def planned_temp_bytes(rows: int, columns: int) -> int:
    """Temp space one ingest pass needs: one uint64 per cell plus row files.

    Every column, the full row, the shared row, the feature vector, the
    normalised row and the label/pair files are written before the per-column
    files are folded into distinct counts, so the peak is a fixed multiple of
    ``rows * (columns + 8)``.  Sorting scratch is double-buffered on top of
    that, which the +8 covers for the widest file.
    """
    per_cell = 8 * max(int(columns), 0) + 8 * 12
    return max(0, int(rows)) * per_cell + 64 * MIB


def preflight(budget: ResourceBudget, directory: Path, needed: int) -> None:
    """Refuse before writing when the temp volume cannot hold the job."""
    needed = min(int(needed), budget.temp_bytes)
    target = directory
    while not target.exists() and target != target.parent:
        target = target.parent
    try:
        free = shutil.disk_usage(target).free
    except OSError as exc:
        raise ScaleError(
            "disk", f"cannot inspect temp space at {target}: {exc}"
        ) from None
    if free < needed + RESERVE_BYTES:
        raise ScaleError(
            "disk",
            f"the audit needs about {needed / MIB:.0f} MiB of temp space but "
            f"{target} has {free / MIB:.0f} MiB free; free up disk space or pass "
            "a different --temp-dir",
        )


class CancelToken:
    """Cooperative cancellation checked between chunks and sort blocks."""

    __slots__ = ("_event",)

    def __init__(self, event: threading.Event | None = None) -> None:
        self._event = event or threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise ScaleError("cancelled", "the audit was cancelled")


class Deadline:
    """Wall-clock budget; checked between chunks so a scan can stop safely."""

    def __init__(self, seconds: float) -> None:
        self.seconds = float(seconds)
        self.started = time.monotonic()

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def check(self) -> None:
        if self.elapsed > self.seconds:
            raise ScaleError(
                "time",
                f"the audit exceeded its {self.seconds:g}s time budget; raise "
                "--timeout or audit a smaller file",
            )


class TempWorkspace:
    """A private directory removed on exit, including on error.

    One ``mkdtemp`` per audit, a marker for the stale sweep, and 0700 on POSIX.
    ``cleanup`` is idempotent; a hard kill cannot run it, so the next process
    sweeps its own stale directories (:func:`sweep_stale`).
    """

    def __init__(self, budget: ResourceBudget, prefix: str = "leaklens-scale-"):
        root = Path(budget.temp_dir) if budget.temp_dir else None
        _sweep_once(root)
        try:
            if root is not None:
                root.mkdir(parents=True, exist_ok=True)
            self.path = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
            if os.name == "posix":
                os.chmod(self.path, 0o700)
            (self.path / MARKER).write_text(
                json.dumps(
                    {
                        "engine": "leaklens-scale",
                        "pid": os.getpid(),
                        "created": time.time(),
                    }
                ),
                encoding="utf-8",
            )
        except OSError as exc:
            raise disk_error(exc) from None
        self.budget = budget
        self._written = 0
        self._peak = 0
        self._cleaned = False

    def file(self, name: str) -> Path:
        # Names are internal constants; reject anything that could escape the
        # private directory before it is ever joined.
        if (
            not name
            or name in {".", ".."}
            or "/" in name
            or "\\" in name
            or ":" in name
            or Path(name).is_absolute()
        ):
            raise ScaleError("disk", "invalid temporary file name")
        return self.path / name

    def track(self, size: int) -> None:
        self._written += int(size)
        if self._written > self.budget.temp_bytes:
            raise ScaleError(
                "disk",
                f"temporary files exceeded the {self.budget.temp_bytes / MIB:.0f} MiB "
                "temp budget; raise --temp-mb or audit a smaller file",
            )

    def check(self) -> None:
        """Measure what is on disk and refuse once the temp budget is exceeded."""
        used = self.measure()
        if used > self.budget.temp_bytes:
            raise ScaleError(
                "disk",
                f"temporary files use {used / MIB:.0f} MiB, over the "
                f"{self.budget.temp_bytes / MIB:.0f} MiB temp budget; raise "
                "--temp-mb or audit a smaller file",
            )

    @property
    def written(self) -> int:
        return self._written

    @property
    def peak(self) -> int:
        """Largest on-disk total measured so far, for honest reporting."""
        return self._peak

    def measure(self) -> int:
        total = 0
        for entry in self.path.rglob("*"):
            if entry.is_file():
                try:
                    total += entry.stat().st_size
                except OSError:
                    pass
        self._peak = max(self._peak, total)
        return total

    def cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        shutil.rmtree(self.path, ignore_errors=True)

    def __enter__(self):  # noqa: PYI034 - 3.10 has no typing.Self
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.cleanup()


ProgressFn = Callable[[int, int], None]


def no_progress(rows: int, done_bytes: int) -> None:  # pragma: no cover - default
    return None
