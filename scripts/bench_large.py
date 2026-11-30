"""Reproducible large-dataset benchmark for the bounded-memory engine.

Every dataset is **synthetic** (fixed seeds, no downloaded data).  The harness
generates CSV tiers, runs a complete audit in a child process held inside a
Windows Job Object with a commit limit, and records measured wall time, peak
working set, peak page file, temp-disk peak, rows/s and findings.

    python scripts/bench_large.py generate --tier 5 --shape baseline
    python scripts/bench_large.py case --path data/5mib-baseline.csv --target target
    python scripts/bench_large.py suite --out %TEMP%\\leaklens-phase21a
    python scripts/bench_large.py report --json %TEMP%\\leaklens-phase21a\\benchmarks.json

Nothing here is imported by the package; it is an acceptance tool, not a
runtime dependency.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

MIB = 1024 * 1024
MARKER = "@@LEAKLENS-BENCH@@"

ALL_SHAPES = (
    "baseline",
    "narrow",
    "wide",
    "high_cardinality",
    "low_cardinality",
    "duplicate_heavy",
    "grouped",
    "missing",
    "two_file",
)

# Rough bytes per CSV row, used only to pick a generation chunk size.
_ROW_BYTES = {
    "baseline": 62,
    "narrow": 36,
    "wide": 330,
    "high_cardinality": 52,
    "low_cardinality": 44,
    "duplicate_heavy": 55,
    "grouped": 40,
    "missing": 46,
    "two_file": 62,
}

_POOLS: dict[tuple[int, int], Any] = {}


# --------------------------------------------------------------------------- #
# synthetic data
# --------------------------------------------------------------------------- #


def _frame(shape: str, rows: int, start: int, seed: int):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed * 1_000_003 + start)
    index = np.arange(start, start + rows)
    uid = [f"row{i:09d}" for i in index]
    target = (rng.random(rows) < 0.4).astype("int8")
    if shape == "narrow":
        return pd.DataFrame(
            {"uid": uid, "x": rng.normal(size=rows).round(6), "target": target}
        )
    if shape == "baseline":
        return pd.DataFrame(
            {
                "uid": uid,
                "team": [f"t{v}" for v in rng.integers(0, 40, rows)],
                "x": rng.normal(size=rows).round(6),
                "y": rng.normal(size=rows).round(6),
                "z": rng.normal(size=rows).round(6),
                "cat": [f"c{v}" for v in rng.integers(0, 8, rows)],
                "flag": rng.integers(0, 2, rows),
                "leak": (target * 5.0 + rng.normal(scale=0.1, size=rows)).round(6),
                "target": target,
            }
        )
    if shape == "wide":
        data: dict[str, Any] = {"uid": uid}
        for column in range(30):
            data[f"n{column:02d}"] = rng.normal(size=rows).round(6)
        for column in range(8):
            levels = 20 + column
            data[f"k{column:02d}"] = [
                f"v{value}" for value in rng.integers(0, levels, rows)
            ]
        data["leak"] = (target * 5.0 + rng.normal(scale=0.1, size=rows)).round(6)
        data["target"] = target
        return pd.DataFrame(data)
    if shape == "high_cardinality":
        return pd.DataFrame(
            {
                "uid": uid,
                "code": [f"k{value:09d}" for value in index],
                "name": [f"n{value:09d}" for value in index],
                "x": rng.normal(size=rows).round(6),
                "target": target,
            }
        )
    if shape == "low_cardinality":
        return pd.DataFrame(
            {
                "uid": uid,
                "c1": [f"a{v}" for v in rng.integers(0, 4, rows)],
                "c2": [f"b{v}" for v in rng.integers(0, 6, rows)],
                "c3": [f"c{v}" for v in rng.integers(0, 10, rows)],
                "x": rng.normal(size=rows).round(6),
                "target": target,
            }
        )
    if shape == "duplicate_heavy":
        pool = _pool(seed)
        pick = rng.integers(0, len(pool), rows)
        return pool.iloc[pick].reset_index(drop=True)
    if shape == "grouped":
        return pd.DataFrame(
            {
                "uid": uid,
                "team": [f"g{v}" for v in rng.integers(0, 50, rows)],
                "x": rng.normal(size=rows).round(6),
                "target": target,
            }
        )
    if shape == "missing":
        x = rng.normal(size=rows)
        y = rng.normal(size=rows)
        x[rng.random(rows) < 0.15] = np.nan
        y[rng.random(rows) < 0.15] = np.nan
        cat = np.array([f"c{v}" for v in rng.integers(0, 8, rows)], dtype=object)
        cat[rng.random(rows) < 0.15] = None
        team = np.array([f"t{v}" for v in rng.integers(0, 40, rows)], dtype=object)
        team[rng.random(rows) < 0.15] = None
        target_series = target.astype("float64")
        target_series[rng.random(rows) < 0.05] = np.nan
        return pd.DataFrame(
            {
                "uid": uid,
                "x": x.round(6),
                "y": y.round(6),
                "cat": cat,
                "team": team,
                "target": target_series,
            }
        )
    raise SystemExit(f"unknown shape: {shape}")


def _pool(seed: int, size: int = 5_000):
    key = (seed, size)
    if key not in _POOLS:
        _POOLS[key] = _frame("baseline", size, 0, seed)
    return _POOLS[key]


def _chunk_rows(shape: str, target_bytes: int) -> int:
    guess = max(1, target_bytes // _ROW_BYTES[shape])
    return max(500, min(50_000, guess // 16))


def write_case(path: Path, shape: str, target_bytes: int, seed: int = 20261129) -> int:
    """Write ``path`` up to ``target_bytes``; return the row count.

    The file must stay at or below the tier size, because the tier *is* the
    per-file limit the engine is being tested against.  Chunk boundaries are
    recorded and the final over-target chunk is dropped, so the result is a
    whole number of rows no larger than the target.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    chunk = _chunk_rows(shape, target_bytes)
    rows = 0
    marks: list[tuple[int, int]] = []
    with part.open("w", newline="", encoding="utf-8") as handle:
        header = True
        while True:
            frame = _frame(shape, chunk, rows, seed)
            frame.to_csv(handle, header=header, index=False)
            header = False
            rows += len(frame)
            handle.flush()
            size = part.stat().st_size
            marks.append((size, rows))
            if size >= target_bytes:
                break
    size, rows = next(m for m in reversed(marks) if m[0] <= target_bytes)
    if size < marks[-1][0]:
        with part.open("r+b") as handle:
            handle.truncate(size)
    part.replace(path)
    return rows


def write_two_file(
    train: Path, test: Path, target_bytes: int, seed: int = 20261129
) -> tuple[int, int]:
    """Write a train split and a test split that shares 5,000 exact rows."""
    import pandas as pd

    train_rows = write_case(train, "baseline", int(target_bytes * 0.6), seed)
    head = pd.read_csv(train, nrows=5_000)
    part = test.with_name(test.name + ".part")
    test_rows = len(head)
    with part.open("w", newline="", encoding="utf-8") as handle:
        head.to_csv(handle, index=False)
        handle.flush()
        while part.stat().st_size < target_bytes - train.stat().st_size:
            frame = _frame("baseline", 5_000, 50_000_000 + test_rows, seed + 1)
            frame.to_csv(handle, header=False, index=False)
            test_rows += len(frame)
            handle.flush()
    part.replace(test)
    return train_rows, test_rows


# --------------------------------------------------------------------------- #
# process measurement
# --------------------------------------------------------------------------- #


class _MemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def peak_memory() -> tuple[int, int]:
    """(peak working set, peak page file) for this process in bytes."""
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        counters = _MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_MemoryCounters),
            ctypes.c_ulong,
        ]
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        if ok:
            return int(counters.PeakWorkingSetSize), int(counters.PeakPagefileUsage)
        return 0, 0
    status = Path("/proc/self/status")
    high = 0
    if status.exists():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                high = int(line.split()[1]) * 1024
    return high, high


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_ulong),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_ulong),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_ulong),
        ("SchedulingClass", ctypes.c_ulong),
    ]


class _IOCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", _IOCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class MemoryJob:
    """A Windows Job Object that caps commit for the child process tree."""

    def __init__(self, limit_bytes: int):
        self.enabled = os.name == "nt"
        self._kernel32 = None
        self._handle = None
        if not self.enabled:
            return
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        kernel32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_ulong,
        ]
        kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            raise OSError("CreateJobObjectW failed")
        info = _ExtendedLimits()
        # JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY
        info.BasicLimitInformation.LimitFlags = 0x00000100 | 0x00000200
        info.ProcessMemoryLimit = limit_bytes
        info.JobMemoryLimit = limit_bytes
        ok = kernel32.SetInformationJobObject(
            handle, 9, ctypes.byref(info), ctypes.sizeof(info)
        )
        if not ok:
            kernel32.CloseHandle(handle)
            raise OSError("SetInformationJobObject failed")
        self._kernel32 = kernel32
        self._handle = handle

    def assign(self, process_handle: int) -> bool:
        """Attach the child; False means the limit could not be enforced."""
        if not self.enabled:
            return False
        # The child is assigned just after spawn, before it imports pandas; the
        # limit covers every allocation the audit makes.
        return bool(
            self._kernel32.AssignProcessToJobObject(
                self._handle, ctypes.c_void_p(process_handle)
            )
        )

    def close(self) -> None:
        if self._handle is not None:
            self._kernel32.CloseHandle(self._handle)
            self._handle = None


def total_memory() -> int:
    if os.name == "nt":

        class _Status(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        status = _Status()
        status.dwLength = ctypes.sizeof(status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return int(status.ullTotalPhys)
    return 0


# --------------------------------------------------------------------------- #
# parity helpers (same keys the parity test uses)
# --------------------------------------------------------------------------- #


def _key(finding) -> tuple:
    return (
        finding.severity,
        finding.kind,
        finding.column,
        finding.detail,
        tuple(finding.evidence),
    )


def _multiset(findings) -> list:
    return sorted(_key(finding) for finding in findings)


def _same(left, right) -> bool:
    if (
        isinstance(left, float)
        and isinstance(right, float)
        and math.isnan(left)
        and math.isnan(right)
    ):
        return True
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


def _expected_findings(frame, target: str):
    from leaklens.audit import audit as dataset_audit
    from leaklens.leakage import scan
    from leaklens.missingness import audit_missingness

    findings = list(scan(frame, target))
    findings += audit_missingness(frame, target).findings
    return findings, dataset_audit(frame, target)


# --------------------------------------------------------------------------- #
# one audit
# --------------------------------------------------------------------------- #


def run_case(args: argparse.Namespace) -> dict[str, Any]:
    from leaklens.scale import ScaleError, audit_large
    from leaklens.scale.budget import ResourceBudget

    path = Path(args.path)
    test_path = Path(args.test) if args.test else None
    changes: dict[str, Any] = {
        "memory_bytes": args.memory_mb * MIB,
        "chunk_rows": args.chunk_rows,
        "max_rows": args.max_rows,
        "timeout_seconds": args.timeout,
        "temp_dir": Path(args.temp_dir) if args.temp_dir else None,
    }
    if getattr(args, "temp_mb", None):
        changes["temp_bytes"] = args.temp_mb * MIB
    budget = ResourceBudget().replaced(**changes)
    last = {"at": 0.0}

    def progress(rows: int, done_bytes: int) -> None:
        if not args.progress:
            return
        now = time.monotonic()
        if now - last["at"] < 5.0:
            return
        last["at"] = now
        print(f"  progress: {rows:,} rows, {done_bytes / MIB:.0f} MiB", file=sys.stderr)

    result: dict[str, Any] = {
        "ok": True,
        "engine": "memory" if args.engine == "memory" else "leaklens.scale",
        "path": str(path),
        "test_path": str(test_path) if test_path else None,
        "input_bytes": path.stat().st_size
        + (test_path.stat().st_size if test_path else 0),
        "budget": {
            "memory_bytes": budget.memory_bytes,
            "chunk_rows": budget.chunk_rows,
            "max_rows": budget.max_rows,
            "temp_bytes": budget.temp_bytes,
            "timeout_seconds": budget.timeout_seconds,
        },
    }
    if args.engine == "memory":
        import pandas as pd

        from leaklens.missingness import audit_missingness

        frame = pd.read_csv(path)
        started = time.monotonic()
        cpu = time.process_time()
        findings, payload = _expected_findings(frame, args.target)
        missing = audit_missingness(frame, args.target).to_dict()
        result["duration_ms"] = int((time.monotonic() - started) * 1000)
        result["cpu_seconds"] = round(time.process_time() - cpu, 3)
        result["rows"] = len(frame)
        result["columns"] = frame.shape[1]
        result["audit"] = payload
        result["missingness"] = missing
        result["findings"] = [_finding_dict(item) for item in findings]
    else:
        started = time.monotonic()
        cpu = time.process_time()
        try:
            audit = audit_large(
                path,
                args.target,
                budget,
                test_path=test_path,
                group_col=args.group,
                time_col=args.time,
                progress=progress,
            )
        except ScaleError as error:
            return {
                **result,
                "ok": False,
                "error": {"kind": error.kind, "message": error.message},
                "duration_ms": int((time.monotonic() - started) * 1000),
            }
        result["duration_ms"] = audit.summary["duration_ms"]
        result["timings"] = audit.summary.get("timings", {})
        result["cpu_seconds"] = round(time.process_time() - cpu, 3)
        result["rows"] = audit.summary["rows"]
        result["columns"] = audit.summary["columns"]
        result["files"] = audit.summary["files"]
        result["test_rows"] = audit.summary["test_rows"]
        result["temp_peak_bytes"] = audit.summary["temp_bytes"]
        result["chunk_rows"] = audit.summary["chunk_rows"]
        result["skipped"] = audit.skipped
        result["audit"] = audit.audit
        result["missingness"] = audit.missingness.to_dict()
        result["findings"] = [_finding_dict(item) for item in audit.findings]
    wall = result["duration_ms"] / 1000
    result["rows_per_second"] = (
        round(result["rows"] / wall, 1) if wall > 0 and result["rows"] else None
    )
    result["cpu_fraction"] = (
        round(result["cpu_seconds"] / wall, 3) if wall > 0 else None
    )
    peak_rss, peak_page = peak_memory()
    result["peak_rss_bytes"] = peak_rss
    result["peak_pagefile_bytes"] = peak_page
    return result


def _finding_dict(finding) -> dict[str, Any]:
    return {
        "severity": finding.severity,
        "kind": finding.kind,
        "column": finding.column,
        "detail": finding.detail,
        "evidence": list(finding.evidence),
        "fingerprint": finding.fingerprint,
    }


# --------------------------------------------------------------------------- #
# child entry point
# --------------------------------------------------------------------------- #


def _case_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="bench_large.py case")
    parser.add_argument("--path", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--test")
    parser.add_argument("--group")
    parser.add_argument("--time", dest="time")
    parser.add_argument("--engine", choices=("scale", "memory"), default="scale")
    parser.add_argument("--memory-mb", type=int, default=512)
    parser.add_argument("--chunk-rows", type=int, default=100_000)
    parser.add_argument("--max-rows", type=int, default=25_000_000)
    parser.add_argument("--timeout", type=float, default=1_800.0)
    parser.add_argument("--temp-dir")
    parser.add_argument("--temp-mb", type=int)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = run_case(args)
    except Exception as error:  # noqa: BLE001 - report, never mask
        result = {
            "ok": False,
            "error": {
                "kind": "exception",
                "message": f"{type(error).__name__}: {error}",
            },
        }
    print(MARKER + json.dumps(result, default=str))
    return 0 if result.get("ok") else 3


# --------------------------------------------------------------------------- #
# suite
# --------------------------------------------------------------------------- #


def _case_plan(tiers: list[int], shapes: list[str] | None) -> list[tuple[int, str]]:
    plan: list[tuple[int, str]] = []
    for tier in tiers:
        if shapes is not None:
            selected = shapes
        elif tier <= 100:
            selected = list(ALL_SHAPES)
        elif tier <= 500:
            selected = ["baseline"]
        else:
            selected = ["baseline", "wide"]
        plan.extend((tier, shape) for shape in selected)
    return plan


def _case_name(tier: int, shape: str) -> str:
    return f"{tier}mib-{shape}"


def _system_info() -> dict[str, Any]:
    import numpy
    import pandas

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pandas": pandas.__version__,
        "numpy": numpy.__version__,
        "cpus": os.cpu_count(),
        "total_memory_bytes": total_memory(),
        "temp_dir": os.environ.get("TEMP") or os.environ.get("TMP"),
    }


def _spawn_case(
    script: Path,
    dataset: Path,
    test: Path | None,
    *,
    target: str,
    group: str | None,
    time_col: str | None,
    engine: str,
    memory_mb: int,
    chunk_rows: int,
    timeout_s: float,
    temp_dir: Path,
    limit_mb: int,
    progress: bool,
    temp_mb: int | None = None,
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(script),
        "case",
        "--path",
        str(dataset),
        "--target",
        target,
        "--engine",
        engine,
        "--memory-mb",
        str(memory_mb),
        "--chunk-rows",
        str(chunk_rows),
        "--timeout",
        str(timeout_s),
        "--temp-dir",
        str(temp_dir),
    ]
    if test is not None:
        command += ["--test", str(test)]
    if temp_mb:
        command += ["--temp-mb", str(temp_mb)]
    if group:
        command += ["--group", group]
    if time_col:
        command += ["--time", time_col]
    if progress:
        command.append("--progress")
    job = MemoryJob(limit_mb * MIB)
    started = time.monotonic()
    enforced = False
    try:
        # stderr is inherited so progress lines stay visible on the terminal.
        process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
            command,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
        )
        enforced = job.assign(int(process._handle))
        stdout, _ = process.communicate()
        code = process.returncode
    finally:
        job.close()
    wall = time.monotonic() - started
    payload: dict[str, Any] | None = None
    for line in stdout.splitlines():
        if line.startswith(MARKER):
            payload = json.loads(line[len(MARKER) :])
    if payload is None:
        payload = {
            "ok": False,
            "error": {
                "kind": "no-result",
                "message": (stdout or "")[-2000:] or f"exit {code}",
            },
        }
    payload["exit_code"] = code
    payload["limit_enforced"] = enforced
    payload["parent_wall_seconds"] = round(wall, 3)
    return payload


def _parity(script: Path, dataset: Path, args) -> dict[str, Any]:
    common = {
        "target": args.target,
        "group": None,
        "time_col": None,
        "memory_mb": args.memory_mb,
        "chunk_rows": args.chunk_rows,
        "timeout_s": args.timeout,
        "temp_dir": args.temp_dir,
        "limit_mb": args.limit_mb,
        "progress": False,
    }
    memory = _spawn_case(script, dataset, None, engine="memory", **common)
    scale = _spawn_case(script, dataset, None, engine="scale", **common)
    report: dict[str, Any] = {
        "dataset": dataset.name,
        "memory_ok": bool(memory.get("ok")),
        "scale_ok": bool(scale.get("ok")),
        "identical_findings": False,
        "identical_audit": False,
        "identical_missingness": False,
        "memory": _summary(memory),
        "scale": _summary(scale),
    }
    if report["memory_ok"] and report["scale_ok"]:
        left = sorted(
            (
                item["severity"],
                item["kind"],
                item["column"],
                item["detail"],
                tuple(item["evidence"]),
            )
            for item in memory["findings"]
        )
        right = sorted(
            (
                item["severity"],
                item["kind"],
                item["column"],
                item["detail"],
                tuple(item["evidence"]),
            )
            for item in scale["findings"]
        )
        report["identical_findings"] = left == right
        report["identical_audit"] = _same(memory["audit"], scale["audit"])
        report["identical_missingness"] = _same(
            memory.get("missingness"), scale.get("missingness")
        )
        report["memory_findings"] = len(left)
        report["scale_findings"] = len(right)
        if left != right:
            report["memory_only"] = [item for item in left if item not in right][:10]
            report["scale_only"] = [item for item in right if item not in left][:10]
    return report


def _summary(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: payload.get(key)
        for key in (
            "ok",
            "error",
            "rows",
            "columns",
            "duration_ms",
            "peak_rss_bytes",
            "peak_pagefile_bytes",
            "temp_peak_bytes",
            "rows_per_second",
            "cpu_fraction",
            "exit_code",
            "limit_enforced",
        )
    }


def _suite_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="bench_large.py suite")
    parser.add_argument("--out", default=None)
    parser.add_argument("--tiers", default="5,50,100,500,1024")
    parser.add_argument("--shapes", default=None, help="comma list, overrides the plan")
    parser.add_argument("--target", default="target")
    parser.add_argument("--memory-mb", type=int, default=512)
    parser.add_argument("--chunk-rows", type=int, default=100_000)
    parser.add_argument(
        "--timeout",
        type=float,
        default=1_800.0,
        help="wall-clock budget per case (default 1800 s, the engine default)",
    )
    parser.add_argument("--limit-mb", type=int, default=8192)
    parser.add_argument("--temp-mb", type=int)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--keep-inputs", action="store_true")
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)

    out = (
        Path(args.out)
        if args.out
        else Path(tempfile.gettempdir()) / "leaklens-phase21a"
    )
    out.mkdir(parents=True, exist_ok=True)
    data = out / "data"
    args.temp_dir = out / "tmp"
    args.temp_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    tiers = [int(value) for value in args.tiers.split(",") if value.strip()]
    shapes = (
        [value.strip() for value in args.shapes.split(",") if value.strip()]
        if args.shapes
        else None
    )
    plan = _case_plan(tiers, shapes)
    raw_path = out / "benchmarks.json"
    raw: dict[str, Any] = (
        json.loads(raw_path.read_text(encoding="utf-8"))
        if raw_path.exists()
        else {"system": _system_info(), "cases": [], "parity": []}
    )
    raw["system"] = _system_info()

    for tier, shape in plan:
        name = _case_name(tier, shape)
        target_bytes = tier * MIB
        train = data / f"{name}.csv"
        test = data / f"{name}-test.csv" if shape == "two_file" else None
        ready = train.exists() and train.stat().st_size >= target_bytes * 0.95
        if test is not None and not test.exists():
            ready = False
        if not ready:
            started = time.monotonic()
            if shape == "two_file":
                rows, test_rows = write_two_file(train, test, target_bytes, args.seed)
                print(
                    f"generated {name}: {rows:,} + {test_rows:,} rows in "
                    f"{time.monotonic() - started:.1f}s",
                    flush=True,
                )
            else:
                rows = write_case(train, shape, target_bytes, args.seed)
                print(
                    f"generated {name}: {rows:,} rows, "
                    f"{train.stat().st_size / MIB:.1f} MiB in "
                    f"{time.monotonic() - started:.1f}s",
                    flush=True,
                )
        payload = _spawn_case(
            script,
            train,
            test,
            target=args.target,
            group="team" if shape in {"two_file", "grouped"} else None,
            time_col=None,
            engine="scale",
            memory_mb=args.memory_mb,
            chunk_rows=args.chunk_rows,
            timeout_s=args.timeout,
            temp_dir=args.temp_dir,
            temp_mb=args.temp_mb,
            limit_mb=args.limit_mb,
            progress=args.progress,
        )
        payload["case"] = name
        payload["tier_mib"] = tier
        payload["shape"] = shape
        payload["input_bytes"] = train.stat().st_size + (
            test.stat().st_size if test else 0
        )
        raw["cases"] = [item for item in raw["cases"] if item.get("case") != name]
        raw["cases"].append(payload)
        raw["cases"].sort(key=lambda item: (item["tier_mib"], item["shape"]))
        raw_path.write_text(json.dumps(raw, indent=2, default=str), encoding="utf-8")
        status = "ok" if payload.get("ok") else payload.get("error", {}).get("kind")
        print(
            f"{name}: {status} rows={payload.get('rows')} "
            f"wall={payload.get('duration_ms')}ms "
            f"rss={_mib(payload.get('peak_rss_bytes'))} "
            f"temp={_mib(payload.get('temp_peak_bytes'))} "
            f"findings={len(payload.get('findings') or [])}",
            flush=True,
        )
        if tier >= 500 and not args.keep_inputs:
            train.unlink(missing_ok=True)
            if test is not None:
                test.unlink(missing_ok=True)

    if not args.skip_parity:
        small = data / "5mib-baseline.csv"
        if small.exists():
            report = _parity(script, small, args)
            raw["parity"] = [report]
            print(
                f"parity: findings={report['identical_findings']} "
                f"audit={report['identical_audit']} "
                f"missingness={report['identical_missingness']}",
                flush=True,
            )
    raw_path.write_text(json.dumps(raw, indent=2, default=str), encoding="utf-8")
    _write_markdown(raw, out / "BENCHMARKS.md")
    return 0


def _mib(value) -> str:
    if not value:
        return "-"
    return f"{value / MIB:.0f} MiB"


def _write_markdown(raw: dict[str, Any], path: Path) -> None:
    system = raw.get("system", {})
    lines = [
        "# Large-dataset benchmark",
        "",
        "All inputs are **synthetic** (fixed seed, generated by",
        "`scripts/bench_large.py`). Values are measured, not projected.",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Platform | {system.get('platform')} |",
        f"| Python | {system.get('python')} |",
        f"| pandas / numpy | {system.get('pandas')} / {system.get('numpy')} |",
        f"| CPUs | {system.get('cpus')} |",
        f"| Total RAM | {_mib(system.get('total_memory_bytes'))} |",
        "",
        "Each audit ran in a child process inside a Windows Job Object with a",
        "commit limit; peak RSS is the child's `PeakWorkingSetSize`.",
        "",
        "| Tier | Shape | Input | Rows | Cols | Files | Wall (s) | Rows/s "
        "| Peak RSS | Peak page file | Temp peak | Findings | Status |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for case in raw.get("cases", []):
        status = (
            "ok"
            if case.get("ok")
            else f"FAILED ({(case.get('error') or {}).get('kind')})"
        )
        lines.append(
            "| {tier} MiB | {shape} | {input} | {rows} | {cols} | {files} "
            "| {wall} | {rate} | {rss} | {page} | {temp} | {findings} | {status} |".format(
                tier=case.get("tier_mib"),
                shape=case.get("shape"),
                input=_mib(case.get("input_bytes")),
                rows=f"{case.get('rows'):,}" if case.get("rows") else "-",
                cols=case.get("columns") or "-",
                files=case.get("files") or "-",
                wall=round((case.get("duration_ms") or 0) / 1000, 1),
                rate=f"{case.get('rows_per_second'):,.0f}"
                if case.get("rows_per_second")
                else "-",
                rss=_mib(case.get("peak_rss_bytes")),
                page=_mib(case.get("peak_pagefile_bytes")),
                temp=_mib(case.get("temp_peak_bytes")),
                findings=len(case.get("findings") or []),
                status=status,
            )
        )
    for report in raw.get("parity", []):
        lines += [
            "",
            f"## Parity: {report.get('dataset')}",
            "",
            f"- identical findings: **{report.get('identical_findings')}**",
            f"- identical audit payload: **{report.get('identical_audit')}**",
            f"- identical missingness: **{report.get('identical_missingness')}**",
            f"- in-memory: {report.get('memory')}",
            f"- streaming: {report.get('scale')}",
        ]
        for key in ("memory_only", "scale_only"):
            if report.get(key):
                lines.append(f"- {key}: `{json.dumps(report[key])}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _report_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="bench_large.py report")
    parser.add_argument("--json", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    source = Path(args.json)
    raw = json.loads(source.read_text(encoding="utf-8"))
    target = Path(args.out) if args.out else source.with_name("BENCHMARKS.md")
    _write_markdown(raw, target)
    print(f"wrote {target}")
    return 0


# --------------------------------------------------------------------------- #
# adversarial stress cases
# --------------------------------------------------------------------------- #


def _leftovers(directory: Path) -> int:
    return len(list(directory.glob("leaklens-scale-*")))


def _stress_cases(root: Path, seed: int) -> list[tuple[str, Path, dict[str, Any], str]]:
    """(name, dataset, budget overrides, expected ScaleError kind)."""
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    cases: list[tuple[str, Path, dict[str, Any], str]] = []

    good = data / "ok.csv"
    if not good.exists():
        write_case(good, "baseline", 2 * MIB, seed)
    cases.append(("baseline", good, {}, "ok"))

    long_field = data / "long-field.csv"
    long_field.write_text(
        "uid,blob,target\n" + "".join(f"u{i},{'x' * (2 * MIB)},0\n" for i in range(3)),
        encoding="utf-8",
    )
    cases.append(("long_field", long_field, {}, "input"))

    long_record = data / "long-record.csv"
    width = 200
    header = ",".join(["uid"] + [f"c{i}" for i in range(width)] + ["target"])
    row = ",".join(["u"] + ["y" * 65536] * width + ["0"])
    long_record.write_text(
        header + "\n" + "\n".join([row] * 3) + "\n", encoding="utf-8"
    )
    cases.append(("long_record", long_record, {}, "input"))

    bad_delimiter = data / "semicolon.csv"
    bad_delimiter.write_text("a;b;target\n1;2;0\n", encoding="utf-8")
    cases.append(("bad_delimiter", bad_delimiter, {}, "format"))

    gzip = data / "gzipped.csv.gz"
    import gzip as gzip_module

    with gzip_module.open(gzip, "wb") as handle:
        handle.write(b"a,b,target\n1,2,0\n")
    cases.append(("gzip", gzip, {}, "format"))

    malformed = data / "malformed.csv"
    malformed.write_text('a,b,target\n"unterminated,2,0\n', encoding="utf-8")
    cases.append(("malformed", malformed, {}, "parse"))

    cases.append(
        (
            "budget_under_planned_temp",
            good,
            {"temp_bytes": 64 * MIB},
            "disk",
        )
    )
    return cases


def _stress_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="bench_large.py stress")
    parser.add_argument("--out", default=None)
    parser.add_argument("--target", default="target")
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args(argv)

    from leaklens.scale import CancelToken, ScaleError, audit_large
    from leaklens.scale.budget import ResourceBudget

    root = (
        Path(args.out)
        if args.out
        else Path(tempfile.gettempdir()) / "leaklens-phase21b" / "stress"
    )
    root.mkdir(parents=True, exist_ok=True)
    temp_dir = root / "tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    cases = _stress_cases(root, args.seed)
    results: list[dict[str, Any]] = []

    for name, path, overrides, expected in cases:
        budget = ResourceBudget().replaced(
            memory_bytes=32 * MIB, chunk_rows=5_000, temp_dir=temp_dir, **overrides
        )
        before = _leftovers(temp_dir)
        started = time.monotonic()
        outcome = "ok"
        message = ""
        try:
            audit_large(path, args.target, budget)
        except ScaleError as error:
            outcome, message = error.kind, error.message
        except Exception as error:  # noqa: BLE001 - the stress run must record it
            outcome, message = "exception", f"{type(error).__name__}: {error}"
        after = _leftovers(temp_dir)
        results.append(
            {
                "case": name,
                "path": path.name,
                "input_bytes": path.stat().st_size,
                "expected": expected,
                "outcome": outcome,
                "ok": outcome == expected,
                "cleanup_clean": after == before,
                "duration_ms": int((time.monotonic() - started) * 1000),
                "message": message[:200],
            }
        )
        print(
            f"{name}: {outcome} (expected {expected}) "
            f"clean={after == before} {results[-1]['duration_ms']}ms",
            flush=True,
        )

    # Cancellation during a real ingest, then confirm the workspace is gone.
    cancel_path = root / "data" / "cancel.csv"
    if not cancel_path.exists():
        write_case(cancel_path, "baseline", 8 * MIB, args.seed)
    token = CancelToken()
    budget = ResourceBudget().replaced(
        memory_bytes=32 * MIB, chunk_rows=100, temp_dir=temp_dir
    )
    before = _leftovers(temp_dir)

    def cancel_after_first_chunk(rows: int, done: int) -> None:
        token.cancel()

    started = time.monotonic()
    outcome = "ok"
    try:
        audit_large(
            cancel_path,
            args.target,
            budget,
            token=token,
            progress=cancel_after_first_chunk,
        )
    except ScaleError as error:
        outcome = error.kind
    after = _leftovers(temp_dir)
    results.append(
        {
            "case": "cancel_mid_ingest",
            "path": cancel_path.name,
            "input_bytes": cancel_path.stat().st_size,
            "expected": "cancelled",
            "outcome": outcome,
            "ok": outcome == "cancelled",
            "cleanup_clean": after == before,
            "duration_ms": int((time.monotonic() - started) * 1000),
            "message": "",
        }
    )
    print(
        f"cancel_mid_ingest: {outcome} (expected cancelled) "
        f"clean={after == before} {results[-1]['duration_ms']}ms",
        flush=True,
    )

    payload = {
        "system": _system_info(),
        "cases": results,
        "all_ok": all(item["ok"] and item["cleanup_clean"] for item in results),
    }
    target = root / "stress.json"
    target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"wrote {target}")
    return 0 if payload["all_ok"] else 1


# --------------------------------------------------------------------------- #
# cli
# --------------------------------------------------------------------------- #


def _generate_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="bench_large.py generate")
    parser.add_argument("--tier", type=int, required=True)
    parser.add_argument("--shape", default="baseline", choices=ALL_SHAPES)
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args(argv)
    out = (
        Path(args.out)
        if args.out
        else Path(tempfile.gettempdir()) / "leaklens-phase21a"
    )
    data = out / "data"
    name = _case_name(args.tier, args.shape)
    train = data / f"{name}.csv"
    target_bytes = args.tier * MIB
    started = time.monotonic()
    if args.shape == "two_file":
        rows, test_rows = write_two_file(
            train, data / f"{name}-test.csv", target_bytes, args.seed
        )
        print(f"{train}: {rows:,} rows; test {test_rows:,} rows")
    else:
        rows = write_case(train, args.shape, target_bytes, args.seed)
        print(f"{train}: {rows:,} rows, {train.stat().st_size} bytes")
    print(f"took {time.monotonic() - started:.1f}s")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"-h", "--help"}:
        print(__doc__)
        return 0
    command, rest = argv[0], argv[1:]
    if command == "generate":
        return _generate_main(rest)
    if command == "case":
        return _case_main(rest)
    if command == "suite":
        return _suite_main(rest)
    if command == "report":
        return _report_main(rest)
    if command == "stress":
        return _stress_main(rest)
    print(f"unknown command: {command}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
