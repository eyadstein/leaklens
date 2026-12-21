"""Adversarial archive and upload-boundary tests (Phase 54)."""

from __future__ import annotations

import asyncio
import gzip
import io
import stat
import struct
import time
import tracemalloc
import types
import zipfile

import pytest

from leaklens import archive
from leaklens.archive import (
    ArchiveFormatError,
    ArchiveLimits,
    DatasetLimitError,
    open_archive,
    read_header_line,
    validate_archive,
)
from leaklens.readers import UnsupportedFormatError, read_dataset

CSV = b"a,b\n1,2\n3,4\n"
TSV = b"a\tb\n1\t2\n3\t4\n"
MIB = 1024 * 1024


def _zip(entries, *, compression=zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression) as zf:
        for name, data in entries:
            if isinstance(name, zipfile.ZipInfo):
                zf.writestr(name, data)
            else:
                zf.writestr(name, data)
    return buf.getvalue()


def _nested_gzip(payload: bytes, layers: int) -> bytes:
    data = payload
    for _ in range(layers):
        data = gzip.compress(data, mtime=0)
    return data


def _csv_gzip(total_bytes: int) -> bytes:
    """A small gzip stream whose CSV payload expands to about total_bytes."""
    buf = io.BytesIO()
    line = b"1,2\n" * 256
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as f:
        f.write(b"a,b\n")
        written = 4
        while written < total_bytes:
            take = min(len(line), total_bytes - written)
            f.write(line[:take])
            written += take
    return buf.getvalue()


def _set_zip_flag(data: bytes, bit: int = 0x1) -> bytes:
    out = bytearray(data)
    for signature, offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        start = 0
        while True:
            index = out.find(signature, start)
            if index < 0:
                break
            pos = index + offset
            value = int.from_bytes(out[pos : pos + 2], "little") | bit
            out[pos : pos + 2] = value.to_bytes(2, "little")
            start = index + 4
    return bytes(out)


def test_gzip_formats_buffers_renamed_and_uppercase(tmp_path):
    df = read_dataset(io.BytesIO(gzip.compress(CSV)), "data.csv.gz")
    assert df.to_dict("list") == {"a": [1, 3], "b": [2, 4]}

    tsv = read_dataset(io.BytesIO(gzip.compress(TSV)), "data.TSV.GZ")
    assert tsv.to_dict("list") == {"a": [1, 3], "b": [2, 4]}

    # A renamed gzip archive still opens when its name declares a format; a
    # missing suffix is refused rather than guessed as CSV (Phase 48).
    renamed = read_dataset(io.BytesIO(gzip.compress(CSV)), "data.csv")
    assert renamed.to_dict("list") == {"a": [1, 3], "b": [2, 4]}
    assert renamed.attrs["archive_warnings"]
    with pytest.raises(UnsupportedFormatError):
        read_dataset(io.BytesIO(gzip.compress(CSV)), "upload")

    path = tmp_path / "data.CSV.GZ"
    path.write_bytes(gzip.compress(CSV))
    assert len(read_dataset(path)) == 2

    records = b'[{"a":1,"b":2},{"a":3,"b":4}]'
    assert len(read_dataset(io.BytesIO(gzip.compress(records)), "data.json.gz")) == 2

    concat = gzip.compress(b"a,b\n1,2\n") + gzip.compress(b"3,4\n")
    joined = read_dataset(io.BytesIO(concat), "data.csv.gz")
    assert joined.to_dict("list") == {"a": [1, 3], "b": [2, 4]}

    # gzip bytes named .zip have no declared inner format; refuse instead of
    # falling back to CSV.
    with pytest.raises(ArchiveFormatError, match="no dataset suffix"):
        read_dataset(io.BytesIO(gzip.compress(CSV)), "gzip_named.zip")


def test_corrupt_gzip_and_wrong_magic_fail_cleanly():
    with pytest.raises(ArchiveFormatError):
        read_dataset(io.BytesIO(gzip.compress(CSV)[:-5]), "data.csv.gz")
    with pytest.raises(ArchiveFormatError):
        read_dataset(io.BytesIO(gzip.compress(CSV) + b"garbage"), "data.csv.gz")
    with pytest.raises(ArchiveFormatError):
        read_dataset(io.BytesIO(b"a,b\n1,2\n"), "data.csv.gz")
    with pytest.raises(ArchiveFormatError):
        read_dataset(io.BytesIO(b"PK\x03\x04garbage"), "data.zip")


def test_zip_selection_metadata_and_ambiguity():
    assert len(read_dataset(io.BytesIO(_zip([("data.csv", CSV)])), "data.zip")) == 2
    assert len(read_dataset(io.BytesIO(_zip([("data.csv", CSV)])), "data.CSV")) == 2
    metadata = _zip(
        [
            ("__MACOSX/._data.csv", b"junk"),
            ("README.txt", b"notes"),
            ("data.csv", CSV),
        ]
    )
    assert len(read_dataset(io.BytesIO(metadata), "data.zip")) == 2
    readme = _zip([("README.md", b"notes only")])
    with pytest.raises(ArchiveFormatError, match="no supported tabular"):
        read_dataset(io.BytesIO(readme), "data.zip")
    empty = _zip([])
    with pytest.raises(ArchiveFormatError, match="no supported tabular"):
        read_dataset(io.BytesIO(empty), "data.zip")
    two = _zip([("one.csv", CSV), ("two.csv", CSV)])
    with pytest.raises(ArchiveFormatError, match="ambiguous"):
        read_dataset(io.BytesIO(two), "data.zip")


def test_zip_path_traversal_absolute_drive_unc_and_backslash():
    cases = [
        ("../escape.csv", CSV),
        ("/etc/passwd.csv", CSV),
        ("C:/escape.csv", CSV),
        ("\\\\server\\share\\escape.csv", CSV),
        ("..\\escape.csv", CSV),
    ]
    for name, data in cases:
        with pytest.raises(DatasetLimitError):
            read_dataset(io.BytesIO(_zip([(name, data)])), "data.zip")


def test_zip_symlink_special_duplicate_and_encrypted_rejected():
    link = zipfile.ZipInfo("link.csv")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with pytest.raises(DatasetLimitError, match="symbolic link"):
        read_dataset(io.BytesIO(_zip([(link, CSV)])), "data.zip")

    fifo = zipfile.ZipInfo("pipe.csv")
    fifo.external_attr = (stat.S_IFIFO | 0o644) << 16
    with pytest.raises(DatasetLimitError, match="unsupported member type"):
        read_dataset(io.BytesIO(_zip([(fifo, CSV)])), "data.zip")

    duplicate = _zip([("data.csv", CSV), ("data.csv", CSV)])
    with pytest.raises(DatasetLimitError, match="duplicate"):
        read_dataset(io.BytesIO(duplicate), "data.zip")

    encrypted = _set_zip_flag(_zip([("data.csv", CSV)]), 0x1)
    with pytest.raises(DatasetLimitError, match="encrypted"):
        read_dataset(io.BytesIO(encrypted), "data.zip")


def test_configured_limits_at_below_and_above_boundaries():
    payload = b"a" * 1000
    gz = gzip.compress(payload, mtime=0)

    limits = ArchiveLimits(max_uncompressed_bytes=len(payload))
    assert validate_archive(
        io.BytesIO(gz), "x.csv.gz", limits
    ).total_uncompressed == len(payload)
    with pytest.raises(DatasetLimitError, match="gzip"):
        validate_archive(
            io.BytesIO(gz),
            "x.csv.gz",
            ArchiveLimits(max_uncompressed_bytes=len(payload) - 1),
        )

    source_limits = ArchiveLimits(max_source_bytes=len(gz))
    assert validate_archive(io.BytesIO(gz), "x.csv.gz", source_limits).layers == 1
    with pytest.raises(DatasetLimitError, match="compressed input exceeds"):
        validate_archive(
            io.BytesIO(gz),
            "x.csv.gz",
            ArchiveLimits(max_source_bytes=len(gz) - 1),
        )

    ratio = len(payload) / len(gz)
    assert validate_archive(
        io.BytesIO(gz),
        "x.csv.gz",
        ArchiveLimits(max_ratio=ratio, ratio_floor_bytes=100),
    ).total_uncompressed == len(payload)
    with pytest.raises(DatasetLimitError, match="ratio"):
        validate_archive(
            io.BytesIO(gz),
            "x.csv.gz",
            ArchiveLimits(max_ratio=ratio * 0.9, ratio_floor_bytes=100),
        )

    zip_bytes = _zip([("data.csv", CSV)])
    member_limits = ArchiveLimits(max_members=1)
    assert (
        validate_archive(io.BytesIO(zip_bytes), "data.zip", member_limits).member_count
        == 1
    )
    with pytest.raises(DatasetLimitError, match="members"):
        validate_archive(
            io.BytesIO(_zip([("data.csv", CSV), ("other.txt", b"x")])),
            "data.zip",
            ArchiveLimits(max_members=1),
        )

    # ZIP declared-size limit is enforced from central-directory metadata
    # before the member is decompressed.
    expanded = _zip([("data.csv", b"a" * 2000)])
    with pytest.raises(DatasetLimitError, match="decompression"):
        validate_archive(
            io.BytesIO(expanded),
            "data.zip",
            ArchiveLimits(max_uncompressed_bytes=1000),
        )
    assert (
        validate_archive(
            io.BytesIO(expanded),
            "data.zip",
            ArchiveLimits(max_uncompressed_bytes=2000),
        ).total_uncompressed
        == 2000
    )


def test_zip_bomb_rejected_from_metadata_quickly_and_without_allocation():
    zip_data = _zip([("data.csv", b"A" * (2 * MIB))])
    tracemalloc.start()
    try:
        started = time.perf_counter()
        with pytest.raises(DatasetLimitError, match="decompression"):
            read_dataset(
                io.BytesIO(zip_data),
                "data.zip",
                archive_limits=ArchiveLimits(max_uncompressed_bytes=MIB),
            )
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert elapsed < 1.0
    assert peak < 2 * MIB


def test_default_ratio_rejects_extreme_expansion_above_floor():
    zeros = gzip.compress(b"\x00" * (9 * MIB), mtime=0)
    with pytest.raises(DatasetLimitError, match="ratio"):
        validate_archive(io.BytesIO(zeros), "zeros.csv.gz")
    # Below the 8 MiB floor the ratio gate stays out of the way.
    small = gzip.compress(b"\x00" * (MIB // 4), mtime=0)
    assert validate_archive(io.BytesIO(small), "small.csv.gz").layers == 1


def test_gzip_expansion_rejected_with_bounded_memory():
    gz = _csv_gzip(20 * MIB)
    tracemalloc.start()
    try:
        with pytest.raises(DatasetLimitError, match="gzip"):
            read_dataset(
                io.BytesIO(gz),
                "data.csv.gz",
                max_rows=10,
                archive_limits=ArchiveLimits(max_uncompressed_bytes=5 * MIB),
            )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 12 * MIB


def test_zip_nesting_depth_boundary():
    leaf_csv = _zip([("data.csv", CSV)])
    three = leaf_csv
    for _ in range(2):
        # Wrap another ZIP containing one .zip member named like a package.
        three = _zip([("inner.zip", three)])
    # Three archive layers (outer zip -> zip -> zip -> csv member).
    assert len(read_dataset(io.BytesIO(three), "outer.zip")) == 2

    deeper = _zip([("inner.zip", three)])
    with pytest.raises(ArchiveFormatError, match="nesting"):
        read_dataset(io.BytesIO(deeper), "outer.zip")


def test_gzip_nesting_depth_boundary():
    three = _nested_gzip(CSV, 3)
    assert len(read_dataset(io.BytesIO(three), "data.csv.gz")) == 2
    four = _nested_gzip(CSV, 4)
    with pytest.raises(ArchiveFormatError, match="nesting"):
        read_dataset(io.BytesIO(four), "data.csv.gz")


def test_header_line_bounds_and_leftover_stream_bytes():
    raw = b"a,b\n1,2\n3,4\n"
    assert read_header_line(io.BytesIO(raw), "x.csv", max_bytes=4) == b"a,b\n"
    with pytest.raises(DatasetLimitError, match="header line"):
        read_header_line(io.BytesIO(raw), "x.csv", max_bytes=3)
    long_line = b"x" * (MIB + 1)
    with pytest.raises(DatasetLimitError, match="header line"):
        read_header_line(io.BytesIO(long_line), "x.csv", max_bytes=MIB)

    gz_long = gzip.compress(long_line + b"\n" + CSV, mtime=0)
    tracemalloc.start()
    try:
        with pytest.raises(DatasetLimitError, match="header line"):
            read_dataset(io.BytesIO(gz_long), "data.csv.gz")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 4 * MIB


def test_archive_temp_files_are_closed_on_success_and_rejection(monkeypatch):
    opened = []
    real_spooled = archive.tempfile.SpooledTemporaryFile

    def tracked(*args, **kwargs):
        handle = real_spooled(*args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr(
        archive,
        "tempfile",
        types.SimpleNamespace(SpooledTemporaryFile=tracked),
    )
    payload = b"a,b\n" + b"1,2\n" * (MIB // 4)
    valid_gz = gzip.compress(payload, mtime=0)
    limits = ArchiveLimits(max_uncompressed_bytes=len(payload))
    with open_archive(
        io.BytesIO(valid_gz), "data.csv.gz", limits, seekable=True
    ) as view:
        assert view.file.read(4) == b"a,b\n"
        handle = opened[-1]
        assert not handle.closed
    assert opened and all(item.closed for item in opened)

    opened.clear()
    with (
        pytest.raises(DatasetLimitError),
        open_archive(
            io.BytesIO(valid_gz),
            "data.csv.gz",
            ArchiveLimits(max_uncompressed_bytes=1024),
            seekable=True,
        ),
    ):
        pass
    assert opened and all(item.closed for item in opened)


def test_spooled_stream_rewinds_when_raw_has_no_seekable_probe(monkeypatch):
    class NoSeekableProbe:
        def __init__(self, handle):
            self._handle = handle

        def __getattr__(self, name):
            if name == "seekable":
                raise AttributeError(name)
            return getattr(self._handle, name)

        def __enter__(self):
            self._handle.__enter__()
            return self

        def __exit__(self, *exc):
            return self._handle.__exit__(*exc)

    real_spooled = archive.tempfile.SpooledTemporaryFile
    monkeypatch.setattr(
        archive.tempfile,
        "SpooledTemporaryFile",
        lambda *args, **kwargs: NoSeekableProbe(real_spooled(*args, **kwargs)),
    )
    with open_archive(
        io.BytesIO(gzip.compress(CSV, mtime=0)), "data.csv.gz", seekable=True
    ) as view:
        assert view.file.seekable()
        assert view.file.readline() == b"a,b\n"
        view.file.seek(0)
        assert view.file.readline() == b"a,b\n"


def test_scale_engine_rejects_archives_fail_closed(tmp_path):
    pytest.importorskip("pandas")
    from leaklens.scale import CancelToken, ScaleError, audit_large, describe_large
    from leaklens.scale.budget import ResourceBudget
    from leaklens.scale.inputs import (
        iter_chunks,
        probe,
        scan_record_limits,
        streamable,
        validate_prefix,
    )

    raw = tmp_path / "data.csv.gz"
    raw.write_bytes(gzip.compress(CSV, mtime=0))
    renamed = tmp_path / "renamed.csv"
    renamed.write_bytes(gzip.compress(CSV, mtime=0))
    zip_path = tmp_path / "data.zip"
    zip_path.write_bytes(_zip([("data.csv", CSV)]))
    corrupt_zip = tmp_path / "corrupt.zip"
    corrupt_zip.write_bytes(b"not a zip file")
    renamed_zip = tmp_path / "renamed_zip.csv"
    renamed_zip.write_bytes(_zip([("data.csv", CSV)]))

    assert not streamable(raw) and not streamable(zip_path)
    for path in (raw, renamed, zip_path, corrupt_zip, renamed_zip):
        for call in (
            lambda p=path: validate_prefix(p),
            lambda p=path: scan_record_limits(p, ResourceBudget()),
            lambda p=path: probe(p, ResourceBudget()),
        ):
            with pytest.raises(ScaleError) as exc:
                call()
            assert exc.value.kind == "format"
            assert "archive" in exc.value.message

    with pytest.raises(ScaleError) as exc:
        describe_large(renamed, ResourceBudget())
    assert exc.value.kind == "format"
    with pytest.raises(ScaleError) as exc:
        audit_large(renamed, "b", ResourceBudget())
    assert exc.value.kind == "format"

    # iter_chunks also rejects before parsing.
    schema = type(
        "S",
        (),
        {
            "columns": ("a", "b"),
            "column_count": 2,
            "delimiter": ",",
            "max_record_bytes": 0,
        },
    )()
    with pytest.raises(ScaleError) as exc:
        next(iter_chunks(raw, schema, ResourceBudget(), token=CancelToken()))
    assert exc.value.kind == "format"


def test_normal_cli_paths_report_corrupt_archives_without_traceback(tmp_path, capsys):
    from leaklens import cli

    fixtures = {
        "truncated.csv.gz": gzip.compress(CSV, mtime=0)[:-5],
        "corrupt.csv.gz": b"\x1f\x8b\x08\x00" + b"\x00" * 8,
        "corrupt.zip": b"PK\x03\x04garbage",
        "empty.zip": _zip([]),
        "plain_named.csv.gz": b"a,b\n1,2\n",
        "trailing.csv.gz": gzip.compress(CSV, mtime=0) + b"garbage",
    }
    for name, data in fixtures.items():
        path = tmp_path / name
        path.write_bytes(data)
        code = cli.main([str(path), "--target", "b"])
        captured = capsys.readouterr()
        assert code == 2, (name, captured.err)
        assert "Traceback" not in captured.err
        assert "internal error" not in captured.err
        assert "cannot read dataset" in captured.err

    long_path = tmp_path / "long.csv.gz"
    long_path.write_bytes(gzip.compress(b"x" * (2 * MIB) + b"\n1\n", mtime=0))
    code = cli.main([str(long_path), "--target", "x"])
    captured = capsys.readouterr()
    assert code == 2
    assert "header line" in captured.err
    assert "Traceback" not in captured.err

    stream_path = tmp_path / "stream.zip"
    stream_path.write_bytes(b"not a zip file")
    code = cli.main([str(stream_path), "--target", "b", "--stream", "always"])
    captured = capsys.readouterr()
    assert code == 2
    assert "Traceback" not in captured.err


def test_api_audit_upload_allowlist_corrupt_and_compressed():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from leaklens.api import app

    client = TestClient(app)

    def audit(name: str, data: bytes, target: str = "b"):
        return client.post(
            "/audit",
            files={"file": (name, data, "application/octet-stream")},
            data={"target": target},
        )

    assert audit("data.csv", CSV).status_code == 200
    assert audit("data.csv.gz", gzip.compress(CSV, mtime=0)).status_code == 200
    assert audit("data.zip", _zip([("data.csv", CSV)])).status_code == 200

    corrupt_gz = audit("corrupt.csv.gz", b"\x1f\x8b\x08\x00garbage")
    assert corrupt_gz.status_code == 400
    assert "corrupt gzip" in corrupt_gz.json()["detail"]
    assert "Traceback" not in corrupt_gz.text

    corrupt_zip = audit("corrupt.zip", b"PK\x03\x04garbage")
    assert corrupt_zip.status_code == 400
    assert "corrupt" in corrupt_zip.text.lower() or "readable ZIP" in corrupt_zip.text
    assert "Traceback" not in corrupt_zip.text

    unsupported = audit("data.exe", CSV)
    assert unsupported.status_code == 415
    extensionless = audit("data", CSV)
    assert extensionless.status_code == 415

    header_bomb = gzip.compress(b"x" * (MIB + 100), mtime=0)
    long_header = audit("long.csv.gz", header_bomb)
    assert long_header.status_code == 413
    assert "header line" in long_header.text
    assert "Traceback" not in long_header.text

    oversized = audit("big.csv", b"a,b\n" + b"1,2\n" * (2 * MIB + 5))
    assert oversized.status_code == 413
    assert "too large" in oversized.text


def test_api_audit_rejects_expansion_before_parsing_with_low_memory():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from leaklens.api import UploadLimits, app

    bomb = _csv_gzip(UploadLimits.MAX_UNCOMPRESSED_BYTES + MIB)
    client = TestClient(app)
    tracemalloc.start()
    try:
        response = client.post(
            "/audit",
            files={"file": ("bomb.csv.gz", bomb, "application/octet-stream")},
            data={"target": "a"},
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert response.status_code == 413
    assert "decompression bomb limit" in response.text
    assert "Traceback" not in response.text
    assert peak < 32 * MIB


def test_api_upload_body_limit_middleware_rejects_before_reading():
    pytest.importorskip("fastapi")
    from leaklens.api import BodyLimitMiddleware

    app_calls = []

    body_chunks = []

    async def app(scope, receive, send):
        app_calls.append("called")
        while True:
            message = await receive()
            body_chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def run(scope, chunks):
        sent = []
        iterator = iter(chunks)

        async def receive():
            return next(iterator)

        async def send(message):
            sent.append(message)

        middleware = BodyLimitMiddleware(app, max_bytes=10)
        await middleware(scope, receive, send)
        return sent

    base_scope = {
        "type": "http",
        "method": "POST",
        "path": "/audit",
        "headers": [(b"content-length", b"100")],
        "query_string": b"",
        "scheme": "http",
        "server": ("test", 80),
    }
    sent = asyncio.run(run(base_scope, []))
    assert not app_calls
    assert sent[0]["status"] == 413

    chunked_scope = dict(base_scope, headers=[])
    sent = asyncio.run(
        run(
            chunked_scope,
            [
                {"type": "http.request", "body": b"123456", "more_body": True},
                {"type": "http.request", "body": b"789012", "more_body": False},
            ],
        )
    )
    assert sent[0]["status"] == 413
    assert body_chunks == [b"123456"]


def test_workspace_rejects_renamed_archive_before_parsing(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from leaklens.workspace import create_workspace_app

    root = tmp_path / "root"
    root.mkdir()
    (root / "renamed.csv").write_bytes(gzip.compress(b"x,y\n1,0\n2,1\n", mtime=0))
    (root / "package.csv").write_bytes(_zip([("data.csv", b"x,y\n1,0\n2,1\n")]))
    client = TestClient(create_workspace_app(root))

    inspect = client.post("/api/datasets/inspect", json={"path": "renamed.csv"})
    assert inspect.status_code == 415
    assert "archive" in inspect.text.lower()

    start = client.post("/api/datasets", json={"path": "renamed.csv", "target": "y"})
    assert start.status_code == 415
    start_zip = client.post(
        "/api/datasets", json={"path": "package.csv", "target": "y"}
    )
    assert start_zip.status_code == 415


def _eocd_offset(data: bytes) -> int:
    pos = data.rfind(b"PK\x05\x06")
    assert pos >= 0
    return pos


def _patch_eocd_entries(data: bytes, total: int) -> bytes:
    out = bytearray(data)
    pos = _eocd_offset(data)
    out[pos + 10 : pos + 12] = total.to_bytes(2, "little")
    return bytes(out)


def _with_zip64_directory(data: bytes, *, cd_size=None) -> bytes:
    """Rewrite a small ZIP's end records in ZIP64 form, optionally forged."""
    pos = _eocd_offset(data)
    eocd = data[pos : pos + 22]
    entries = struct.unpack_from("<H", eocd, 10)[0]
    declared_size = struct.unpack_from("<L", eocd, 12)[0]
    cd_offset = struct.unpack_from("<L", eocd, 16)[0]
    size = declared_size if cd_size is None else cd_size
    reloff = pos
    record = struct.pack(
        "<4sQ2H2L4Q",
        b"PK\x06\x06",
        44,
        45,
        45,
        0,
        0,
        entries,
        entries,
        size,
        cd_offset,
    )
    locator = struct.pack("<4sLQL", b"PK\x06\x07", 0, reloff, 1)
    new_eocd = bytearray(eocd)
    struct.pack_into("<H", new_eocd, 10, 0xFFFF)
    struct.pack_into("<L", new_eocd, 12, 0xFFFFFFFF)
    struct.pack_into("<L", new_eocd, 16, 0xFFFFFFFF)
    return data[:pos] + record + locator + bytes(new_eocd)


_NON_TABULAR = [("a.txt", b"x"), ("b.txt", b"y"), ("c.txt", b"z")]


def test_zip64_sentinel_cannot_bypass_member_cap():
    payload = _zip([("data.csv", CSV), *_NON_TABULAR])
    forged = _patch_eocd_entries(payload, 0xFFFF)
    with pytest.raises(DatasetLimitError, match="members"):
        validate_archive(io.BytesIO(forged), "data.zip", ArchiveLimits(max_members=3))
    assert (
        validate_archive(
            io.BytesIO(forged), "data.zip", ArchiveLimits(max_members=4)
        ).member_count
        == 4
    )


def test_zip64_directory_metadata_respects_member_cap():
    payload = _with_zip64_directory(_zip([("data.csv", CSV), *_NON_TABULAR]))
    with pytest.raises(DatasetLimitError, match="members"):
        validate_archive(io.BytesIO(payload), "data.zip", ArchiveLimits(max_members=3))
    assert (
        validate_archive(
            io.BytesIO(payload), "data.zip", ArchiveLimits(max_members=4)
        ).member_count
        == 4
    )


def test_malformed_zip64_metadata_rejected():
    payload = _with_zip64_directory(_zip([("data.csv", CSV)]), cd_size=0xFFFFFF)
    with pytest.raises(ArchiveFormatError):
        validate_archive(io.BytesIO(payload), "data.zip")

    sentinel = bytearray(_zip([("data.csv", CSV)]))
    pos = _eocd_offset(sentinel)
    struct.pack_into("<L", sentinel, pos + 12, 0xFFFFFFFF)
    with pytest.raises(ArchiveFormatError):
        validate_archive(io.BytesIO(bytes(sentinel)), "data.zip")


def test_malformed_central_directory_rejected():
    payload = bytearray(_zip([("data.csv", CSV)]))
    pos = _eocd_offset(payload)
    struct.pack_into("<L", payload, pos + 12, 4)  # shorter than one header
    with pytest.raises(ArchiveFormatError):
        validate_archive(io.BytesIO(bytes(payload)), "data.zip")


def test_ordinary_zip_still_reads_after_directory_precheck():
    payload = _zip([("data.csv", CSV)])
    assert validate_archive(io.BytesIO(payload), "data.zip").member_count == 1
    df = read_dataset(io.BytesIO(payload), "data.zip")
    assert df.to_dict("list") == {"a": [1, 3], "b": [2, 4]}


def test_renamed_json_is_rejected_instead_of_parsed_as_csv():
    records = b'[{"a":1,"b":2},{"a":3,"b":4}]'
    for name in ("data.zip", "data.json.zip", "data.csv"):
        with pytest.raises(ArchiveFormatError, match="JSON"):
            read_dataset(io.BytesIO(gzip.compress(records, mtime=0)), name)
    payload = _zip([("data.csv", records)])
    with pytest.raises(ArchiveFormatError, match="JSON"):
        read_dataset(io.BytesIO(payload), "data.zip")


def test_zip_json_member_reads_and_archive_warnings_attach():
    payload = _zip([("data.json", b'[{"a":1,"b":2},{"a":3,"b":4}]')])
    df = read_dataset(io.BytesIO(payload), "data.zip")
    assert df.to_dict("list") == {"a": [1, 3], "b": [2, 4]}

    records = b'[{"a":1,"b":2},{"a":3,"b":4}]'
    misnamed = read_dataset(io.BytesIO(gzip.compress(records, mtime=0)), "data.json")
    assert misnamed.to_dict("list") == {"a": [1, 3], "b": [2, 4]}
    assert misnamed.attrs["archive_warnings"]
    with pytest.raises(ArchiveFormatError, match="no dataset suffix"):
        read_dataset(io.BytesIO(gzip.compress(CSV, mtime=0)), "gzip_named.zip")
