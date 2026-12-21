"""Checks the Streamlit UI wiring without opening a browser."""

import gzip
import io
import runpy
import sys
import zipfile
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from leaklens.fixes import advice
from leaklens.leakage import Finding

LEAKY_CSV = b"label,copy\n" + b"".join(f"{i % 2},{i % 2}\n".encode() for i in range(60))


class _Stop(Exception):
    pass


class _Upload(io.BytesIO):
    def __init__(self, data: bytes, name: str, size: int | None = None):
        super().__init__(data)
        self.name = name
        self.size = len(data) if size is None else size


def _zip(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries:
            archive.writestr(name, data)
    return buf.getvalue()


def _run_ui(monkeypatch, uploads=None, holder=None):
    """Run ui.py with a fake Streamlit and optional keyed uploads."""
    uploads = uploads or {}
    fake_st = ModuleType("streamlit")
    for name in (
        "set_page_config",
        "title",
        "caption",
        "tabs",
        "columns",
        "metric",
        "file_uploader",
        "text_area",
        "dataframe",
        "success",
        "markdown",
        "write",
        "download_button",
        "json",
        "selectbox",
        "slider",
        "subheader",
        "error",
        "stop",
        "button",
    ):
        setattr(fake_st, name, Mock())

    fake_st.tabs.return_value = [nullcontext(), nullcontext(), nullcontext()]
    fake_st.file_uploader.side_effect = lambda label, type=None, key=None: uploads.get(
        key
    )
    fake_st.text_area.return_value = ""
    fake_st.columns.side_effect = lambda n: tuple(Mock() for _ in range(n))
    fake_st.selectbox.side_effect = lambda label, options, *a, **k: (
        "label" if "label" in options else ""
    )
    fake_st.slider.return_value = 0.95
    fake_st.button.return_value = False
    fake_st.stop.side_effect = _Stop
    if holder is not None:
        holder["st"] = fake_st
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)

    path = Path(__file__).resolve().parents[1] / "leaklens" / "ui.py"
    runpy.run_path(str(path))
    return fake_st


@pytest.fixture
def ui(monkeypatch):
    fake_st = ModuleType("streamlit")
    for name in (
        "set_page_config",
        "title",
        "caption",
        "tabs",
        "columns",
        "metric",
        "file_uploader",
        "text_area",
        "dataframe",
        "success",
        "markdown",
        "write",
        "download_button",
        "json",
    ):
        setattr(fake_st, name, Mock())

    fake_st.tabs.return_value = [nullcontext(), nullcontext(), nullcontext()]
    fake_st.file_uploader.return_value = None
    fake_st.text_area.return_value = ""
    fake_st.columns.return_value = (Mock(), Mock())
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)

    path = Path(__file__).resolve().parents[1] / "leaklens" / "ui.py"
    show = runpy.run_path(str(path))["show"]
    return show, fake_st


def test_ui_shows_fix_tip_and_downloads_dataset_report(ui):
    show, st = ui
    finding = Finding(
        "high", "target_leakage", "suspicious_column", "looks like a label"
    )
    show([finding], key="dataset", audit_data={"rows": 42, "cols": 2})

    st.markdown.assert_called_once()
    assert "target_leakage" in st.markdown.call_args.args[0]
    st.write.assert_called_once_with(advice("target_leakage"))

    kwargs = st.download_button.call_args.kwargs
    assert kwargs["file_name"] == "leaklens-report.html"
    assert kwargs["mime"] == "text/html"
    assert kwargs["key"] == "dataset_report"
    assert "65/100" in kwargs["data"]
    assert "suspicious_column" in kwargs["data"]
    assert "<b>rows</b> 42" in kwargs["data"]


def test_ui_download_works_with_no_findings(ui):
    show, st = ui
    show([], key="code")

    st.success.assert_called_once_with("No leakage found.")
    st.markdown.assert_not_called()
    kwargs = st.download_button.call_args.kwargs
    assert kwargs["key"] == "code_report"
    assert "100/100" in kwargs["data"]
    assert "No leakage found." in kwargs["data"]


def test_ui_skips_missing_fix_tip_but_keeps_report(ui):
    show, st = ui
    show([Finding("low", "unrecognized_kind", "example", "details")], key="code")

    st.markdown.assert_not_called()
    st.write.assert_not_called()
    assert "unrecognized_kind" in st.download_button.call_args.kwargs["data"]


def test_ui_dataset_uploaders_accept_gzip_and_zip(monkeypatch):
    train = gzip.compress(LEAKY_CSV)
    st = _run_ui(monkeypatch, {"tr": _Upload(train, "train.csv.gz")})

    types = {
        call.kwargs.get("key"): call.kwargs.get("type")
        for call in st.file_uploader.call_args_list
    }
    for key in ("tr", "te", "ar"):
        assert set(types[key]) == {"csv", "gz", "zip"}
    assert types[None] == ["py", "ipynb"]
    st.error.assert_not_called()


def test_ui_compressed_uploads_reach_the_archive_reader(monkeypatch):
    from leaklens import readers
    from leaklens.api import UploadLimits

    real_read = readers.read_dataset
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return real_read(*args, **kwargs)

    monkeypatch.setattr(readers, "read_dataset", spy)
    train = gzip.compress(LEAKY_CSV)
    test = _zip([("test.csv", b"label,copy\n0,0\n1,1\n")])
    st = _run_ui(
        monkeypatch,
        {
            "tr": _Upload(train, "train.csv.gz"),
            "te": _Upload(test, "test.zip"),
        },
    )

    st.error.assert_not_called()
    assert len(seen) == 2
    for kwargs in seen:
        assert kwargs["max_rows"] == UploadLimits.MAX_ROWS
        assert kwargs["archive_limits"].max_source_bytes == UploadLimits.MAX_BYTES
        assert (
            kwargs["archive_limits"].max_uncompressed_bytes
            == UploadLimits.MAX_UNCOMPRESSED_BYTES
        )
    report = st.download_button.call_args.kwargs["data"]
    assert "target_leakage" in report
    assert "impact" in report


def test_ui_arena_compressed_upload_reaches_the_archive_reader(monkeypatch):
    from leaklens import readers
    from leaklens.api import UploadLimits

    real_read = readers.read_dataset
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return real_read(*args, **kwargs)

    monkeypatch.setattr(readers, "read_dataset", spy)
    st = _run_ui(
        monkeypatch,
        {"ar": _Upload(gzip.compress(LEAKY_CSV), "arena.csv.gz")},
    )

    st.error.assert_not_called()
    assert len(seen) == 1
    assert seen[0]["max_rows"] == UploadLimits.MAX_ROWS
    assert (
        seen[0]["archive_limits"].max_uncompressed_bytes
        == UploadLimits.MAX_UNCOMPRESSED_BYTES
    )
    assert [c.args[0] for c in st.selectbox.call_args_list] == [
        "Target",
        "Time column (optional)",
    ]


def test_ui_rejects_corrupt_compressed_upload(monkeypatch):
    holder = {}
    with pytest.raises(_Stop):
        _run_ui(
            monkeypatch,
            {"tr": _Upload(b"PK\x03\x04garbage", "data.zip")},
            holder=holder,
        )
    st = holder["st"]
    assert "Invalid dataset" in st.error.call_args.args[0]
    st.download_button.assert_not_called()


def test_ui_rejects_ambiguous_zip_upload(monkeypatch):
    payload = _zip([("train.csv", LEAKY_CSV), ("test.csv", LEAKY_CSV)])
    holder = {}
    with pytest.raises(_Stop):
        _run_ui(
            monkeypatch,
            {"tr": _Upload(payload, "both.zip")},
            holder=holder,
        )
    st = holder["st"]
    assert "ambiguous" in st.error.call_args.args[0]
    st.download_button.assert_not_called()


def test_ui_compressed_upload_respects_decompression_limit(monkeypatch):
    from leaklens.api import UploadLimits

    monkeypatch.setattr(UploadLimits, "MAX_UNCOMPRESSED_BYTES", 128)
    holder = {}
    with pytest.raises(_Stop):
        _run_ui(
            monkeypatch,
            {"tr": _Upload(gzip.compress(LEAKY_CSV), "train.csv.gz")},
            holder=holder,
        )
    st = holder["st"]
    assert "decompression limit" in st.error.call_args.args[0]
    st.download_button.assert_not_called()


def test_ui_rejects_oversize_compressed_upload_before_reading(monkeypatch):
    from leaklens import readers
    from leaklens.api import UploadLimits

    def fail(*args, **kwargs):
        raise AssertionError("reader must not run for an oversized upload")

    monkeypatch.setattr(readers, "read_dataset", fail)
    holder = {}
    with pytest.raises(_Stop):
        _run_ui(
            monkeypatch,
            {
                "tr": _Upload(
                    gzip.compress(LEAKY_CSV),
                    "train.csv.gz",
                    size=UploadLimits.MAX_BYTES + 1,
                )
            },
            holder=holder,
        )
    st = holder["st"]
    assert "upload too large" in st.error.call_args.args[0]
    st.download_button.assert_not_called()


@pytest.mark.parametrize(
    ("key", "uploads", "message"),
    [
        ("tr", lambda data: {"tr": data}, "Invalid dataset"),
        (
            "te",
            lambda data: {"tr": _Upload(LEAKY_CSV, "train.csv"), "te": data},
            "Invalid test dataset",
        ),
        ("ar", lambda data: {"ar": data}, "Invalid dataset"),
    ],
)
def test_ui_optional_format_zip_missing_extra_fails_cleanly(
    monkeypatch, key, uploads, message
):
    from leaklens import readers

    monkeypatch.setattr(readers, "_available", lambda module: False)
    holder = {}
    with pytest.raises(_Stop):
        _run_ui(
            monkeypatch,
            uploads(_Upload(_zip([("data.parquet", b"PAR1")]), "data.zip")),
            holder=holder,
        )
    st = holder["st"]
    error = st.error.call_args.args[0]
    assert error.startswith(message)
    assert "parquet" in error
    assert "pip install" in error
    st.download_button.assert_not_called()


def test_ui_rejects_zip_without_supported_dataset_member(monkeypatch):
    holder = {}
    with pytest.raises(_Stop):
        _run_ui(
            monkeypatch,
            {"tr": _Upload(_zip([("notes.txt", b"hello")]), "notes.zip")},
            holder=holder,
        )
    st = holder["st"]
    assert "no supported tabular dataset" in st.error.call_args.args[0]
    st.download_button.assert_not_called()


def test_ui_rejects_renamed_non_gzip_upload(monkeypatch):
    holder = {}
    with pytest.raises(_Stop):
        _run_ui(
            monkeypatch,
            {"tr": _Upload(LEAKY_CSV, "train.csv.gz")},
            holder=holder,
        )
    st = holder["st"]
    assert "not a gzip stream" in st.error.call_args.args[0]
    st.download_button.assert_not_called()


@pytest.mark.parametrize(
    ("key", "uploads", "message"),
    [
        ("tr", lambda data: {"tr": data}, "Invalid dataset"),
        (
            "te",
            lambda data: {"tr": _Upload(LEAKY_CSV, "train.csv"), "te": data},
            "Invalid test dataset",
        ),
        ("ar", lambda data: {"ar": data}, "Invalid dataset"),
    ],
)
def test_ui_zero_column_upload_fails_cleanly(monkeypatch, key, uploads, message):
    holder = {}
    with pytest.raises(_Stop):
        _run_ui(
            monkeypatch,
            uploads(_Upload(_zip([("t.json", b"[]")]), "empty.zip")),
            holder=holder,
        )
    st = holder["st"]
    assert st.error.call_args.args[0].startswith(message)
    assert "no columns" in st.error.call_args.args[0]
    st.download_button.assert_not_called()


def test_ui_plain_csv_upload_unchanged(monkeypatch):
    st = _run_ui(monkeypatch, {"tr": _Upload(LEAKY_CSV, "train.csv")})
    st.error.assert_not_called()
    assert "target_leakage" in st.download_button.call_args.kwargs["data"]


def test_ui_optional_test_and_arena_oversize_rejected_before_reading(monkeypatch):
    from leaklens import readers
    from leaklens.api import UploadLimits

    real_read = readers.read_dataset
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real_read(*args, **kwargs)

    monkeypatch.setattr(readers, "read_dataset", spy)
    holder = {}
    with pytest.raises(_Stop):
        _run_ui(
            monkeypatch,
            {
                "tr": _Upload(LEAKY_CSV, "train.csv"),
                "te": _Upload(
                    gzip.compress(LEAKY_CSV),
                    "test.csv.gz",
                    size=UploadLimits.MAX_BYTES + 1,
                ),
            },
            holder=holder,
        )
    assert len(calls) == 1
    assert "upload too large" in holder["st"].error.call_args.args[0]
    holder = {}
    with pytest.raises(_Stop):
        _run_ui(
            monkeypatch,
            {
                "ar": _Upload(
                    gzip.compress(LEAKY_CSV),
                    "arena.csv.gz",
                    size=UploadLimits.MAX_BYTES + 1,
                )
            },
            holder=holder,
        )
    assert len(calls) == 1
    assert "upload too large" in holder["st"].error.call_args.args[0]
