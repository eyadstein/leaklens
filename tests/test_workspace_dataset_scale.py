"""Large local datasets stream through the workspace with bounded memory.

Small files keep the in-memory engine; anything past the upload limit is
audited from the resolved path, so the workspace never reads a 1 GiB file into
one DataFrame.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from leaklens import workspace
from leaklens.scale import ResourceBudget
from leaklens.workspace import create_workspace_app


def _large_frame(rows: int = 160_000, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    target = (rng.random(rows) < 0.4).astype(int)
    return pd.DataFrame(
        {
            "uid": [f"row-{index:07d}" for index in range(rows)],
            "x": rng.normal(size=rows),
            "cat": [f"c{int(value)}" for value in rng.integers(0, 6, rows)],
            "leak": target * 5.0,
            "target": target,
        }
    )


def _write_large(tmp_path, rows: int = 160_000) -> pd.DataFrame:
    frame = _large_frame(rows)
    path = tmp_path / "train.csv"
    frame.to_csv(path, index=False)
    assert path.stat().st_size > workspace.DATASET_LIMITS.max_bytes
    return frame


def _client(tmp_path) -> TestClient:
    return TestClient(create_workspace_app(tmp_path))


def _budget(tmp_path) -> ResourceBudget:
    return ResourceBudget().replaced(temp_dir=tmp_path / "scratch", chunk_rows=5_000)


def _wait_dataset(client, dataset_id, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.get(f"/api/datasets/{dataset_id}").json()
        if status["state"] not in ("queued", "auditing"):
            return status
        time.sleep(0.02)
    raise AssertionError("dataset audit did not finish")


def _start(client, **body):
    body.setdefault("path", "train.csv")
    body.setdefault("target", "target")
    response = client.post("/api/datasets", json=body)
    assert response.status_code == 202, response.text
    return response.json()["dataset_id"]


def test_a_six_mib_dataset_streams_completes_and_cleans_up(tmp_path, monkeypatch):
    frame = _write_large(tmp_path)
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(workspace, "workspace_budget", lambda: _budget(tmp_path))
    client = _client(tmp_path)

    dataset_id = _start(client)
    status = _wait_dataset(client, dataset_id)
    assert status["state"] == "done", status
    assert status["engine"] == "leaklens.scale"
    assert status["rows"] == len(frame)
    assert status["progress"] == 1.0

    results = client.get(f"/api/datasets/{dataset_id}/results").json()
    assert results["engine"] == "leaklens.scale"
    assert results["scale"]["rows"] == len(frame)
    assert results["summary"]["rows"] == len(frame)
    assert results["summary"]["columns"] == 5
    assert results["limits"]["chunk_rows"] == 5_000
    kinds = {finding["kind"] for finding in results["findings"]}
    assert "target_leakage" in kinds
    assert results["intelligence"]["clusters"]
    # The streaming engine removed its private workspace on the way out.
    assert not list(scratch.glob("leaklens-scale-*"))


def test_cancelling_a_streaming_audit_stops_and_reports_no_results(
    tmp_path, monkeypatch
):
    _write_large(tmp_path)
    started = threading.Event()

    def slow_audit(path, target, budget, *, token=None, progress=None, **kwargs):
        if progress is not None:
            progress(1, 1)
        started.set()
        while not token.cancelled:
            time.sleep(0.005)
        token.check()

    monkeypatch.setattr("leaklens.scale.audit.audit_large", slow_audit)
    monkeypatch.setattr(workspace, "workspace_budget", lambda: _budget(tmp_path))
    client = _client(tmp_path)

    dataset_id = _start(client)
    assert started.wait(15)
    cancel = client.post(f"/api/datasets/{dataset_id}/cancel")
    assert cancel.status_code == 200, cancel.text
    assert cancel.json()["engine"] == "leaklens.scale"

    status = _wait_dataset(client, dataset_id)
    assert status["state"] == "cancelled"
    assert status["error"] is None
    # A cancelled audit never presents itself as a completed one.
    assert client.get(f"/api/datasets/{dataset_id}/results").status_code == 409


def test_inspect_streams_metadata_without_the_in_memory_reader(tmp_path, monkeypatch):
    frame = _write_large(tmp_path)

    def boom(*_args, **_kwargs):  # pragma: no cover - only on the wrong path
        raise AssertionError("the in-memory inspector was used")

    monkeypatch.setattr(workspace, "run_inspect_job", boom)
    monkeypatch.setattr(workspace, "workspace_budget", lambda: _budget(tmp_path))
    client = _client(tmp_path)

    data = client.post("/api/datasets/inspect", json={"path": "train.csv"}).json()
    assert data["file"] == "train.csv"
    assert data["rows"] == len(frame)
    assert [column["name"] for column in data["columns"]] == [
        "uid",
        "x",
        "cat",
        "leak",
        "target",
    ]
    assert "target" in data["target_candidates"]
    assert data["preview"] and set(data["preview"][0]) == set(frame.columns)
    # The streaming budget is reported, not the 4 MiB upload guard.
    assert data["limits"]["max_bytes"] == ResourceBudget().max_bytes


def test_a_file_over_the_streaming_limit_is_rejected_by_name(tmp_path, monkeypatch):
    _write_large(tmp_path)
    # The default is 1 GiB; a small limit exercises the same check without
    # writing a gigabyte to disk.
    monkeypatch.setenv("LEAKLENS_WORKSPACE_MAX_BYTES", str(1024 * 1024))
    client = _client(tmp_path)

    inspect = client.post("/api/datasets/inspect", json={"path": "train.csv"})
    assert inspect.status_code == 413, inspect.text
    detail = inspect.json()["detail"]
    assert "streaming limit" in detail
    assert "1.0 MiB" in detail

    start = client.post("/api/datasets", json={"path": "train.csv", "target": "target"})
    assert start.status_code == 413, start.text
    assert "streaming limit" in start.json()["detail"]


def test_ai_is_refused_for_a_streamed_dataset(tmp_path, monkeypatch):
    _write_large(tmp_path)
    monkeypatch.setattr(workspace, "workspace_budget", lambda: _budget(tmp_path))
    client = _client(tmp_path)

    response = client.post(
        "/api/datasets",
        json={"path": "train.csv", "target": "target", "include_ai": True},
    )
    assert response.status_code == 422, response.text
    assert "streamed datasets" in response.json()["detail"]


def test_the_workspace_info_reports_the_streaming_budget(tmp_path):
    client = _client(tmp_path)
    streaming = client.get("/api/info").json()["streaming"]
    assert streaming["engine"] == "leaklens.scale"
    assert streaming["enabled"] is True
    assert "csv" in streaming["formats"]
    assert streaming["in_memory_below_bytes"] == workspace.DATASET_LIMITS.max_bytes
    assert streaming["budget"]["max_bytes"] == ResourceBudget().max_bytes


@pytest.mark.parametrize(
    "name, value, expected",
    [
        ("LEAKLENS_WORKSPACE_MAX_BYTES", str(2 * 1024 * 1024), 2 * 1024 * 1024),
        ("LEAKLENS_WORKSPACE_MAX_ROWS", "1000", 1000),
        ("LEAKLENS_WORKSPACE_CHUNK_ROWS", "2500", 2500),
        ("LEAKLENS_WORKSPACE_TIMEOUT_SECONDS", "60", 60.0),
    ],
)
def test_workspace_budget_reads_its_environment(monkeypatch, name, value, expected):
    monkeypatch.setenv(name, value)
    budget = workspace.workspace_budget()
    field = {
        "LEAKLENS_WORKSPACE_MAX_BYTES": "max_bytes",
        "LEAKLENS_WORKSPACE_MAX_ROWS": "max_rows",
        "LEAKLENS_WORKSPACE_CHUNK_ROWS": "chunk_rows",
        "LEAKLENS_WORKSPACE_TIMEOUT_SECONDS": "timeout_seconds",
    }[name]
    assert getattr(budget, field) == expected


def _blocking_audit(started):
    """A fake audit that runs until cancelled, so the slot is genuinely held."""

    def slow_audit(path, target, budget, *, token=None, progress=None, **kwargs):
        started.set()
        while not token.cancelled:
            time.sleep(0.005)
        token.check()

    return slow_audit


def test_a_second_large_job_is_refused_while_one_runs(tmp_path, monkeypatch):
    _write_large(tmp_path)
    started = threading.Event()
    monkeypatch.setattr("leaklens.scale.audit.audit_large", _blocking_audit(started))
    monkeypatch.setattr(workspace, "workspace_budget", lambda: _budget(tmp_path))
    client = _client(tmp_path)

    first = _start(client)
    assert started.wait(15)
    second = client.post(
        "/api/datasets", json={"path": "train.csv", "target": "target"}
    )
    assert second.status_code == 409, second.text
    assert "already running" in second.json()["detail"]

    assert client.post(f"/api/datasets/{first}/cancel").status_code == 200
    assert _wait_dataset(client, first)["state"] == "cancelled"
    # The slot is released, so a fresh job can start.
    third = _start(client)
    assert client.post(f"/api/datasets/{third}/cancel").status_code == 200
    assert _wait_dataset(client, third)["state"] == "cancelled"


def test_duplicate_cancellation_is_safe(tmp_path, monkeypatch):
    _write_large(tmp_path)
    started = threading.Event()
    monkeypatch.setattr("leaklens.scale.audit.audit_large", _blocking_audit(started))
    monkeypatch.setattr(workspace, "workspace_budget", lambda: _budget(tmp_path))
    client = _client(tmp_path)

    dataset_id = _start(client)
    assert started.wait(15)
    assert client.post(f"/api/datasets/{dataset_id}/cancel").status_code == 200
    # A duplicate cancel either re-signals the running audit or reports that it
    # has already stopped; neither may crash or lose the job state.
    assert client.post(f"/api/datasets/{dataset_id}/cancel").status_code in (200, 409)
    assert _wait_dataset(client, dataset_id)["state"] == "cancelled"
    assert client.post(f"/api/datasets/{dataset_id}/cancel").status_code == 409
