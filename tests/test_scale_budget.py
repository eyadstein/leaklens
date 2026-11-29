from __future__ import annotations

import threading

import numpy as np
import pytest

from leaklens.scale.budget import (
    CancelToken,
    Deadline,
    ResourceBudget,
    ScaleError,
    TempWorkspace,
    planned_temp_bytes,
    preflight,
)


def test_env_parsing_clamps_and_ignores_nonsense():
    budget = ResourceBudget.from_env(
        {
            "LEAKLENS_SCALE_MAX_BYTES": "not-a-number",
            "LEAKLENS_SCALE_MEMORY_MB": "1",
            "LEAKLENS_SCALE_CHUNK_ROWS": "10",
            "LEAKLENS_SCALE_TIMEOUT": "999999",
        }
    )
    assert budget.max_bytes == 1024**3
    assert budget.memory_bytes == 32 * 1024 * 1024
    assert budget.chunk_rows == 10
    assert budget.timeout_seconds == 86_400


def test_budget_rejects_unsafe_values():
    with pytest.raises(ScaleError) as exc:
        ResourceBudget(chunk_rows=0)
    assert exc.value.kind == "input"
    with pytest.raises(ScaleError) as exc:
        ResourceBudget(memory_bytes=1024)
    assert exc.value.kind == "memory"


def test_block_values_scale_with_budget():
    small = ResourceBudget(memory_bytes=32 * 1024 * 1024)
    large = ResourceBudget(memory_bytes=512 * 1024 * 1024)
    assert 250_000 <= small.block_values <= large.block_values <= 4_000_000


def test_workspace_is_private_and_cleanup_runs_on_error():
    budget = ResourceBudget()
    with pytest.raises(ScaleError), TempWorkspace(budget) as workspace:
        (workspace.path / "data.bin").write_bytes(b"x")
        assert workspace.measure() == 1
        raise ScaleError("time", "stop")
    assert not workspace.path.exists()


def test_workspace_is_inside_the_os_temp_root():
    import tempfile
    from pathlib import Path

    with TempWorkspace(ResourceBudget()) as workspace:
        assert workspace.path.is_dir()
        root = Path(tempfile.gettempdir()).resolve()
        assert workspace.path.resolve().is_relative_to(root)


def test_workspace_tracks_temp_budget():
    budget = ResourceBudget(temp_bytes=64 * 1024 * 1024)
    with TempWorkspace(budget) as workspace:
        workspace.track(32 * 1024 * 1024)
        with pytest.raises(ScaleError) as exc:
            workspace.track(64 * 1024 * 1024)
        assert exc.value.kind == "disk"


def test_cancel_token_raises_scale_error():
    token = CancelToken()
    token.check()
    token.cancel()
    assert token.cancelled
    with pytest.raises(ScaleError) as exc:
        token.check()
    assert exc.value.kind == "cancelled"


def test_cancel_token_shares_event_across_threads():
    event = threading.Event()
    token = CancelToken(event)
    event.set()
    with pytest.raises(ScaleError):
        token.check()


def test_deadline_reports_time_kind(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("leaklens.scale.budget.time.monotonic", lambda: clock[0])
    deadline = Deadline(5)
    clock[0] = 1.0
    deadline.check()
    clock[0] = 6.0
    with pytest.raises(ScaleError) as exc:
        deadline.check()
    assert exc.value.kind == "time"
    assert "time budget" in exc.value.message


def test_preflight_refuses_when_free_space_is_short(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "leaklens.scale.budget.shutil.disk_usage",
        lambda target: type("U", (), {"free": 10 * 1024 * 1024})(),
    )
    with pytest.raises(ScaleError) as exc:
        preflight(ResourceBudget(), tmp_path, 512 * 1024 * 1024)
    assert exc.value.kind == "disk"
    assert "temp space" in exc.value.message


def test_preflight_passes_when_space_is_available(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "leaklens.scale.budget.shutil.disk_usage",
        lambda target: type("U", (), {"free": 10 * 1024**3})(),
    )
    preflight(ResourceBudget(), tmp_path, 512 * 1024 * 1024)


def test_planned_temp_bytes_is_a_bounded_multiple_of_the_cells():
    # An empty frame still needs room for the sort scratch.
    assert planned_temp_bytes(0, 10) == 64 * 1024 * 1024
    # 1 GiB-shaped dataset: 17.5M rows of 11 columns.
    assert planned_temp_bytes(17_500_000, 11) < 4 * 1024**3
    # Wider frames need proportionally more, never less than one uint64/cell.
    assert planned_temp_bytes(1_000_000, 50) > 8 * 50 * 1_000_000


def test_workspace_check_measures_bytes_on_disk():
    budget = ResourceBudget(temp_bytes=64 * 1024 * 1024)
    with TempWorkspace(budget) as workspace:
        (workspace.path / "blob.bin").write_bytes(b"x" * (65 * 1024 * 1024))
        with pytest.raises(ScaleError) as exc:
            workspace.check()
        assert exc.value.kind == "disk"
        (workspace.path / "blob.bin").unlink()
        workspace.check()


def test_public_dict_has_no_paths():
    from pathlib import Path

    payload = ResourceBudget(temp_dir=Path("C:/somewhere")).public_dict()
    assert "temp_dir" not in payload
    assert payload["chunk_rows"] >= 100_000
    np.testing.assert_equal(sorted(payload), sorted(ResourceBudget().public_dict()))
