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
        assert workspace.measure() >= 1
        assert (workspace.path / ".leaklens-job").is_file()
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
    assert payload["max_field_bytes"] == 1024 * 1024
    assert payload["max_record_bytes"] == 8 * 1024 * 1024
    np.testing.assert_equal(sorted(payload), sorted(ResourceBudget().public_dict()))


def test_record_limits_are_validated():
    with pytest.raises(ScaleError) as exc:
        ResourceBudget(max_field_bytes=2048, max_record_bytes=1024)
    assert exc.value.kind == "input"
    with pytest.raises(ScaleError):
        ResourceBudget(max_record_bytes=1024**3 + 1)
    with pytest.raises(ScaleError):
        ResourceBudget(max_field_bytes=10)


def test_env_parses_field_and_record_caps():
    budget = ResourceBudget.from_env(
        {
            "LEAKLENS_SCALE_MAX_FIELD_MB": "2",
            "LEAKLENS_SCALE_MAX_RECORD_MB": "16",
        }
    )
    assert budget.max_field_bytes == 2 * 1024 * 1024
    assert budget.max_record_bytes == 16 * 1024 * 1024


def test_workspace_names_cannot_escape_the_private_directory():
    with TempWorkspace(ResourceBudget()) as workspace:
        assert workspace.file("rows").parent == workspace.path
        for name in ("", ".", "..", "../escape", "a/b", "a\\b", "C:evil"):
            with pytest.raises(ScaleError) as exc:
                workspace.file(name)
            assert exc.value.kind == "disk"


def test_workspace_cleanup_is_idempotent():
    workspace = TempWorkspace(ResourceBudget())
    workspace.cleanup()
    workspace.cleanup()
    assert not workspace.path.exists()


def test_workspace_reports_an_invalid_temp_dir_as_a_disk_error(tmp_path):
    blocker = tmp_path / "file-not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(ScaleError) as exc:
        TempWorkspace(ResourceBudget(temp_dir=blocker))
    assert exc.value.kind == "disk"


def test_sweep_stale_only_removes_old_marked_directories(tmp_path):
    import os
    import time

    from leaklens.scale.budget import MARKER, sweep_stale

    old = tmp_path / "leaklens-scale-old"
    old.mkdir()
    (old / MARKER).write_text("leaklens-scale", encoding="utf-8")
    stamp = time.time() - 2 * 86_400
    os.utime(old / MARKER, (stamp, stamp))
    fresh = tmp_path / "leaklens-scale-fresh"
    fresh.mkdir()
    (fresh / MARKER).write_text("leaklens-scale", encoding="utf-8")
    foreign = tmp_path / "leaklens-scale-foreign"
    foreign.mkdir()
    (foreign / MARKER).write_text("not ours", encoding="utf-8")
    os.utime(foreign / MARKER, (stamp, stamp))

    assert sweep_stale(tmp_path) == 1
    assert not old.exists()
    assert fresh.exists()
    assert foreign.exists()


def test_a_custom_temp_root_is_swept_on_first_use(tmp_path):
    import os
    import time

    from leaklens.scale.budget import MARKER

    root = tmp_path / "scratch"
    root.mkdir()
    stale = root / "leaklens-scale-crashed"
    stale.mkdir()
    (stale / MARKER).write_text("leaklens-scale", encoding="utf-8")
    stamp = time.time() - 2 * 86_400
    os.utime(stale / MARKER, (stamp, stamp))

    with TempWorkspace(ResourceBudget().replaced(temp_dir=root)) as workspace:
        assert workspace.path.parent == root
        assert not stale.exists()
        assert workspace.path.exists()


def test_disk_errors_keep_the_closed_vocabulary():
    import errno

    from leaklens.scale.budget import disk_error

    full = disk_error(OSError(errno.ENOSPC, "no space"))
    assert full.kind == "disk"
    assert "disk space" in full.message
    denied = disk_error(OSError(errno.EACCES, "denied"))
    assert denied.kind == "disk"
    assert "not writable" in denied.message
    assert "cell" not in full.message


def test_preflight_memory_refuses_more_than_three_quarters(monkeypatch):
    from leaklens.scale.budget import preflight_memory

    monkeypatch.setattr(
        "leaklens.scale.budget.total_memory_bytes", lambda: 1024 * 1024 * 1024
    )
    preflight_memory(ResourceBudget(memory_bytes=512 * 1024 * 1024))
    with pytest.raises(ScaleError) as exc:
        preflight_memory(ResourceBudget(memory_bytes=1024 * 1024 * 1024))
    assert exc.value.kind == "memory"


def test_total_memory_bytes_is_positive_when_reported():
    from leaklens.scale.budget import total_memory_bytes

    total = total_memory_bytes()
    assert total is None or total > 0
