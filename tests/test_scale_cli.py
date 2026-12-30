"""The CLI streams large datasets and keeps the in-memory path by default."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from leaklens import cli
from leaklens.config import CONFIG_NAME


def _frame(rows=400, seed=3):
    rng = np.random.default_rng(seed)
    target = rng.integers(0, 2, rows)
    return pd.DataFrame(
        {
            "uid": [f"u{index}" for index in range(rows)],
            "leak": target * 10 + rng.normal(0, 0.01, rows),
            "cat": [f"k{value}" for value in rng.integers(0, 5, rows)],
            "target": target,
        }
    )


def _write(frame, tmp_path, name="data.csv"):
    path = tmp_path / name
    frame.to_csv(path, index=False)
    return path


def _shape(payload):
    return sorted(
        (item["severity"], item["kind"], item["column"], item["detail"])
        for item in payload["findings"]
    )


def _run(capsys, argv):
    code = cli.main(argv)
    captured = capsys.readouterr()
    payload = json.loads(captured.out) if captured.out.strip().startswith("{") else None
    return code, payload, captured.err


def test_stream_always_matches_the_in_memory_audit(tmp_path, capsys):
    path = _write(_frame(600), tmp_path)
    memory_code, memory, _ = _run(
        capsys, [str(path), "--target", "target", "--stream", "never", "--json"]
    )
    scale_code, scale, _ = _run(
        capsys, [str(path), "--target", "target", "--stream", "always", "--json"]
    )
    assert memory_code == scale_code
    assert memory["trust_score"] == scale["trust_score"]
    assert _shape(memory) == _shape(scale)
    assert scale["engine"] == "leaklens.scale"
    assert scale["scale"]["rows"] == len(_frame(600))
    assert "engine" not in memory


def test_streaming_and_in_memory_agree_on_dtype_drift(tmp_path, capsys):
    n = 60
    train = pd.DataFrame(
        {"x": [1000 + index for index in range(n)], "target": [0, 1] * (n // 2)}
    )
    test = pd.DataFrame(
        {"x": [f"v{index}" for index in range(n)], "target": [0, 1] * (n // 2)}
    )
    train_path = _write(train, tmp_path, "train.csv")
    test_path = _write(test, tmp_path, "test.csv")
    memory_code, memory, _ = _run(
        capsys,
        [
            str(train_path),
            "--test",
            str(test_path),
            "--target",
            "target",
            "--stream",
            "never",
            "--json",
        ],
    )
    scale_code, scale, _ = _run(
        capsys,
        [
            str(train_path),
            "--test",
            str(test_path),
            "--target",
            "target",
            "--stream",
            "always",
            "--json",
        ],
    )
    assert memory_code == scale_code == 0
    assert memory["trust_score"] == scale["trust_score"] == 100
    assert _shape(memory) == _shape(scale)
    drift = [item for item in scale["findings"] if item["kind"] == "dtype_drift"]
    assert len(drift) == 1 and drift[0]["column"] == "x"
    assert drift[0]["diagnostic"] is True


def test_auto_stays_in_memory_below_the_threshold(tmp_path, capsys):
    path = _write(_frame(200), tmp_path)
    code, payload, _ = _run(capsys, [str(path), "--target", "target", "--json"])
    assert code in (0, 1)
    assert "scale" not in payload
    assert "engine" not in payload


def test_auto_streams_above_an_eighth_of_the_memory_budget(tmp_path, capsys):
    # 32 MiB of working memory puts the auto threshold at 4 MiB.
    path = _write(_frame(150_000), tmp_path)
    assert path.stat().st_size > 4 * 1024 * 1024
    code, payload, _ = _run(
        capsys,
        [str(path), "--target", "target", "--memory-mb", "32", "--json"],
    )
    assert code in (0, 1)
    assert payload["engine"] == "leaklens.scale"


def test_stream_never_ignores_the_size(tmp_path, capsys):
    path = _write(_frame(2_000), tmp_path)
    code, payload, _ = _run(
        capsys,
        [
            str(path),
            "--target",
            "target",
            "--stream",
            "never",
            "--memory-mb",
            "32",
            "--json",
        ],
    )
    assert code in (0, 1)
    assert "scale" not in payload


def test_time_budget_exits_two_and_writes_no_report(tmp_path, capsys):
    path = _write(_frame(40_000), tmp_path)
    report = tmp_path / "report.html"
    code, _, err = _run(
        capsys,
        [
            str(path),
            "--target",
            "target",
            "--stream",
            "always",
            "--timeout",
            "0.001",
            "--html",
            str(report),
        ],
    )
    assert code == 2
    assert "time budget" in err
    assert not report.exists()


def test_memory_floor_is_reported(tmp_path, capsys):
    path = _write(_frame(100), tmp_path)
    code, _, err = _run(
        capsys, [str(path), "--target", "target", "--memory-mb", "16", "--json"]
    )
    assert code == 2
    assert "memory_bytes must be at least 32 MiB" in err


def test_arena_is_refused_while_streaming(tmp_path, capsys):
    path = _write(_frame(100), tmp_path)
    code, _, err = _run(
        capsys,
        [str(path), "--target", "target", "--stream", "always", "--arena", "--json"],
    )
    assert code == 2
    assert "--arena" in err and "--stream never" in err


def test_drift_is_refused_while_streaming(tmp_path, capsys):
    path = _write(_frame(100), tmp_path)
    code, _, err = _run(
        capsys,
        [str(path), "--target", "target", "--stream", "always", "--drift", "--json"],
    )
    assert code == 2
    assert "--drift" in err


def test_ai_is_refused_while_streaming(tmp_path, capsys):
    path = _write(_frame(100), tmp_path)
    code, _, err = _run(
        capsys,
        [str(path), "--target", "target", "--stream", "always", "--ai", "--json"],
    )
    assert code == 2
    assert "--ai" in err


def test_graph_impact_is_refused_only_with_a_test_split(tmp_path, capsys):
    train = _write(_frame(120), tmp_path, "train.csv")
    test = _write(_frame(60, seed=9), tmp_path, "test.csv")
    code, _, err = _run(
        capsys,
        [
            str(train),
            "--target",
            "target",
            "--test",
            str(test),
            "--stream",
            "always",
            "--intelligence",
            "--json",
        ],
    )
    assert code == 2
    assert "--intelligence" in err

    # Without a test split the graph is built from findings, which streams fine.
    code, payload, _ = _run(
        capsys,
        [
            str(train),
            "--target",
            "target",
            "--stream",
            "always",
            "--intelligence",
            "--json",
        ],
    )
    assert code in (0, 1)
    assert payload["intelligence"]


def test_progress_goes_to_stderr(tmp_path, capsys):
    path = _write(_frame(30_000), tmp_path)
    code, payload, err = _run(
        capsys,
        [str(path), "--target", "target", "--stream", "always", "--progress", "--json"],
    )
    assert code in (0, 1)
    assert payload["engine"] == "leaklens.scale"
    assert "audited" in err and "rows" in err


def test_scale_config_is_honoured_and_flags_override_it(tmp_path, monkeypatch, capsys):
    (tmp_path / CONFIG_NAME).write_text(
        '[scale]\nstream = "always"\nchunk_rows = 5000\n', encoding="utf-8"
    )
    path = _write(_frame(300), tmp_path)
    monkeypatch.chdir(tmp_path)
    code, payload, _ = _run(capsys, [str(path), "--target", "target", "--json"])
    assert code in (0, 1)
    assert payload["scale"]["chunk_rows"] == 5000

    code, payload, _ = _run(
        capsys, [str(path), "--target", "target", "--chunk-rows", "1000", "--json"]
    )
    assert payload["scale"]["chunk_rows"] == 1000


def test_scale_config_error_exits_two(tmp_path, monkeypatch, capsys):
    (tmp_path / CONFIG_NAME).write_text("[scale]\nchunk_rows = 0\n", encoding="utf-8")
    path = _write(_frame(10), tmp_path)
    monkeypatch.chdir(tmp_path)
    code = cli.main([str(path), "--target", "target"])
    assert code == 2
    assert "chunk_rows" in capsys.readouterr().err


def test_field_and_record_flags_reach_the_budget(tmp_path, capsys):
    path = _write(_frame(200), tmp_path)
    code, payload, _ = _run(
        capsys,
        [
            str(path),
            "--target",
            "target",
            "--stream",
            "always",
            "--max-field-mb",
            "2",
            "--max-record-mb",
            "16",
            "--json",
        ],
    )
    assert code in (0, 1)
    budget = payload["scale"]["budget"]
    assert budget["max_field_bytes"] == 2 * 1024 * 1024
    assert budget["max_record_bytes"] == 16 * 1024 * 1024


def test_field_and_record_config_reach_the_budget(tmp_path, monkeypatch, capsys):
    (tmp_path / CONFIG_NAME).write_text(
        '[scale]\nstream = "always"\nmax_field_mb = 3\nmax_record_mb = 12\n',
        encoding="utf-8",
    )
    path = _write(_frame(200), tmp_path)
    monkeypatch.chdir(tmp_path)
    code, payload, _ = _run(capsys, [str(path), "--target", "target", "--json"])
    assert code in (0, 1)
    budget = payload["scale"]["budget"]
    assert budget["max_field_bytes"] == 3 * 1024 * 1024
    assert budget["max_record_bytes"] == 12 * 1024 * 1024


def test_a_pathological_field_exits_two_without_dumping_the_cell(tmp_path, capsys):
    marker = "CELL-CONTENT-MUST-NOT-APPEAR"
    path = tmp_path / "long.csv"
    path.write_text(
        "uid,blob,target\nu," + marker + "x" * (1200 * 1024) + ",0\n",
        encoding="utf-8",
    )
    code, _, err = _run(
        capsys, [str(path), "--target", "target", "--stream", "always", "--json"]
    )
    assert code == 2
    assert "field limit" in err
    assert marker not in err


def test_a_pathological_record_exits_two(tmp_path, capsys):
    path = tmp_path / "wide.csv"
    header = ",".join(["uid"] + [f"c{i}" for i in range(20)] + ["target"])
    row = ",".join(["u"] + ["y" * 70000] * 20 + ["0"])
    path.write_text(header + "\n" + row + "\n", encoding="utf-8")
    code, _, err = _run(
        capsys,
        [
            str(path),
            "--target",
            "target",
            "--stream",
            "always",
            "--max-record-mb",
            "1",
            "--json",
        ],
    )
    assert code == 2
    assert "record limit" in err


def test_unstreamable_test_file_keeps_the_in_memory_path(tmp_path, capsys):
    train = _write(_frame(2_000), tmp_path, "train.csv")
    test = tmp_path / "test.json"
    _frame(100, seed=9).to_json(test, orient="records")
    code, payload, _ = _run(
        capsys,
        [
            str(train),
            "--target",
            "target",
            "--test",
            str(test),
            "--memory-mb",
            "32",
            "--json",
        ],
    )
    assert code in (0, 1)
    assert "scale" not in payload


def test_empty_target_in_streamed_input_is_an_input_error(tmp_path, capsys):
    frame = _frame(400).assign(target=np.nan)
    path = _write(frame, tmp_path, "empty.csv")
    code, payload, err = _run(
        capsys, [str(path), "--target", "target", "--stream", "always"]
    )
    assert code == 2
    assert "has no values" in err
    assert payload is None


def test_empty_label_column_in_streamed_test_file_is_not_a_conflict(tmp_path, capsys):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    pd.DataFrame({"x": [1, 1, 2, 2], "y": [0, 0, 1, 1]}).to_csv(train, index=False)
    pd.DataFrame({"x": [1, 2], "y": [None, None]}).to_csv(test, index=False)
    code, payload, _ = _run(
        capsys,
        [
            str(train),
            "--target",
            "y",
            "--test",
            str(test),
            "--stream",
            "always",
            "--json",
        ],
    )
    assert code == 0
    assert all("different label" not in item["detail"] for item in payload["findings"])


def test_streamed_target_with_a_single_value_is_not_called_empty(tmp_path, capsys):
    # cardinality is exact; a rounded null_rate of 1.0 is not.
    frame = _frame(400).assign(target=np.nan)
    frame.loc[0, "target"] = 1.0
    path = _write(frame, tmp_path, "sparse.csv")
    code, _payload, err = _run(
        capsys, [str(path), "--target", "target", "--stream", "always", "--json"]
    )
    assert code in (0, 1)
    assert "has no values" not in err
