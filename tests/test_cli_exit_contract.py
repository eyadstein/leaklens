"""The CLI exit-code contract: 0 clean, 1 findings, 2 errors, 130 cancelled.

CI reads exit 1 as "leakage found". An execution error that exits 1 therefore
fails a build for the wrong reason and sends the reader looking at their data.
These tests pin the boundary for every output writer, for ``init``, and for the
process entry point that maps a crash onto a code.
"""

from __future__ import annotations

import pandas as pd
import pytest

from leaklens import cli
from leaklens.cli import main, run


def _dataset(tmp_path, **columns):
    path = tmp_path / "d.csv"
    pd.DataFrame(columns).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("flag", ["--sarif", "--html", "--badge"])
def test_a_report_that_cannot_be_written_is_an_error_not_a_finding(
    tmp_path, capsys, flag
):
    data = _dataset(tmp_path, v=[1, 2, 3, 4], y=[0, 1, 0, 1])
    blocked = tmp_path / "adir"
    blocked.mkdir()

    assert main([str(data), "--target", "y", flag, str(blocked)]) == 2

    err = capsys.readouterr().err
    assert "cannot write" in err
    assert str(blocked) in err
    assert "Traceback" not in err


@pytest.mark.parametrize(
    ("flag", "name"),
    [("--sarif", "r.sarif"), ("--html", "r.html"), ("--badge", "r.json")],
)
def test_a_writable_report_still_reaches_the_gate(tmp_path, flag, name):
    # ``leak`` reproduces the target, so the audit is a high finding: the writer
    # must have run before that exit, not instead of it.
    labels = [index % 2 for index in range(40)]
    data = _dataset(tmp_path, leak=labels, y=labels)
    path = tmp_path / name

    assert main([str(data), "--target", "y", flag, str(path)]) == 1

    assert path.is_file() and path.stat().st_size > 0


def test_init_into_a_missing_directory_exits_two(tmp_path, capsys):
    target = tmp_path / "missing"

    assert main(["init", str(target)]) == 2

    err = capsys.readouterr().err
    assert "cannot write" in err
    assert "Traceback" not in err


def test_workspace_rejects_a_port_outside_the_range():
    with pytest.raises(SystemExit) as exc:
        main(["workspace", "--port", "99999", "--no-open"])
    assert exc.value.code == 2


def test_run_reports_an_internal_error_as_two_but_keeps_the_traceback(
    monkeypatch, capsys
):
    def boom():
        raise RuntimeError("engine exploded")

    monkeypatch.setattr(cli, "main", boom)

    assert run() == 2

    err = capsys.readouterr().err
    assert "RuntimeError: engine exploded" in err, "the traceback must stay visible"
    assert "not a finding" in err


def test_run_reports_ctrl_c_as_130(monkeypatch, capsys):
    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "main", interrupted)

    assert run() == 130
    assert "interrupted" in capsys.readouterr().err


def test_a_monitoring_report_that_cannot_be_read_is_announced(
    tmp_path, capsys, monkeypatch
):
    data = _dataset(tmp_path, v=[1, 2, 3, 4], y=[0, 1, 0, 1])
    monkeypatch.chdir(tmp_path)  # the report must be looked up inside the cwd

    main([str(data), "--target", "y", "--drift", "--monitoring-report", "nope.json"])

    err = capsys.readouterr().err
    assert "ignored monitoring report" in err
    assert "missing" in err


def test_a_non_utf8_csv_names_the_fix_not_just_the_codec(tmp_path, capsys):
    path = tmp_path / "latin.csv"
    path.write_bytes("name;value;y\ncafé;2;0\n".encode("latin-1"))

    assert main([str(path), "--target", "y"]) == 2

    err = capsys.readouterr().err
    assert "not valid UTF-8" in err
    assert "CSV UTF-8" in err
    assert "Traceback" not in err


def test_a_duplicate_target_header_is_refused_not_silently_mangled(tmp_path, capsys):
    path = tmp_path / "dup.csv"
    path.write_text("a,a,y\n1,9,0\n2,8,1\n3,7,0\n", encoding="utf-8")

    assert main([str(path), "--target", "a"]) == 2

    err = capsys.readouterr().err
    assert "column 'a' appears 2 times" in err
    assert "positions 0, 1" in err
    assert "--allow-duplicate-headers" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("argv", [[], ["--stream", "always"]])
def test_the_duplicate_guard_runs_before_the_streaming_path(tmp_path, argv):
    path = tmp_path / "dup.csv"
    path.write_text("a,a,y\n1,9,0\n2,8,1\n3,7,0\n", encoding="utf-8")

    assert main([str(path), "--target", "a", *argv]) == 2


def test_allow_duplicate_headers_audits_the_first_occurrence(tmp_path, capsys):
    path = tmp_path / "dup.csv"
    path.write_text("a,a,y\n1,9,0\n2,8,1\n3,7,0\n", encoding="utf-8")

    assert main([str(path), "--target", "a", "--allow-duplicate-headers"]) == 0

    err = capsys.readouterr().err
    assert "first of 2 columns named 'a'" in err


def test_duplicate_non_target_headers_are_announced_but_allowed(tmp_path, capsys):
    path = tmp_path / "dup.csv"
    path.write_text("a,a,y\n1,9,0\n2,8,1\n3,7,0\n", encoding="utf-8")

    assert main([str(path), "--target", "y"]) == 0

    err = capsys.readouterr().err
    assert "duplicate column 'a'" in err
    assert "each is audited as a separate column" in err


def test_a_partially_null_target_is_announced(tmp_path, capsys):
    path = tmp_path / "partial.csv"
    path.write_text("x,y\n1,0\n2,\n3,1\n4,\n5,0\n6,1\n", encoding="utf-8")

    assert main([str(path), "--target", "y"]) == 0

    err = capsys.readouterr().err
    assert "2 of 6 values empty" in err
    assert "covers only the labelled rows" in err


def test_the_sheet_flag_selects_a_worksheet(tmp_path, capsys):
    pytest.importorskip("openpyxl")
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"x": [1, 2], "y": [0, 1]}).to_excel(
            writer, sheet_name="train", index=False
        )
        pd.DataFrame({"feature": [1, 2], "y": [0, 1]}).to_excel(
            writer, sheet_name="extra", index=False
        )

    assert main([str(path), "--target", "y", "--sheet", "EXTRA"]) == 0
    assert "auditing 'extra' only" in capsys.readouterr().err


def test_the_sheet_flag_is_rejected_for_a_csv(tmp_path, capsys):
    path = _dataset(tmp_path, v=[1, 2, 3, 4], y=[0, 1, 0, 1])

    assert main([str(path), "--target", "y", "--sheet", "train"]) == 2
    assert "only applies to .xlsx" in capsys.readouterr().err


def test_images_rejects_a_missing_folder_instead_of_reporting_clean(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["images", "no_such_train", "no_such_test"])
    assert exc.value.code == 2
    assert "train folder not found" in capsys.readouterr().err
