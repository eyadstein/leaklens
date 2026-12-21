"""The scan-target contract: a missing path is an error, an empty one is not.

The CLI, the Python API and the composite Action all rely on the same rule:
``--scan`` must name something that exists. Before this contract, a typo
returned an empty finding list, so the run printed ``100/100`` and exited 0.
"""

import json

import pytest

from leaklens.cli import main
from leaklens.scanner import scan_path, scan_targets

CLEAN = "x = 1\n"

HIGH = """
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
scaler.fit(X_test)
"""

MISSING = "scan target not found"


def test_missing_file_is_an_error(tmp_path, capsys):
    missing = tmp_path / "does-not-exist.py"
    assert main(["--scan", str(missing)]) == 2
    out, err = capsys.readouterr()
    assert MISSING in err
    assert str(missing) in err
    assert "No leakage found" not in out
    assert "100/100" not in out


def test_missing_directory_is_an_error(tmp_path, capsys):
    missing = tmp_path / "no-such-folder"
    assert main(["--scan", str(missing)]) == 2
    assert MISSING in capsys.readouterr().err


def test_one_missing_target_fails_the_whole_scan(tmp_path, capsys):
    clean = tmp_path / "clean.py"
    clean.write_text(CLEAN, encoding="utf-8")
    missing = tmp_path / "gone.py"
    assert main(["--scan", str(clean), str(missing)]) == 2
    assert MISSING in capsys.readouterr().err


def test_missing_target_fails_even_with_a_dataset(tmp_path, capsys):
    dataset = tmp_path / "train.csv"
    dataset.write_text("a,label\n1,0\n2,1\n", encoding="utf-8")
    missing = tmp_path / "gone.py"
    assert main([str(dataset), "--target", "label", "--scan", str(missing)]) == 2
    assert MISSING in capsys.readouterr().err


def test_existing_file_still_scans(tmp_path, capsys):
    clean = tmp_path / "clean.py"
    clean.write_text(CLEAN, encoding="utf-8")
    assert main(["--scan", str(clean)]) == 0
    assert "100/100" in capsys.readouterr().out


def test_directory_with_supported_inputs_still_scans(tmp_path):
    (tmp_path / "leaky.py").write_text(HIGH, encoding="utf-8")
    assert main(["--scan", str(tmp_path)]) == 1


def test_empty_directory_is_a_valid_empty_scan(tmp_path, capsys):
    assert main(["--scan", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "100/100" in out
    assert "No source files were scanned" in out
    assert "No leakage found" not in out


def test_directory_with_only_unsupported_files_is_a_valid_empty_scan(tmp_path, capsys):
    (tmp_path / "notes.txt").write_text("not source\n", encoding="utf-8")
    (tmp_path / "data.csv").write_text("a\n1\n", encoding="utf-8")
    assert main(["--scan", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "No scannable source files under" in out
    assert "No leakage found" not in out


def test_empty_scan_says_no_source_files(tmp_path, capsys):
    assert main(["--scan", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "No scannable source files under" in out
    assert "nothing was scanned" not in out
    assert out.splitlines()[-1] == (
        "No source files were scanned, so this is not a clean-audit result."
    )


def test_explicit_dataset_file_is_refused(tmp_path, capsys):
    data = tmp_path / "data.csv"
    data.write_text("a,label\n1,0\n2,1\n", encoding="utf-8")
    assert main(["--scan", str(data)]) == 2
    out, err = capsys.readouterr()
    assert "100/100" not in out
    assert str(data) in err
    assert "dataset" in err
    assert "--target" in err


@pytest.mark.parametrize("name", ["notes.txt", "script", "model.pkl"])
def test_explicit_non_source_file_is_refused(tmp_path, capsys, name):
    target = tmp_path / name
    target.write_text("data\n", encoding="utf-8")
    assert main(["--scan", str(target)]) == 2
    out, err = capsys.readouterr()
    assert "100/100" not in out
    assert "Python" in err and "notebook" in err


def test_explicit_uppercase_python_suffix_still_scans(tmp_path, capsys):
    clean = tmp_path / "CLEAN.PY"
    clean.write_text(CLEAN, encoding="utf-8")
    assert main(["--scan", str(clean)]) == 0
    assert "100/100" in capsys.readouterr().out


def test_dataset_audit_with_an_empty_scan_dir_is_still_clean(tmp_path, capsys):
    dataset = tmp_path / "train.csv"
    dataset.write_text("a,label\n1,0\n2,1\n", encoding="utf-8")
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main([str(dataset), "--target", "label", "--scan", str(empty)]) == 0
    out = capsys.readouterr().out
    assert "No scannable source files under" in out
    assert "No leakage found" in out


def test_json_empty_scan_marks_no_files(tmp_path, capsys):
    assert main(["--scan", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scan"]["files"] == 0
    assert payload["scan"]["empty"] is True
    assert payload["scan"]["targets"] == [str(tmp_path)]


def test_json_populated_scan_marks_scanned_files(tmp_path, capsys):
    (tmp_path / "clean.py").write_text(CLEAN, encoding="utf-8")
    assert main(["--scan", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scan"]["files"] == 1
    assert payload["scan"]["empty"] is False


def test_pipeline_only_scan_does_not_claim_nothing_was_scanned(tmp_path, capsys):
    (tmp_path / "requirements.txt").write_text("numpy==1.26.4\n", encoding="utf-8")
    assert main(["--scan", str(tmp_path), "--pipeline"]) == 0
    out = capsys.readouterr().out
    assert "nothing was scanned" not in out


def test_populated_scan_does_not_claim_nothing_was_scanned(tmp_path, capsys):
    (tmp_path / "clean.py").write_text(CLEAN, encoding="utf-8")
    assert main(["--scan", str(tmp_path)]) == 0
    assert "No scannable source files under" not in capsys.readouterr().out


def test_clean_scan_without_findings_exits_zero(tmp_path, capsys):
    clean = tmp_path / "clean.py"
    clean.write_text(CLEAN, encoding="utf-8")
    assert main(["--scan", str(clean)]) == 0
    assert "No leakage found" in capsys.readouterr().out


def test_finding_producing_scan_still_exits_one(tmp_path):
    leaky = tmp_path / "leaky.py"
    leaky.write_text(HIGH, encoding="utf-8")
    assert main(["--scan", str(leaky)]) == 1


def test_python_api_rejects_a_missing_target(tmp_path):
    with pytest.raises(FileNotFoundError, match=MISSING):
        scan_path(tmp_path / "missing.py")
    with pytest.raises(FileNotFoundError, match=MISSING):
        scan_targets(tmp_path / "missing.py")


def test_python_api_treats_an_empty_directory_as_an_empty_scan(tmp_path):
    assert scan_targets(tmp_path) == []
    assert scan_path(tmp_path) == []


# --fail-on-empty-scan: opt-in strictness, default unchanged.

FLAG = "--fail-on-empty-scan"


def test_empty_scan_still_exits_zero_without_the_flag(tmp_path, capsys):
    assert main(["--scan", str(tmp_path)]) == 0
    out, err = capsys.readouterr()
    assert "No source files were scanned" in out
    assert "no source files were scanned" not in err


def test_empty_scan_with_the_flag_exits_one(tmp_path, capsys):
    assert main(["--scan", str(tmp_path), FLAG]) == 1
    out, err = capsys.readouterr()
    assert "No source files were scanned" in out
    assert "No leakage found" not in out
    assert "no source files were scanned" in err


def test_dataset_only_directory_with_the_flag_exits_one(tmp_path, capsys):
    (tmp_path / "data.csv").write_text("a,label\n1,0\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("not source\n", encoding="utf-8")
    assert main(["--scan", str(tmp_path), FLAG]) == 1
    assert "no source files were scanned" in capsys.readouterr().err


def test_supported_source_directory_with_the_flag_exits_zero(tmp_path, capsys):
    (tmp_path / "clean.py").write_text(CLEAN, encoding="utf-8")
    assert main(["--scan", str(tmp_path), FLAG]) == 0
    out, err = capsys.readouterr()
    assert "No leakage found" in out
    assert "no source files were scanned" not in err


def test_mixed_directory_with_the_flag_exits_zero(tmp_path):
    (tmp_path / "clean.py").write_text(CLEAN, encoding="utf-8")
    (tmp_path / "data.csv").write_text("a\n1\n", encoding="utf-8")
    assert main(["--scan", str(tmp_path), FLAG]) == 0


def test_explicit_source_file_with_the_flag_exits_zero(tmp_path):
    clean = tmp_path / "clean.py"
    clean.write_text(CLEAN, encoding="utf-8")
    assert main(["--scan", str(clean), FLAG]) == 0


def test_explicit_dataset_file_with_the_flag_still_exits_two(tmp_path, capsys):
    data = tmp_path / "data.csv"
    data.write_text("a,label\n1,0\n", encoding="utf-8")
    assert main(["--scan", str(data), FLAG]) == 2
    assert "dataset" in capsys.readouterr().err


def test_missing_path_with_the_flag_still_exits_two(tmp_path, capsys):
    missing = tmp_path / "gone"
    assert main(["--scan", str(missing), FLAG]) == 2
    assert MISSING in capsys.readouterr().err


def test_findings_with_the_flag_still_exit_one(tmp_path, capsys):
    (tmp_path / "leaky.py").write_text(HIGH, encoding="utf-8")
    assert main(["--scan", str(tmp_path), FLAG]) == 1
    assert "no source files were scanned" not in capsys.readouterr().err


def test_json_empty_scan_with_the_flag_exits_one_and_stays_json(tmp_path, capsys):
    assert main(["--scan", str(tmp_path), "--json", FLAG]) == 1
    out, err = capsys.readouterr()
    payload = json.loads(out)
    assert payload["scan"]["empty"] is True
    assert payload["scan"]["files"] == 0
    assert "no source files were scanned" in err


def test_json_populated_scan_with_the_flag_exits_zero(tmp_path, capsys):
    (tmp_path / "clean.py").write_text(CLEAN, encoding="utf-8")
    assert main(["--scan", str(tmp_path), "--json", FLAG]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scan"]["files"] == 1


def test_flag_without_scan_is_a_usage_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main([FLAG])
    assert excinfo.value.code == 2
    assert "--fail-on-empty-scan needs --scan" in capsys.readouterr().err


def test_explicit_sql_file_with_the_flag_exits_zero(tmp_path):
    # Reading SQL needs the optional sql extra; CI's test job installs dev only.
    pytest.importorskip("sqlglot")
    sql = tmp_path / "query.sql"
    sql.write_text("SELECT a FROM t;\n", encoding="utf-8")
    assert main(["--scan", str(sql), FLAG]) == 0


def test_sql_directory_without_sql_flag_is_empty_with_the_flag(tmp_path, capsys):
    (tmp_path / "query.sql").write_text("SELECT a FROM t;\n", encoding="utf-8")
    assert main(["--scan", str(tmp_path), FLAG]) == 1
    assert "no source files were scanned" in capsys.readouterr().err


def test_sql_directory_with_sql_flag_is_not_empty(tmp_path):
    pytest.importorskip("sqlglot")
    (tmp_path / "query.sql").write_text("SELECT a FROM t;\n", encoding="utf-8")
    assert main(["--scan", str(tmp_path), "--sql", FLAG]) == 0


def test_dataset_audit_plus_empty_scan_with_the_flag_exits_one(tmp_path, capsys):
    # Strictness applies to the scan portion: the run did audit the dataset, but
    # the requested scan read nothing, so the flag still fails it.
    dataset = tmp_path / "train.csv"
    dataset.write_text("a,label\n1,0\n2,1\n", encoding="utf-8")
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main([str(dataset), "--target", "label", "--scan", str(empty), FLAG]) == 1
    assert "no source files were scanned" in capsys.readouterr().err
