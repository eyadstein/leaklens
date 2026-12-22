"""Offline dbt project discovery, static lineage and leakage auditing."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

from leaklens.analysis.dbt import DbtError, DbtUnavailable, audit_dbt
from leaklens.cli import main
from leaklens.leakage import score

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples" / "dbt_project"
HAS_SQLGLOT = importlib.util.find_spec("sqlglot") is not None
HAS_YAML = importlib.util.find_spec("yaml") is not None
requires_dbt = pytest.mark.skipif(
    not (HAS_SQLGLOT and HAS_YAML),
    reason="dbt auditing needs the optional sql and yaml extras",
)

DEFAULT_PROJECT = 'name: demo\nversion: "1.0.0"\nmodel-paths: ["models"]\n'
SOURCES = """version: 2
sources:
  - name: raw
    tables:
      - name: orders
"""


def _write(root: Path, models=None, *, project=DEFAULT_PROJECT, yaml_text=None):
    root.mkdir(parents=True, exist_ok=True)
    if project is not False:
        (root / "dbt_project.yml").write_text(project, encoding="utf-8")
    models_dir = root / "models"
    models_dir.mkdir(exist_ok=True)
    for rel, sql in (models or {}).items():
        path = models_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(sql, encoding="utf-8")
    if yaml_text is not None:
        (models_dir / "sources.yml").write_text(yaml_text, encoding="utf-8")
    return root


def _project(tmp_path, models=None, *, project=DEFAULT_PROJECT, yaml_text=None):
    return _write(tmp_path / "dbt", models, project=project, yaml_text=yaml_text)


@requires_dbt
def test_fixture_resolves_three_models_and_one_source_offline():
    report = audit_dbt(FIXTURE, target="label")
    payload = report.to_dict()

    assert payload["project"] == "shop_dbt"
    assert payload["dialect"] == "ansi"
    assert payload["target"] == "label"
    assert len(payload["models"]) == 3
    assert len(payload["sources"]) == 1
    assert len(payload["edges"]) == 3
    assert payload["unresolved"] == []
    assert payload["cycles"] == []
    assert payload["isolated"] == []

    models = {model["name"]: model for model in payload["models"]}
    source = payload["sources"][0]
    assert source["unique_id"] == "source.shop_dbt.raw.orders"
    assert source["source"] == "raw"
    assert source["table"] == "orders"
    assert source["path"] == "models/sources.yml"
    assert source["downstream"] == ["model.shop_dbt.stg_orders"]

    assert models["stg_orders"]["upstream"] == [source["unique_id"]]
    assert models["stg_orders"]["sql_analyzed"] is True
    assert models["stg_orders"]["downstream"] == ["model.shop_dbt.leaky_features"]
    assert models["leaky_features"]["upstream"] == ["model.shop_dbt.stg_orders"]
    assert models["leaky_features"]["downstream"] == ["model.shop_dbt.predictions"]
    assert models["predictions"]["upstream"] == ["model.shop_dbt.leaky_features"]
    assert models["predictions"]["downstream"] == []

    targets = [f for f in report.findings if f.kind == "sql_target_as_feature"]
    assert len(targets) == 1
    assert targets[0].column == "models/leaky_features.sql:1"

    dumped = json.dumps(payload)
    assert str(FIXTURE.resolve()) not in dumped
    assert str(FIXTURE) not in dumped


@requires_dbt
def test_current_project_qualified_ref_and_this_do_not_guess_self_edges(tmp_path):
    root = _project(
        tmp_path,
        {
            "a.sql": "select id from {{ ref('demo', 'b') }}",
            "b.sql": "select id from {{ source('raw', 'orders') }}\n"
            "union all\nselect id from {{ this }}",
        },
        yaml_text=SOURCES,
    )
    payload = audit_dbt(root).to_dict()
    assert payload["unresolved"] == []
    assert payload["cycles"] == []
    edges = [(e["from"], e["to"], e["kind"]) for e in payload["edges"]]
    assert ("model.demo.a", "model.demo.b", "ref") in edges
    assert ("model.demo.b", "source.demo.raw.orders", "source") in edges
    assert all(source != target for source, target, _ in edges)
    assert payload["isolated"] == []


@requires_dbt
def test_external_package_ref_is_unresolved_not_guessed(tmp_path):
    root = _project(
        tmp_path,
        {
            "parent.sql": "select id from {{ source('raw', 'orders') }}",
            "child.sql": "select id from {{ ref('other_pkg', 'parent') }}",
        },
        yaml_text=SOURCES,
    )
    report = audit_dbt(root)
    payload = report.to_dict()
    unresolved = payload["unresolved"]
    assert len(unresolved) == 1
    assert unresolved[0]["reason"] == "external_package"
    assert unresolved[0]["target"] == "other_pkg.parent"
    assert unresolved[0]["model"] == "model.demo.child"
    assert all(edge["from"] != "model.demo.child" for edge in payload["edges"])
    findings = [f for f in report.findings if f.kind == "dbt_unresolved_reference"]
    assert len(findings) == 1
    assert findings[0].diagnostic is True
    assert findings[0].severity == "low"
    assert score(findings) == 100


@requires_dbt
def test_missing_parent_model_is_reported_never_guessed(tmp_path):
    root = _project(
        tmp_path,
        {
            "child.sql": "select id, label * 2 as label_score from {{ ref('missing_parent') }}"
        },
    )
    report = audit_dbt(root, target="label")
    payload = report.to_dict()
    assert payload["unresolved"][0]["reason"] == "missing_model"
    assert payload["unresolved"][0]["target"] == "missing_parent"
    assert payload["edges"] == []
    findings = [f for f in report.findings if f.kind == "dbt_unresolved_reference"]
    assert len(findings) == 1
    assert findings[0].diagnostic is True
    assert findings[0].column == "models/child.sql:1"
    assert "missing_parent" in findings[0].detail


@requires_dbt
def test_unsupported_macro_is_unresolved_and_skips_its_sql_scan(tmp_path):
    root = _project(
        tmp_path,
        {
            "parent.sql": "select id from {{ source('raw', 'orders') }}",
            "macro_model.sql": (
                "select id, label * 2 as label_score\n"
                "from {{ ref('parent') }}\n"
                "where id in {{ make_ids() }}"
            ),
        },
        yaml_text=SOURCES,
    )
    report = audit_dbt(root, target="label")
    payload = report.to_dict()
    unresolved = payload["unresolved"]
    assert len(unresolved) == 1
    assert unresolved[0]["reason"] == "unsupported_macro"
    assert unresolved[0]["target"] == "make_ids"
    assert unresolved[0]["line"] == 3
    macro = next(m for m in payload["models"] if m["name"] == "macro_model")
    assert macro["sql_analyzed"] is False
    assert any(edge["from"] == "model.demo.macro_model" for edge in payload["edges"])
    assert not any(f.kind == "sql_target_as_feature" for f in report.findings)
    assert any(f.kind == "dbt_unresolved_reference" for f in report.findings)


@requires_dbt
def test_config_and_jinja_comments_are_stripped_and_lines_preserved(tmp_path):
    root = _project(
        tmp_path,
        {
            "parent.sql": "select id from {{ source('raw', 'orders') }}",
            "child.sql": (
                "{{ config(\n"
                "    materialized='table'\n"
                ") }}\n"
                "{# ignored comment #}\n"
                "select\n"
                "    id,\n"
                "    label * 2 as label_score\n"
                "from {{ ref('parent') }}"
            ),
        },
        yaml_text=SOURCES,
    )
    report = audit_dbt(root, target="label")
    payload = report.to_dict()
    assert payload["unresolved"] == []
    child = next(m for m in payload["models"] if m["name"] == "child")
    assert child["sql_analyzed"] is True
    target = next(f for f in report.findings if f.kind == "sql_target_as_feature")
    assert target.column == "models/child.sql:5"


@requires_dbt
@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("{{ ref('parent' ~ suffix) }}", "non_literal_reference"),
        ("{{ ref(var('parent')) }}", "non_literal_reference"),
        ("{{ ref('parent', version=1) }}", "non_literal_reference"),
        ("{{ ref('parent') | upper }}", "non_literal_reference"),
        ("{{ var('relation') }}", "unsupported_macro"),
        ("{% if is_incremental() %}parent{% endif %}", "unsupported_jinja_statement"),
        ("{{ ref('parent')", "unclosed_jinja"),
    ],
)
def test_dynamic_macro_and_block_relations_are_unresolved(tmp_path, expression, reason):
    root = _project(
        tmp_path,
        {
            "parent.sql": "select id",
            "dynamic.sql": f"select id from {expression}",
        },
    )
    report = audit_dbt(root)
    payload = report.to_dict()
    dynamic = next(m for m in payload["models"] if m["name"] == "dynamic")
    assert dynamic["sql_analyzed"] is False
    assert dynamic["upstream"] == []
    assert payload["edges"] == []
    assert reason in {item["reason"] for item in payload["unresolved"]}
    assert any(f.kind == "dbt_unresolved_reference" for f in report.findings)


@requires_dbt
def test_missing_and_ambiguous_sources_are_diagnostic(tmp_path):
    root = _project(
        tmp_path,
        {"child.sql": "select id from {{ source('raw', 'missing') }}"},
        yaml_text=SOURCES,
    )
    missing = audit_dbt(root).to_dict()["unresolved"]
    assert missing[0]["reason"] == "missing_source"
    assert missing[0]["target"] == "raw.missing"

    root2 = _project(
        tmp_path / "dup",
        {"child.sql": "select id from {{ source('raw', 'orders') }}"},
        yaml_text=SOURCES,
    )
    (root2 / "models" / "more.yml").write_text(SOURCES, encoding="utf-8")
    duplicate = audit_dbt(root2)
    payload = duplicate.to_dict()
    assert payload["unresolved"][0]["reason"] == "ambiguous_source"
    assert payload["edges"] == []
    assert len(payload["sources"]) == 2
    assert any(f.kind == "dbt_unresolved_reference" for f in duplicate.findings)


@requires_dbt
def test_ambiguous_model_name_is_unresolved(tmp_path):
    root = _project(
        tmp_path,
        {
            "left/shared.sql": "select 1 as x",
            "right/shared.sql": "select 2 as x",
            "use.sql": "select x from {{ ref('shared') }}",
        },
    )
    payload = audit_dbt(root).to_dict()
    unresolved = payload["unresolved"]
    assert unresolved[0]["reason"] == "ambiguous_model"
    assert unresolved[0]["target"] == "shared"
    assert payload["edges"] == []
    assert len([m for m in payload["models"] if m["name"] == "shared"]) == 2


@requires_dbt
def test_cycles_are_reported_deterministically_as_diagnostics(tmp_path):
    root = _project(
        tmp_path,
        {
            "a.sql": "select id from {{ ref('b') }}",
            "b.sql": "select id from {{ ref('a') }}",
            "c.sql": "select id from {{ ref('c') }}",
        },
    )
    report = audit_dbt(root)
    payload = report.to_dict()
    assert payload["cycles"] == [
        ["model.demo.a", "model.demo.b"],
        ["model.demo.c"],
    ]
    cycles = [f for f in report.findings if f.kind == "dbt_dependency_cycle"]
    assert len(cycles) == 2
    assert all(f.severity == "medium" and f.diagnostic for f in cycles)
    assert all(f.column.startswith("models/") for f in cycles)
    assert score(cycles) == 100


@requires_dbt
def test_isolated_models_have_no_resolved_edges(tmp_path):
    root = _project(
        tmp_path,
        {
            "isolated.sql": "select 1 as x",
            "a.sql": "select id from {{ ref('b') }}",
            "b.sql": "select id from {{ source('raw', 'orders') }}",
        },
        yaml_text=SOURCES,
    )
    payload = audit_dbt(root).to_dict()
    assert payload["isolated"] == ["model.demo.isolated"]


@requires_dbt
def test_dbt_reports_are_deterministic_across_roots(tmp_path):
    models = {
        "child.sql": "select id from {{ ref('parent') }}",
        "parent.sql": "select id from {{ source('raw', 'orders') }}",
    }
    first = _write(tmp_path / "one", models, yaml_text=SOURCES)
    second = _write(tmp_path / "two", models, yaml_text=SOURCES)
    one = audit_dbt(first, target="label")
    two = audit_dbt(second, target="label")
    assert one.to_dict() == two.to_dict()
    assert [f.fingerprint for f in one.findings] == [
        f.fingerprint for f in two.findings
    ]
    assert audit_dbt(first, target="label").to_dict() == one.to_dict()
    assert json.dumps(one.to_dict()) == json.dumps(two.to_dict())


@requires_dbt
@pytest.mark.parametrize(
    ("project", "yaml_text"),
    [
        (False, None),
        ("name: [unclosed\n", None),
        ("version: '1.0.0'\n", None),
        ("name: demo\nmodel-paths: []\n", None),
        ("name: demo\nmodel-paths: models\n", None),
        ("name: demo\nmodel-paths: ['missing']\n", None),
        ("name: demo\nmodel-paths: ['../outside']\n", None),
        (DEFAULT_PROJECT, "sources: not-a-list\n"),
        (DEFAULT_PROJECT, "sources:\n  - name: raw\n    tables: nope\n"),
        (DEFAULT_PROJECT, "sources:\n  - name: raw\n    tables:\n      - name: 3\n"),
    ],
)
def test_invalid_project_structure_is_refused(tmp_path, project, yaml_text):
    root = _project(
        tmp_path, {"m.sql": "select 1 as x"}, project=project, yaml_text=yaml_text
    )
    with pytest.raises(DbtError):
        audit_dbt(root)


@requires_dbt
def test_project_path_must_be_a_directory(tmp_path):
    file_path = tmp_path / "not_a_project.txt"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(DbtError):
        audit_dbt(file_path)
    with pytest.raises(DbtError):
        audit_dbt(tmp_path / "absent")


@requires_dbt
def test_symlink_file_escaping_project_is_refused(tmp_path):
    root = _project(tmp_path, {"inside.sql": "select 1 as x"})
    outside = tmp_path / "outside.sql"
    outside.write_text("select 1 as x", encoding="utf-8")
    link = root / "models" / "outside.sql"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available")
    with pytest.raises(DbtError):
        audit_dbt(root)


@requires_dbt
def test_symlink_directory_is_not_walked(tmp_path):
    root = _project(tmp_path, {"inside.sql": "select 1 as x"})
    outside = tmp_path / "outside_models"
    outside.mkdir()
    (outside / "leak.sql").write_text("select 1 as x", encoding="utf-8")
    link = root / "models" / "linked"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available")
    payload = audit_dbt(root).to_dict()
    assert [model["name"] for model in payload["models"]] == ["inside"]


@requires_dbt
def test_sql_benchmark_runs_dbt_fixture_cases():
    from leaklens import bench_sql

    metrics = bench_sql.evaluate()
    assert metrics["unavailable"] is False
    assert metrics["errors"] == []
    assert metrics["dbt_skipped"] is None
    rows = {row["name"]: row for row in metrics["rows"]}
    for case in bench_sql._dbt_cases():
        assert case.name in rows
    assert (
        rows["dbt fixture resolves lineage and reports target feature"]["kinds"]
        == "sql_target_as_feature"
    )
    assert (
        rows["dbt fixture resolved graph is clean for an unrelated target"]["kinds"]
        == "-"
    )


@pytest.mark.parametrize("missing", ["yaml", "sqlglot"])
def test_missing_optional_dependencies_raise_actionable_error(
    tmp_path, monkeypatch, missing
):
    root = _project(tmp_path, {"m.sql": "select 1 as x"})
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(DbtUnavailable, match=r"leaklens-ml\[sql,yaml\]"):
        audit_dbt(root)


@requires_dbt
def test_non_dbt_sql_scan_behavior_is_unchanged():
    from leaklens.sqlscan import scan_sql

    findings = scan_sql(
        "SELECT id, label * 2 AS label_score FROM orders",
        "query.sql",
        target="label",
    )
    assert {finding.kind for finding in findings} >= {"sql_target_as_feature"}


@requires_dbt
def test_cli_dbt_json_exit_contract_and_no_absolute_root(tmp_path, capsys):
    assert main(["dbt", str(FIXTURE), "--target", "label", "--json"]) == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["$schema"].endswith("report-1.schema.json")
    assert payload["dbt"]["project"] == "shop_dbt"
    assert payload["dbt"]["target"] == "label"
    assert any(f["kind"] == "sql_target_as_feature" for f in payload["findings"])
    assert payload["trust_score"] < 100
    assert str(FIXTURE.resolve()) not in out

    assert main(["dbt", str(FIXTURE), "--target", "label", "--fail-on-findings"]) == 1
    text = capsys.readouterr().out
    assert "sql_target_as_feature" in text

    clean = _project(
        tmp_path,
        {"clean.sql": "select id from {{ source('raw', 'orders') }}"},
        yaml_text=SOURCES,
    )
    assert main(["dbt", str(clean), "--target", "label", "--fail-on-findings"]) == 0
    assert "No dbt leakage found." in capsys.readouterr().out


@requires_dbt
def test_cli_dbt_invalid_project_and_dialect_exit_two(tmp_path, capsys):
    missing = tmp_path / "missing"
    with pytest.raises(SystemExit) as exc:
        main(["dbt", str(missing)])
    assert exc.value.code == 2
    assert "dbt_project.yml" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        main(["dbt", str(FIXTURE), "--sql-dialect", "mysql"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "mysql" in err and "postgres" in err


def test_cli_dbt_missing_extras_is_actionable(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(SystemExit) as exc:
        main(["dbt", str(FIXTURE)])
    assert exc.value.code == 2
    assert "leaklens-ml[sql,yaml]" in capsys.readouterr().err
