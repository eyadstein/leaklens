"""Offline, static dbt project lineage and leakage auditing.

Discovery reads a project directory only; it never installs or runs dbt, never
evaluates arbitrary Jinja, never imports project code and never opens a
database connection. dbt findings are additive diagnostics: they never change
the existing SQL scanner's contract or trust-score gate.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from ...availability import EngineUnavailable
from ...evidence import Evidence
from ...leakage import Finding
from ...sqlscan import SUPPORTED_DIALECTS, scan_sql
from .project import DbtError, DbtProject, discover_project
from .template import ReferenceUse, RenderedTemplate, TemplateIssue, render_template

_MISSING = (
    "dbt auditing needs the optional SQL and YAML extras: "
    'pip install "leaklens-ml[sql,yaml]"'
)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")


class DbtUnavailable(EngineUnavailable):
    """SQLGlot or PyYAML is missing, so dbt auditing cannot run."""


@dataclass(frozen=True, slots=True)
class _Edge:
    from_id: str
    to_id: str
    kind: str
    target_kind: str
    path: str
    line: int


@dataclass(frozen=True, slots=True)
class DbtReport:
    """dbt graph payload plus the additive findings from the audit."""

    findings: tuple[Finding, ...]
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.payload)


def _dependencies() -> Any:
    try:
        yaml_module = importlib.import_module("yaml")
        importlib.import_module("sqlglot")
    except ImportError:
        raise DbtUnavailable(_MISSING) from None
    return yaml_module


def _safe(value: Any, limit: int) -> str:
    text = _CONTROL.sub(" ", str(value)).strip()
    return (text or "unknown")[:limit]


def _validate_target(target: Any) -> str | None:
    if target is None:
        return None
    if not isinstance(target, str):
        raise DbtError("target must be a string")
    if not target:
        return None
    if len(target) > 128 or _CONTROL.search(target):
        raise DbtError(
            "target must be at most 128 characters without control characters"
        )
    return target


def _issue_detail(reason: str, target: str) -> str:
    messages = {
        "external_package": "ref() names a package outside this project; external packages are not resolved offline",
        "missing_model": "ref() does not resolve to a model in this project; refusing to guess",
        "ambiguous_model": "ref() matches multiple models in this project; refusing to guess",
        "missing_source": "source() is not declared in this project; refusing to guess",
        "ambiguous_source": "source() is declared more than once in this project; refusing to guess",
        "non_literal_reference": "reference is not a literal ref() or source() call; refusing to evaluate Jinja",
        "unsupported_macro": "unsupported Jinja macro or expression is not evaluated offline",
        "unsupported_jinja_statement": "Jinja statement blocks are not evaluated offline",
        "unclosed_jinja": "unclosed Jinja delimiter; the template could not be rendered",
    }
    base = messages.get(reason, "dbt reference could not be resolved statically")
    return _safe(f"{base} (target {target!r})", 500)


def _unresolved_entry(
    model_id: str,
    path: str,
    line: int,
    kind: str,
    reason: str,
    target: str,
) -> dict[str, Any]:
    target = _safe(target, 128)
    return {
        "model": model_id,
        "path": path,
        "line": line,
        "kind": kind,
        "reason": reason,
        "target": target,
        "detail": _issue_detail(reason, target),
    }


def _resolve_use(
    use: ReferenceUse,
    *,
    project_name: str,
    model_id: str,
    model_path: str,
    model_index: dict[str, list[str]],
    source_index: dict[tuple[str, str], list[str]],
    edges: dict[tuple[str, str, str], _Edge],
    unresolved: dict[tuple[Any, ...], dict[str, Any]],
) -> None:
    def add_unresolved(kind: str, reason: str, target: str) -> None:
        entry = _unresolved_entry(model_id, model_path, use.line, kind, reason, target)
        key = (
            entry["model"],
            entry["path"],
            entry["line"],
            entry["kind"],
            entry["reason"],
            entry["target"],
        )
        unresolved.setdefault(key, entry)

    if use.kind == "ref":
        if len(use.args) == 1:
            package, model_name = None, use.args[0]
        else:
            package, model_name = use.args[0], use.args[1]
        if package is not None and package != project_name:
            add_unresolved("ref", "external_package", f"{package}.{model_name}")
            return
        candidates = model_index.get(model_name, [])
        if not candidates:
            add_unresolved("ref", "missing_model", model_name)
            return
        if len(candidates) > 1:
            add_unresolved("ref", "ambiguous_model", model_name)
            return
        edge = _Edge(
            from_id=model_id,
            to_id=candidates[0],
            kind="ref",
            target_kind="model",
            path=model_path,
            line=use.line,
        )
        edges.setdefault((model_id, candidates[0], "ref"), edge)
        return

    source_name, table_name = use.args
    label = f"{source_name}.{table_name}"
    candidates = source_index.get((source_name, table_name), [])
    if not candidates:
        add_unresolved("source", "missing_source", label)
        return
    if len(candidates) > 1:
        add_unresolved("source", "ambiguous_source", label)
        return
    edge = _Edge(
        from_id=model_id,
        to_id=candidates[0],
        kind="source",
        target_kind="source",
        path=model_path,
        line=use.line,
    )
    edges.setdefault((model_id, candidates[0], "source"), edge)


def _template_issues(
    issues: tuple[TemplateIssue, ...],
    *,
    model_id: str,
    path: str,
    unresolved: dict[tuple[Any, ...], dict[str, Any]],
) -> None:
    for issue in issues:
        entry = _unresolved_entry(
            model_id,
            path,
            issue.line,
            issue.kind,
            issue.reason,
            issue.target,
        )
        key = (
            entry["model"],
            entry["path"],
            entry["line"],
            entry["kind"],
            entry["reason"],
            entry["target"],
        )
        unresolved.setdefault(key, entry)


def _cycle_components(model_ids: list[str], edges: list[_Edge]) -> list[list[str]]:
    nodes = sorted(set(model_ids))
    adjacency: dict[str, set[str]] = {node: set() for node in nodes}
    for edge in edges:
        if (
            edge.target_kind == "model"
            and edge.from_id in adjacency
            and edge.to_id in adjacency
        ):
            adjacency[edge.from_id].add(edge.to_id)

    visited: set[str] = set()
    order: list[str] = []
    for node in nodes:
        if node in visited:
            continue
        visited.add(node)
        stack: list[tuple[str, Any]] = [(node, iter(sorted(adjacency[node])))]
        while stack:
            current, children = stack[-1]
            nxt = next(children, None)
            if nxt is None:
                order.append(current)
                stack.pop()
                continue
            if nxt not in visited:
                visited.add(nxt)
                stack.append((nxt, iter(sorted(adjacency[nxt]))))

    reverse: dict[str, list[str]] = {node: [] for node in nodes}
    for node in nodes:
        for nxt in adjacency[node]:
            reverse[nxt].append(node)
    assigned: set[str] = set()
    cycles: list[list[str]] = []
    for node in reversed(order):
        if node in assigned:
            continue
        assigned.add(node)
        component: list[str] = []
        stack = [node]
        while stack:
            current = stack.pop()
            component.append(current)
            for parent in sorted(reverse[current], reverse=True):
                if parent not in assigned:
                    assigned.add(parent)
                    stack.append(parent)
        component.sort()
        if len(component) > 1 or component[0] in adjacency[component[0]]:
            cycles.append(component)
    cycles.sort()
    return cycles


def _unresolved_finding(entry: dict[str, Any]) -> Finding:
    location = f"{entry['path']}:{entry['line']}"
    digest = hashlib.sha256(
        "|".join(
            [
                entry["model"],
                entry["kind"],
                entry["reason"],
                entry["target"],
            ]
        ).encode("utf-8")
    ).hexdigest()[:16]
    observed = _safe(f"{entry['kind']}:{entry['reason']} -> {entry['target']}", 300)
    return Finding(
        "low",
        "dbt_unresolved_reference",
        location,
        _safe(entry["detail"], 500),
        evidence=(
            Evidence(
                source="code",
                kind="parse",
                description=(
                    "a dbt relation could not be resolved statically; the "
                    "analysis stayed conservative instead of guessing"
                ),
                location=location,
                observed=observed,
                expected="a literal ref()/source() target declared in this project",
            ),
        ),
        stable_key=f"unresolved:{digest}",
        diagnostic=True,
    )


def _cycle_findings(cycles: list[list[str]], edges: list[_Edge]) -> list[Finding]:
    findings: list[Finding] = []
    for cycle in cycles:
        members = set(cycle)
        candidates = [
            edge
            for edge in edges
            if edge.target_kind == "model"
            and edge.from_id in members
            and edge.to_id in members
        ]
        candidates.sort(
            key=lambda edge: (edge.from_id, edge.path, edge.line, edge.to_id)
        )
        anchor = candidates[0]
        location = f"{anchor.path}:{anchor.line}"
        digest = hashlib.sha256("|".join(cycle).encode("utf-8")).hexdigest()[:16]
        path_text = " -> ".join([*cycle, cycle[0]])
        detail = _safe(
            f"dependency cycle among {len(cycle)} dbt model(s): {path_text}", 500
        )
        findings.append(
            Finding(
                "medium",
                "dbt_dependency_cycle",
                location,
                detail,
                evidence=(
                    Evidence(
                        source="code",
                        kind="pattern",
                        description="dbt model dependencies form a directed cycle",
                        location=location,
                        observed=_safe(path_text, 300),
                        expected="acyclic model dependencies",
                    ),
                ),
                stable_key=f"cycle:{digest}",
                diagnostic=True,
            )
        )
    return findings


def audit_dbt(
    project: str | Any,
    *,
    target: str | None = None,
    dialect: str = "ansi",
) -> DbtReport:
    """Audit a local dbt project offline and return findings plus its graph."""
    yaml_module = _dependencies()
    if dialect not in SUPPORTED_DIALECTS:
        raise DbtError(
            f"unsupported SQL dialect {dialect!r}; choose one of "
            f"{', '.join(SUPPORTED_DIALECTS)}"
        )
    target = _validate_target(target)
    discovered: DbtProject = discover_project(project, yaml_module)

    model_index: dict[str, list[str]] = defaultdict(list)
    for model in discovered.models:
        model_index[model.name].append(f"model.{discovered.name}.{model.name}")
    source_index: dict[tuple[str, str], list[str]] = defaultdict(list)
    sources_payload: list[dict[str, Any]] = []
    for source in discovered.sources:
        unique_id = f"source.{discovered.name}.{source.source}.{source.table}"
        source_index[(source.source, source.table)].append(unique_id)
        sources_payload.append(
            {
                "unique_id": unique_id,
                "source": source.source,
                "table": source.table,
                "path": source.path,
                "downstream": [],
            }
        )

    edges: dict[tuple[str, str, str], _Edge] = {}
    unresolved: dict[tuple[Any, ...], dict[str, Any]] = {}
    sql_findings: list[Finding] = []
    analyzed: dict[tuple[str, str], bool] = {}

    for model in discovered.models:
        model_id = f"model.{discovered.name}.{model.name}"
        template: RenderedTemplate = render_template(model.text, model.name)
        _template_issues(
            template.issues,
            model_id=model_id,
            path=model.path,
            unresolved=unresolved,
        )
        for use in template.references:
            _resolve_use(
                use,
                project_name=discovered.name,
                model_id=model_id,
                model_path=model.path,
                model_index=model_index,
                source_index=source_index,
                edges=edges,
                unresolved=unresolved,
            )
        if template.complete:
            analyzed[(model_id, model.path)] = True
            sql_findings.extend(
                scan_sql(
                    template.sql,
                    model.path,
                    dialect=dialect,
                    target=target,
                )
            )
        else:
            analyzed[(model_id, model.path)] = False

    edge_list = sorted(
        edges.values(),
        key=lambda edge: (
            edge.from_id,
            edge.to_id,
            edge.kind,
            edge.path,
            edge.line,
        ),
    )
    unresolved_list = sorted(
        unresolved.values(),
        key=lambda entry: (
            entry["model"],
            entry["path"],
            entry["line"],
            entry["kind"],
            entry["reason"],
            entry["target"],
        ),
    )
    cycles = _cycle_components(
        [f"model.{discovered.name}.{model.name}" for model in discovered.models],
        edge_list,
    )
    model_payloads: list[dict[str, Any]] = []
    for model in discovered.models:
        model_id = f"model.{discovered.name}.{model.name}"
        model_payloads.append(
            {
                "unique_id": model_id,
                "name": model.name,
                "path": model.path,
                "upstream": sorted(
                    {edge.to_id for edge in edge_list if edge.from_id == model_id}
                ),
                "downstream": sorted(
                    {edge.from_id for edge in edge_list if edge.to_id == model_id}
                ),
                "sql_analyzed": analyzed[(model_id, model.path)],
            }
        )
    model_payloads.sort(key=lambda item: (item["unique_id"], item["path"]))

    for source_payload in sources_payload:
        source_payload["downstream"] = sorted(
            {
                edge.from_id
                for edge in edge_list
                if edge.target_kind == "source"
                and edge.to_id == source_payload["unique_id"]
            }
        )
    sources_payload.sort(key=lambda item: (item["unique_id"], item["path"]))

    edges_payload = [
        {
            "from": edge.from_id,
            "to": edge.to_id,
            "kind": edge.kind,
            "target_kind": edge.target_kind,
            "path": edge.path,
            "line": edge.line,
        }
        for edge in edge_list
    ]
    connected = {
        item
        for edge in edge_list
        for item in (edge.from_id, edge.to_id)
        if item.startswith("model.")
    }
    isolated = sorted(
        {
            f"model.{discovered.name}.{model.name}"
            for model in discovered.models
            if f"model.{discovered.name}.{model.name}" not in connected
        }
    )

    unresolved_findings = [_unresolved_finding(entry) for entry in unresolved_list]
    cycle_findings = _cycle_findings(cycles, edge_list)
    all_findings = [*sql_findings, *unresolved_findings, *cycle_findings]
    unique_findings: dict[str, Finding] = {}
    for finding in all_findings:
        unique_findings.setdefault(finding.fingerprint, finding)

    payload = {
        "project": discovered.name,
        "dialect": dialect,
        "target": target,
        "models": model_payloads,
        "sources": sources_payload,
        "edges": edges_payload,
        "unresolved": unresolved_list,
        "cycles": cycles,
        "isolated": isolated,
    }
    return DbtReport(findings=tuple(unique_findings.values()), payload=payload)


__all__ = ["DbtError", "DbtReport", "DbtUnavailable", "audit_dbt"]
