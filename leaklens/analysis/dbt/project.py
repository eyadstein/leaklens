"""Bounded, offline dbt project discovery.

Reads ``dbt_project.yml``, configured model directories, ``.sql`` models and
YAML source declarations. It never runs dbt, Jinja or SQL, never connects to a
database and never writes to the project directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...paths import PathOutsideRoot, resolve_within

MAX_PROJECT_BYTES = 1_000_000
MAX_FILE_BYTES = 1_000_000
MAX_TOTAL_BYTES = 10_000_000
MAX_ENTRIES = 20_000
MAX_FILES = 2_000
MAX_MODELS = 1_000
MAX_SOURCE_FILES = 1_000
MAX_DEPTH = 32
MAX_REL_PATH = 280
MAX_NAME = 128


class DbtError(ValueError):
    """The project structure or input cannot be audited safely."""


@dataclass(frozen=True, slots=True)
class ModelFile:
    name: str
    path: str
    text: str


@dataclass(frozen=True, slots=True)
class SourceTable:
    source: str
    table: str
    path: str


@dataclass(frozen=True, slots=True)
class DbtProject:
    name: str
    models: tuple[ModelFile, ...]
    sources: tuple[SourceTable, ...]


def _clean_name(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise DbtError(f"{what} must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise DbtError(f"{what} contains control characters")
    text = value.strip()
    if not text or len(text) > MAX_NAME:
        raise DbtError(
            f"{what} must be a non-empty name of at most {MAX_NAME} characters"
        )
    return text


def _read_text(path: Path, rel: str, limit: int) -> str:
    try:
        size = path.stat().st_size
    except OSError:
        raise DbtError(f"cannot read {rel}") from None
    if size > limit:
        raise DbtError(f"{rel} exceeds the {limit} byte size limit")
    try:
        with path.open("rb") as handle:
            data = handle.read(limit + 1)
    except OSError:
        raise DbtError(f"cannot read {rel}") from None
    if len(data) > limit:
        raise DbtError(f"{rel} exceeds the {limit} byte size limit")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise DbtError(f"{rel} is not valid UTF-8") from None


def _resolve_file(root: Path, rel: str) -> Path:
    try:
        resolved = resolve_within(root, rel)
    except PathOutsideRoot:
        raise DbtError(f"{rel} escapes the project root") from None
    return resolved


def _project_file(root: Path) -> Path:
    path = _resolve_file(root, "dbt_project.yml")
    if not path.is_file():
        raise DbtError("dbt_project.yml not found in the project directory")
    return path


def _model_paths(root: Path, data: dict[str, Any]) -> tuple[str, tuple[Path, ...]]:
    name = _clean_name(data.get("name"), "dbt_project.yml project name")
    raw_paths = data.get("model-paths", ["models"])
    if not isinstance(raw_paths, list) or not raw_paths:
        raise DbtError("dbt_project.yml model-paths must be a non-empty list")
    directories: list[Path] = []
    seen: set[str] = set()
    for raw in raw_paths:
        if not isinstance(raw, str) or not raw.strip():
            raise DbtError(
                "dbt_project.yml model-paths entries must be non-empty strings"
            )
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
            raise DbtError("dbt_project.yml model-paths contain control characters")
        try:
            directory = resolve_within(root, raw)
        except PathOutsideRoot:
            raise DbtError(
                f"model-paths entry {raw!r} is outside the project root"
            ) from None
        if not directory.is_dir():
            raise DbtError(f"model-paths entry {raw!r} is not an existing directory")
        key = os.path.normcase(str(directory))
        if key not in seen:
            seen.add(key)
            directories.append(directory)
    return name, tuple(directories)


def _walk_model_files(
    root: Path, directories: tuple[Path, ...]
) -> list[tuple[str, Path]]:
    found: dict[str, Path] = {}
    entries_seen = 0
    stack = [(directory, 0) for directory in reversed(directories)]
    visited: set[str] = set()
    while stack:
        current, depth = stack.pop()
        key = os.path.normcase(str(current))
        if key in visited:
            continue
        visited.add(key)
        if depth > MAX_DEPTH:
            raise DbtError(f"dbt model directory exceeds {MAX_DEPTH} levels")
        try:
            with os.scandir(current) as scan:
                entries = []
                for entry in scan:
                    entries_seen += 1
                    if entries_seen > MAX_ENTRIES:
                        raise DbtError(
                            f"dbt project exceeds the {MAX_ENTRIES} entry walk limit"
                        )
                    entries.append(entry)
        except OSError:
            raise DbtError("cannot read a dbt model directory") from None
        entries.sort(key=lambda item: item.name)
        child_dirs: list[tuple[Path, int]] = []
        for entry in entries:
            try:
                is_link = entry.is_symlink()
                is_junction = bool(getattr(entry, "is_junction", lambda: False)())
                real_dir = entry.is_dir(follow_symlinks=False)
                linked_dir = (is_link or is_junction) and entry.is_dir(
                    follow_symlinks=True
                )
            except OSError:
                raise DbtError(f"cannot inspect {entry.name}") from None
            rel_path = (current.relative_to(root) / entry.name).as_posix()
            if rel_path == ".":
                rel_path = entry.name
            if len(rel_path) > MAX_REL_PATH:
                raise DbtError("dbt project path exceeds the safe length limit")
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in rel_path):
                raise DbtError("dbt project path contains control characters")
            if real_dir or linked_dir:
                if is_link or is_junction:
                    # A directory symlink/junction is skipped, never followed.
                    continue
                try:
                    contained = resolve_within(root, rel_path)
                except PathOutsideRoot:
                    continue
                child_dirs.append((contained, depth + 1))
                continue
            suffix = Path(entry.name).suffix.lower()
            if suffix not in {".sql", ".yml", ".yaml"}:
                continue
            if is_link or is_junction:
                path = _resolve_file(root, rel_path)
                if not path.is_file():
                    raise DbtError(f"{rel_path} does not resolve to a readable file")
            else:
                try:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                except OSError:
                    raise DbtError(f"cannot inspect {rel_path}") from None
                path = Path(entry.path)
            if rel_path in found and found[rel_path] != path:
                raise DbtError(f"duplicate dbt file path: {rel_path}")
            found[rel_path] = path
            if len(found) > MAX_FILES:
                raise DbtError(f"dbt project exceeds the {MAX_FILES} file limit")
        for child, child_depth in reversed(child_dirs):
            stack.append((child, child_depth))
    return sorted(found.items())


def _parse_sources(rel: str, data: Any) -> list[SourceTable]:
    if data is None:
        return []
    if not isinstance(data, dict):
        raise DbtError(f"{rel} must contain a YAML mapping")
    if "sources" not in data:
        return []
    raw_sources = data["sources"]
    if not isinstance(raw_sources, list):
        raise DbtError(f"{rel} sources must be a list")
    found: list[SourceTable] = []
    for raw_source in raw_sources:
        if not isinstance(raw_source, dict):
            raise DbtError(f"{rel} each source must be a mapping")
        source_name = _clean_name(raw_source.get("name"), f"{rel} source name")
        raw_tables = raw_source.get("tables", [])
        if not isinstance(raw_tables, list):
            raise DbtError(f"{rel} source tables must be a list")
        for raw_table in raw_tables:
            if not isinstance(raw_table, dict):
                raise DbtError(f"{rel} each source table must be a mapping")
            table_name = _clean_name(raw_table.get("name"), f"{rel} source table name")
            found.append(SourceTable(source=source_name, table=table_name, path=rel))
    return found


def discover_project(project: str | Path, yaml_module: Any) -> DbtProject:
    """Read a dbt project from ``project`` within fixed safety bounds."""
    try:
        candidate = Path(project)
        if not candidate.exists():
            raise DbtError("dbt project directory not found (expected dbt_project.yml)")
        root = candidate.resolve(strict=True)
    except DbtError:
        raise
    except (OSError, ValueError):
        raise DbtError("dbt project directory is not readable") from None
    if not root.is_dir():
        raise DbtError("dbt project path is not a directory (expected dbt_project.yml)")

    project_path = _project_file(root)
    project_text = _read_text(project_path, "dbt_project.yml", MAX_PROJECT_BYTES)
    try:
        project_data = yaml_module.safe_load(project_text)
    except (yaml_module.YAMLError, ValueError):
        raise DbtError("dbt_project.yml is not valid YAML") from None
    if not isinstance(project_data, dict):
        raise DbtError("dbt_project.yml must contain a YAML mapping")
    name, directories = _model_paths(root, project_data)

    files = _walk_model_files(root, directories)
    models: list[ModelFile] = []
    sources: list[SourceTable] = []
    total_bytes = len(project_text)
    source_files = 0
    for rel, path in files:
        suffix = path.suffix.lower()
        rel_suffix = Path(rel).suffix.lower()
        if suffix not in {".sql", ".yml", ".yaml"}:
            suffix = rel_suffix
        if suffix == ".sql":
            if len(models) >= MAX_MODELS:
                raise DbtError(f"dbt project exceeds the {MAX_MODELS} model limit")
            text = _read_text(path, rel, MAX_FILE_BYTES)
            total_bytes += len(text)
            if total_bytes > MAX_TOTAL_BYTES:
                raise DbtError(
                    f"dbt project exceeds the {MAX_TOTAL_BYTES} byte total read limit"
                )
            model_name = _clean_name(Path(rel).stem, f"{rel} model name")
            models.append(ModelFile(name=model_name, path=rel, text=text))
            continue
        if len(sources) >= MAX_SOURCE_FILES:
            raise DbtError(
                f"dbt project exceeds the {MAX_SOURCE_FILES} source table limit"
            )
        source_files += 1
        if source_files > MAX_SOURCE_FILES:
            raise DbtError(
                f"dbt project exceeds the {MAX_SOURCE_FILES} YAML file limit"
            )
        text = _read_text(path, rel, MAX_FILE_BYTES)
        total_bytes += len(text)
        if total_bytes > MAX_TOTAL_BYTES:
            raise DbtError(
                f"dbt project exceeds the {MAX_TOTAL_BYTES} byte total read limit"
            )
        try:
            data = yaml_module.safe_load(text)
        except (yaml_module.YAMLError, ValueError):
            raise DbtError(f"{rel} is not valid YAML") from None
        sources.extend(_parse_sources(rel, data))
        if len(sources) > MAX_SOURCE_FILES:
            raise DbtError(
                f"dbt project exceeds the {MAX_SOURCE_FILES} source table limit"
            )
    models.sort(key=lambda item: (item.name, item.path))
    sources.sort(key=lambda item: (item.source, item.table, item.path))
    return DbtProject(name=name, models=tuple(models), sources=tuple(sources))
