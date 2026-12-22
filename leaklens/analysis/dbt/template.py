"""Static Jinja subset for dbt ``ref()`` and ``source()`` lineage.

Only literal references, ``this`` and metadata-only ``config(...)`` calls are
rendered. Everything else is reported as unresolved and the resulting SQL is
not scanned, because evaluating or guessing Jinja is out of scope.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass

MAX_LITERAL = 128
MAX_TARGET = 128
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LITERAL = re.compile(r"(?:'(?:[^'\\\r\n]|\\.)*'|\"(?:[^\"\\\r\n]|\\.)*\")")


@dataclass(frozen=True, slots=True)
class ReferenceUse:
    kind: str
    args: tuple[str, ...]
    line: int


@dataclass(frozen=True, slots=True)
class TemplateIssue:
    kind: str
    reason: str
    line: int
    target: str


@dataclass(frozen=True, slots=True)
class RenderedTemplate:
    sql: str
    references: tuple[ReferenceUse, ...]
    issues: tuple[TemplateIssue, ...]
    complete: bool


def _newlines(text: str) -> str:
    return "\n" * text.count("\n")


def _quoted(prefix: str, value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_")[:48] or "relation"
    return f'"{prefix}_{safe}_{digest}"'


def _parse_call(expression: str) -> tuple[str, str] | None:
    match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression)
    if match is None:
        return None
    name = match.group(1)
    index = match.end()
    depth = 1
    quote = ""
    escaped = False
    while index < len(expression):
        char = expression[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
        elif char in {"'", '"'}:
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                if expression[index + 1 :].strip():
                    return None
                return name, expression[match.end() : index]
        index += 1
    return None


def _split_args(text: str) -> list[str] | None:
    if not text.strip():
        return []
    parts: list[str] = []
    start = 0
    depth = 0
    quote = ""
    escaped = False
    for index, char in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
        elif char in {"'", '"'}:
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth < 0:
                return None
        elif char == "," and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    if quote or depth != 0:
        return None
    parts.append(text[start:].strip())
    return parts


def _has_top_level_equals(text: str) -> bool:
    quote = ""
    escaped = False
    depth = 0
    for char in text:
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
        elif char in {"'", '"'}:
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "=" and depth == 0:
            return True
    return False


def _literal(text: str) -> str | None:
    if len(text) > 512 or not _LITERAL.fullmatch(text):
        return None
    try:
        value = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return None
    if not isinstance(value, str) or not value or len(value) > MAX_LITERAL:
        return None
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        return None
    return value


def _literal_args(text: str) -> tuple[str, ...] | None:
    parts = _split_args(text)
    if parts is None:
        return None
    values: list[str] = []
    for part in parts:
        if _has_top_level_equals(part):
            return None
        value = _literal(part)
        if value is None:
            return None
        values.append(value)
    return tuple(values)


def _target_hint(expression: str) -> str:
    match = _NAME.match(expression)
    return match.group(0)[:MAX_TARGET] if match else "expression"


def _expression(
    expression: str,
    *,
    line: int,
    model_name: str,
    references: list[ReferenceUse],
    issues: list[TemplateIssue],
) -> str:
    if expression == "this":
        return _quoted("dbt_this", model_name)
    leading = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression)
    name = leading.group(1) if leading else None
    call = _parse_call(expression)
    if name == "config":
        if call is not None:
            return ""
        issues.append(TemplateIssue("macro", "unsupported_macro", line, "config"))
        return ""
    if name in {"ref", "source"}:
        if call is None:
            issues.append(TemplateIssue(name, "non_literal_reference", line, name))
            return ""
        args = _literal_args(call[1])
        valid = args is not None and (
            (name == "ref" and len(args) in {1, 2})
            or (name == "source" and len(args) == 2)
        )
        if not valid:
            issues.append(TemplateIssue(name, "non_literal_reference", line, name))
            return ""
        references.append(ReferenceUse(name, args, line))
        prefix = "dbt_ref" if name == "ref" else "dbt_source"
        return _quoted(prefix, ".".join(args))
    target = call[0] if call is not None else _target_hint(expression)
    if not target:
        target = "expression"
    issues.append(
        TemplateIssue("macro", "unsupported_macro", line, target[:MAX_TARGET])
    )
    return ""


def render_template(text: str, model_name: str) -> RenderedTemplate:
    """Extract literal references and render SQL placeholders line-for-line."""
    output: list[str] = []
    references: list[ReferenceUse] = []
    issues: list[TemplateIssue] = []
    position = 0
    complete = True
    delimiters = (
        ("{{", "}}", "expression"),
        ("{%", "%}", "statement"),
        ("{#", "#}", "comment"),
    )
    while position < len(text):
        found = [
            (start, opening, closing, label)
            for opening, closing, label in delimiters
            if (start := text.find(opening, position)) != -1
        ]
        if not found:
            output.append(text[position:])
            break
        start, opening, closing, label = min(found)
        output.append(text[position:start])
        line = text.count("\n", 0, start) + 1
        end = text.find(closing, start + len(opening))
        if end == -1:
            complete = False
            issues.append(TemplateIssue("template", "unclosed_jinja", line, label))
            break
        end += len(closing)
        tag = text[start:end]
        if label == "comment":
            output.append(_newlines(tag))
        elif label == "statement":
            complete = False
            issues.append(
                TemplateIssue(
                    "template", "unsupported_jinja_statement", line, "statement"
                )
            )
            output.append(_newlines(tag))
        else:
            inner = tag[len(opening) : -len(closing)].strip()
            if inner.startswith("-"):
                inner = inner[1:].strip()
            if inner.endswith("-"):
                inner = inner[:-1].strip()
            before_issue = len(issues)
            replacement = _expression(
                inner,
                line=line,
                model_name=model_name,
                references=references,
                issues=issues,
            )
            if len(issues) > before_issue:
                complete = False
            output.append(replacement + _newlines(tag))
        position = end
    return RenderedTemplate(
        sql="".join(output),
        references=tuple(references),
        issues=tuple(issues),
        complete=complete,
    )
