from __future__ import annotations

import ast
import hashlib
import json
import re
import threading
import warnings
from collections import OrderedDict
from pathlib import Path

from .leakage import Finding
from .paths import contained
from .source import (
    BENIGN,
    FEATURE_SELECTION,
    FUNCS,
    HINTS,
    RESAMPLE,
    SKIP,
    TARGET_ENCODERS,
    UNSURE,
    WRAPPERS,
    _all_names,
    _finding_keys,
    _name,
    _node_index,
    _sev,
    _tnames,
)

FIT = {"fit", "fit_transform", "fit_resample"}
# Column names that are target-like even when the split passes a renamed label.
_TARGET_LIKE_COLUMNS = {"target", "targets", "label", "labels", "outcome"}
# Splitters whose folds are random only when shuffle=True (fold order is deterministic without it).
SHUFFLED_SPLITS = {"KFold", "StratifiedKFold", "StratifiedGroupKFold"}
# Repeated splitters always shuffle, so a missing random_state always makes them non-reproducible.
ALWAYS_SHUFFLED = {
    "RepeatedKFold",
    "RepeatedStratifiedKFold",
    "ShuffleSplit",
    "StratifiedShuffleSplit",
    "GroupShuffleSplit",
}
EVAL = re.compile(r"(^|[_\W])(test|val|valid|validation|eval)([_\W]|$)", re.IGNORECASE)
# Evidence that the file trains or scores a classifier. Only then is the
# stratification advice about class balance rather than a claim the file does
# not support; `*Classifier` covers the sklearn naming convention.
CLASSIFICATION_ESTIMATORS = {"LogisticRegression", "SVC"}
CLASSIFICATION_METRICS = {
    "accuracy_score",
    "f1_score",
    "precision_score",
    "recall_score",
    "roc_auc_score",
    "confusion_matrix",
    "classification_report",
    "log_loss",
}
# Process-local parsed-source cache. Keyed by exact content, so edits and file
# replacements miss; no mtime/size heuristic can return a stale tree. Bounded by
# entry count and total source characters.
_PARSE_CACHE_MAX_ENTRIES = 128
_PARSE_CACHE_MAX_CHARS = 2_000_000
_PARSE_CACHE_MAX_SOURCE = 1_000_000
_parse_cache: OrderedDict[
    str, tuple[ast.AST, dict[int, str], tuple[ast.AST, ...], int]
] = OrderedDict()
_parse_cache_chars = 0
_parse_lock = threading.Lock()


def _step(expr, aliases: dict[str, str] | None = None) -> str:
    """Class that learns behind an expression, through import aliases and pipeline builders."""
    if not isinstance(expr, ast.Call):
        return ""
    aliases = aliases or {}
    names = [_name(expr)]
    if names[0] in WRAPPERS:
        for a in expr.args:
            names += [_name(x) for x in ast.walk(a) if isinstance(x, ast.Call)]
    for n in names:
        real = aliases.get(n, n)
        if any(h in real for h in HINTS):
            return real
    return aliases.get(names[0], names[0])


def _strings(expr) -> set:
    return {
        s.value
        for s in ast.walk(expr)
        if isinstance(s, ast.Constant) and isinstance(s.value, str)
    }


def _selected_names(expr) -> set:
    """Names read as columns/values, ignoring group keys and method names."""
    out: set = set()
    for node in ast.walk(expr):
        if isinstance(node, ast.Subscript):
            out |= _strings(node.slice)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
        elif isinstance(node, ast.Name):
            out.add(node.id)
    return out


def _names(expr) -> set:
    """Names in an expression, or none if it indexes (X[idx] is usually a partition, not the full data)."""
    if any(isinstance(n, ast.Subscript) for n in ast.walk(expr)):
        return set()
    return _all_names(expr)


def _is_column_selection_or_full_slice(node: ast.Subscript) -> bool:
    """True if subscript selects columns or full rows rather than partitioning rows."""
    sl = node.slice
    if isinstance(sl, ast.Tuple) and len(sl.elts) >= 1:
        first_dim = sl.elts[0]
        if (
            isinstance(first_dim, ast.Slice)
            and first_dim.lower is None
            and first_dim.upper is None
        ):
            return True
    if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
        return True
    return (
        isinstance(sl, (ast.List, ast.Set, ast.Tuple))
        and bool(sl.elts)
        and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str) for e in sl.elts
        )
    )


def _derives_from_full(expr, full_set: set) -> bool:
    """True if expression derives from full dataset without row-level partitioning."""
    if not full_set:
        return False
    if _names(expr) & full_set:
        return True
    for n in ast.walk(expr):
        if isinstance(n, ast.Subscript):
            base_names = _all_names(n.value)
            if (base_names & full_set) and _is_column_selection_or_full_slice(n):
                return True
    return False


def _frame_preserving_expr(expr) -> bool:
    """True when the expression keeps every row of its base frame.

    ``df.copy()``/``df.rename(...)`` and column selections keep the row set a
    split divided, so a statistic over them still sees held-out labels.
    ``df.sample()``/``df.head()``/``df.iloc[:n]`` and ``df.dropna()`` filter
    rows, so their provenance is ambiguous and they are deliberately excluded.
    """
    if isinstance(expr, ast.Name):
        return True
    if isinstance(expr, ast.Subscript):
        return _is_column_selection_or_full_slice(expr)
    if not (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)):
        return False
    method = expr.func.attr
    if method in {"copy", "rename", "astype", "reset_index", "assign"}:
        return True
    if method == "drop":
        return any(
            kw.arg == "columns"
            or (
                kw.arg == "axis"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value in (1, "columns")
            )
            for kw in expr.keywords
        )
    return False


def _unrelated_to_split(names: set, full: set, bound: set) -> bool:
    """True when every receiver is a locally bound frame no split divides.

    A statistic computed on such a frame cannot leak into held-out rows, so the
    pre-split rules skip it. Receivers that are not bound in this file (module
    globals, function parameters) are still reported: their provenance is not
    visible here, and silencing them would lose genuine detections.
    """
    return bool(names) and not (names & full) and names <= bound


def _parse_source(
    src: str,
) -> tuple[
    ast.AST | None, dict[int, str] | None, tuple[ast.AST, ...] | None, str | None
]:
    """Parse and index one source once; repeated scans reuse the bounded cache."""
    global _parse_cache_chars
    key = hashlib.sha256(src.encode("utf-8")).hexdigest()
    with _parse_lock:
        cached = _parse_cache.get(key)
        if cached is not None:
            _parse_cache.move_to_end(key)
            return cached[0], cached[1], cached[2], None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(src)
    except SyntaxError as exc:
        return None, None, None, str(exc)
    nodes = tuple(ast.walk(tree))
    keys = _finding_keys(tree, nodes)
    if len(src) <= _PARSE_CACHE_MAX_SOURCE:
        with _parse_lock:
            previous = _parse_cache.pop(key, None)
            if previous is not None:
                _parse_cache_chars -= previous[3]
            _parse_cache[key] = (tree, keys, nodes, len(src))
            _parse_cache_chars += len(src)
            while _parse_cache and (
                len(_parse_cache) > _PARSE_CACHE_MAX_ENTRIES
                or _parse_cache_chars > _PARSE_CACHE_MAX_CHARS
            ):
                _, (_, _, _, size) = _parse_cache.popitem(last=False)
                _parse_cache_chars -= size
    return tree, keys, nodes, None


def _is_tts(v) -> bool:
    return isinstance(v, ast.Call) and _name(v) == "train_test_split"


def _kw_true(c, name: str) -> bool:
    """Whether a keyword argument is the literal True."""
    return any(
        kw.arg == name and isinstance(kw.value, ast.Constant) and kw.value.value is True
        for kw in c.keywords
    )


def _has_seed(c) -> bool:
    """random_state passed, or a **kwargs expansion that might carry it (assume it does)."""
    return any(kw.arg == "random_state" or kw.arg is None for kw in c.keywords)


def _has_stratify(c) -> bool:
    """stratify passed, or a **kwargs expansion that might carry it (assume it does)."""
    return any(kw.arg == "stratify" or kw.arg is None for kw in c.keywords)


def _kw_false(c, name: str) -> bool:
    """Whether a keyword argument is the literal False."""
    return any(
        kw.arg == name
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is False
        for kw in c.keywords
    )


# Helper names whose local implementations may prove a global torch seed.
GLOBAL_SEEDERS = {"seed_everything", "set_seed"}


def _root_name(expr) -> str:
    while isinstance(expr, ast.Attribute):
        expr = expr.value
    return expr.id if isinstance(expr, ast.Name) else ""


def _execution_contexts(tree):
    """Map calls/assignments to (scope, control-path) frames from module inward.

    A seed or generator assignment only applies to a later call when both sit on
    the same path (same function scope and same enclosing branches), so a seed in
    an unrelated function, another branch or after the split is not assumed to
    make the split reproducible.
    """
    contexts: dict[int, tuple] = {}

    def branch(frames, key):
        scope, path = frames[-1]
        return (*frames[:-1], (scope, (*path, key)))

    def visit(node, frames):
        contexts[id(node)] = frames
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                visit(dec, frames)
            args = node.args
            defaults = list(args.defaults) + [
                d for d in args.kw_defaults if d is not None
            ]
            for default in defaults:
                visit(default, frames)
            annotations = [
                arg.annotation
                for arg in (
                    *args.posonlyargs,
                    *args.args,
                    *args.kwonlyargs,
                    args.vararg,
                    args.kwarg,
                )
                if arg is not None and arg.annotation is not None
            ]
            if node.returns is not None:
                annotations.append(node.returns)
            for annotation in annotations:
                visit(annotation, frames)
            inner = (*frames, (node, ()))
            for stmt in node.body:
                visit(stmt, inner)
            return
        if isinstance(node, ast.Lambda):
            args = node.args
            defaults = list(args.defaults) + [
                d for d in args.kw_defaults if d is not None
            ]
            for default in defaults:
                visit(default, frames)
            visit(node.body, (*frames, (node, ())))
            return
        if isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                visit(dec, frames)
            for base in node.bases:
                visit(base, frames)
            for kw in node.keywords:
                visit(kw.value, frames)
            for stmt in node.body:
                visit(stmt, frames)
            return
        if isinstance(node, ast.If):
            visit(node.test, frames)
            for stmt in node.body:
                visit(stmt, branch(frames, (id(node), "body")))
            for stmt in node.orelse:
                visit(stmt, branch(frames, (id(node), "orelse")))
            return
        if isinstance(node, ast.IfExp):
            visit(node.test, frames)
            visit(node.body, branch(frames, (id(node), "body")))
            visit(node.orelse, branch(frames, (id(node), "orelse")))
            return
        if isinstance(node, ast.BoolOp):
            # Later operands only evaluate when earlier ones short-circuit.
            visit(node.values[0], frames)
            for i, value in enumerate(node.values[1:], 1):
                visit(value, branch(frames, (id(node), "short", i)))
            return
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            if isinstance(node, ast.While):
                visit(node.test, frames)
            else:
                visit(node.target, frames)
                visit(node.iter, frames)
            for stmt in node.body:
                visit(stmt, branch(frames, (id(node), "body")))
            for stmt in node.orelse:
                visit(stmt, branch(frames, (id(node), "orelse")))
            return
        if isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            for stmt in node.body:
                visit(stmt, branch(frames, (id(node), "try")))
            for i, handler in enumerate(node.handlers):
                hbranch = branch(frames, (id(node), "handler", i))
                contexts[id(handler)] = hbranch
                if handler.type is not None:
                    visit(handler.type, hbranch)
                for stmt in handler.body:
                    visit(stmt, hbranch)
            for stmt in node.orelse:
                visit(stmt, branch(frames, (id(node), "else")))
            for stmt in node.finalbody:
                visit(stmt, branch(frames, (id(node), "finally")))
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                visit(item.context_expr, frames)
                if item.optional_vars is not None:
                    visit(item.optional_vars, frames)
            for stmt in node.body:
                visit(stmt, branch(frames, (id(node), "body")))
            return
        if isinstance(node, ast.Match):
            visit(node.subject, frames)
            for i, case in enumerate(node.cases):
                cbranch = branch(frames, (id(node), "case", i))
                if case.guard is not None:
                    visit(case.guard, cbranch)
                for stmt in case.body:
                    visit(stmt, cbranch)
            return
        if isinstance(
            node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
        ):
            visit(node.generators[0].iter, frames)
            cbranch = branch(frames, (id(node), "comp"))
            for i, gen in enumerate(node.generators):
                if i:
                    visit(gen.iter, cbranch)
                visit(gen.target, cbranch)
                for cond in gen.ifs:
                    visit(cond, cbranch)
            if isinstance(node, ast.DictComp):
                visit(node.key, cbranch)
                visit(node.value, cbranch)
            else:
                visit(node.elt, cbranch)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, frames)

    visit(tree, ((None, ()),))
    return contexts


def _pos(node):
    return (node.lineno, node.col_offset)


def _precedes(definition, use, contexts, d_frames=None) -> bool:
    """True when ``definition`` is guaranteed to run before ``use`` on the same path."""
    if d_frames is None:
        d_frames = contexts.get(id(definition))
    u_frames = contexts.get(id(use))
    if not d_frames or not u_frames or len(d_frames) > len(u_frames):
        return False
    for i, (d_scope, d_path) in enumerate(d_frames):
        u_scope, u_path = u_frames[i]
        if d_scope is not u_scope or u_path[: len(d_path)] != d_path:
            return False
    if len(d_frames) == len(u_frames):
        return _pos(definition) < _pos(use)
    child_scope = u_frames[len(d_frames)][0]
    return _pos(definition) < _pos(child_scope)


def _may_precede(definition, use, contexts, d_frames=None) -> bool:
    """True when ``definition`` could run before ``use`` on some execution path."""
    if d_frames is None:
        d_frames = contexts.get(id(definition))
    u_frames = contexts.get(id(use))
    if not d_frames or not u_frames or len(d_frames) > len(u_frames):
        return False
    for i, (d_scope, d_path) in enumerate(d_frames):
        u_scope, u_path = u_frames[i]
        if d_scope is not u_scope:
            return False
        if i < len(d_frames) - 1 and u_path[: len(d_path)] != d_path:
            return False
    if len(d_frames) < len(u_frames):
        d_path = d_frames[-1][1]
        if u_frames[len(d_frames) - 1][1][: len(d_path)] != d_path:
            return False
        return _pos(definition) < _pos(u_frames[len(d_frames)][0])
    d_path = d_frames[-1][1]
    u_path = u_frames[-1][1]
    if d_path == u_path:
        return _pos(definition) < _pos(use)
    if u_path[: len(d_path)] == d_path or d_path[: len(u_path)] == u_path:
        return _pos(definition) < _pos(use)
    for d_key, u_key in zip(d_path, u_path):
        if d_key != u_key:
            # Different branches of the same control structure cannot both run.
            if d_key[0] == u_key[0]:
                return False
            break
    return _pos(definition) < _pos(use)


def _branch_frames(frames, key):
    scope, path = frames[-1]
    return (*frames[:-1], (scope, (*path, key)))


def _arg_names(args):
    return [
        arg.arg
        for arg in (
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            args.vararg,
            args.kwarg,
        )
        if arg is not None
    ]


def _bindings(nodes, contexts):
    """Value assignments and non-value bindings (params, loop targets, imports)."""
    assigns: dict[str, list[tuple]] = {}
    shadows: dict[str, list[tuple]] = {}

    def add_shadow(name, node, frames):
        if frames is not None:
            shadows.setdefault(name, []).append((node, frames))

    for node in nodes:
        frames = contexts.get(id(node))
        if frames is None:
            continue
        if isinstance(node, ast.Assign):
            for target in node.targets:
                for name in _tnames(target):
                    assigns.setdefault(name, []).append((node, node.value, frames))
        elif (isinstance(node, ast.AnnAssign) and node.value is not None) or isinstance(
            node, ast.NamedExpr
        ):
            for name in _tnames(node.target):
                assigns.setdefault(name, []).append((node, node.value, frames))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add_shadow(node.name, node, frames)
            inner = (*frames, (node, ()))
            for name in _arg_names(node.args):
                add_shadow(name, node, inner)
        elif isinstance(node, ast.Lambda):
            inner = (*frames, (node, ()))
            for name in _arg_names(node.args):
                add_shadow(name, node, inner)
        elif isinstance(node, ast.ClassDef):
            add_shadow(node.name, node, frames)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            body = _branch_frames(frames, (id(node), "body"))
            for name in _tnames(node.target):
                add_shadow(name, node, body)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            body = _branch_frames(frames, (id(node), "body"))
            for item in node.items:
                if item.optional_vars is not None:
                    for name in _tnames(item.optional_vars):
                        add_shadow(name, node, body)
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                add_shadow(node.name, node, frames)
        elif isinstance(
            node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
        ):
            for gen in node.generators:
                target_frames = contexts.get(id(gen.target))
                for name in _tnames(gen.target):
                    add_shadow(name, gen.target, target_frames)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for al in node.names:
                if al.name == "*":
                    continue
                if isinstance(node, ast.Import):
                    name = al.asname or al.name.split(".")[0]
                else:
                    name = al.asname or al.name
                add_shadow(name, node, frames)
    return assigns, shadows


def _seeds_torch_globally(
    c,
    torch_root_aliases,
    manual_seed_aliases,
    torch_star,
) -> bool:
    """A direct torch global RNG seed call, not a helper or local generator."""
    f = c.func
    if isinstance(f, ast.Name):
        if f.id in manual_seed_aliases:
            return True
        return torch_star and f.id == "manual_seed"
    if isinstance(f, ast.Attribute) and f.attr == "manual_seed":
        if isinstance(f.value, ast.Name):
            return f.value.id in torch_root_aliases
        if isinstance(f.value, ast.Attribute) and f.value.attr in {
            "random",
            "default_generator",
        }:
            return _root_name(f.value) in torch_root_aliases
    return False


def _contains_exit(stmt) -> bool:
    """Whether a top-level statement can return or raise before later statements."""
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return False
    return any(isinstance(node, (ast.Return, ast.Raise)) for node in ast.walk(stmt))


def _helper_seeds_torch(
    fn,
    contexts,
    torch_root_aliases,
    manual_seed_aliases,
    torch_star,
) -> bool:
    """A local sync helper with an unconditional direct torch global seed call."""
    if not isinstance(fn, ast.FunctionDef):
        return False
    for index, stmt in enumerate(fn.body):
        if any(_contains_exit(prev) for prev in fn.body[:index]):
            break
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Call):
                continue
            frames = contexts.get(id(node))
            if not frames:
                continue
            scope, path = frames[-1]
            if scope is not fn or path:
                continue
            if _seeds_torch_globally(
                node, torch_root_aliases, manual_seed_aliases, torch_star
            ):
                return True
    return False


def _helper_call_seeds_torch(
    c,
    name,
    contexts,
    assigns,
    shadows,
    helper_defs,
    verified_helper_ids,
) -> bool:
    """Whether ``name(...)`` resolves to a statically verified local helper."""
    u_frames = contexts.get(id(c))
    if not u_frames:
        return False

    def in_scope(frames, i):
        return (
            len(frames) - 1 == i
            and all(frames[j][0] is u_frames[j][0] for j in range(i))
            and frames[i][0] is u_frames[i][0]
        )

    for i in range(len(u_frames) - 1, -1, -1):
        if any(
            not (isinstance(node, ast.FunctionDef) and node.name == name)
            and in_scope(frames, i)
            and _may_precede(node, c, contexts, frames)
            for node, frames in shadows.get(name, ())
        ):
            return False
        if any(
            in_scope(frames, i) and _may_precede(node, c, contexts, frames)
            for node, _, frames in assigns.get(name, ())
        ):
            return False
        defs = [
            (fn, frames)
            for fn, frames in helper_defs.get(name, ())
            if in_scope(frames, i)
        ]
        if defs:
            preceding = [
                (fn, frames)
                for fn, frames in defs
                if _may_precede(fn, c, contexts, frames)
            ]
            if not preceding:
                return False
            if not all(id(fn) in verified_helper_ids for fn, _ in preceding):
                return False
            return any(_precedes(fn, c, contexts) for fn, _ in preceding)
    return False


def _random_split_call(
    c, torch_aliases, random_split_aliases, foreign_random_splits, torch_star
):
    """random_split imported from torch, or called on a torch module alias."""
    f = c.func
    if isinstance(f, ast.Name):
        if f.id in foreign_random_splits:
            return False
        if f.id in random_split_aliases:
            return True
        return torch_star and f.id == "random_split"
    return (
        isinstance(f, ast.Attribute)
        and f.attr == "random_split"
        and _root_name(f.value) in torch_aliases
    )


def _explicit_generator(c: ast.Call):
    """The explicit generator argument, or None when absent/uncertain via *args."""
    for kw in c.keywords:
        if kw.arg == "generator":
            return kw.value
    if len(c.args) >= 3 and not any(isinstance(arg, ast.Starred) for arg in c.args[:3]):
        return c.args[2]
    return None


def _is_generator_expr(
    expr,
    use_node,
    contexts,
    assigns,
    shadows,
    torch_root_aliases,
    generator_aliases,
) -> bool:
    """True only for a recognisable torch.Generator expression or assignment."""
    if isinstance(expr, ast.NamedExpr):
        return _is_generator_expr(
            expr.value,
            use_node,
            contexts,
            assigns,
            shadows,
            torch_root_aliases,
            generator_aliases,
        )
    if isinstance(expr, ast.Name):
        u_frames = contexts.get(id(use_node))
        if not u_frames:
            return False

        def in_scope(frames, i):
            return (
                len(frames) - 1 == i
                and all(frames[j][0] is u_frames[j][0] for j in range(i))
                and frames[i][0] is u_frames[i][0]
            )

        for i in range(len(u_frames) - 1, -1, -1):
            if any(
                in_scope(frames, i) and _may_precede(node, use_node, contexts, frames)
                for node, frames in shadows.get(expr.id, ())
            ):
                return False
            candidates = [
                (node, value, frames)
                for node, value, frames in assigns.get(expr.id, ())
                if in_scope(frames, i)
                and _may_precede(node, use_node, contexts, frames)
            ]
            if not candidates:
                continue
            guaranteed = [
                (node, value)
                for node, value, frames in candidates
                if _precedes(node, use_node, contexts, frames)
            ]
            if not guaranteed:
                return False
            last = max(guaranteed, key=lambda item: _pos(item[0]))
            overrides = [
                (node, value)
                for node, value, frames in candidates
                if node is not last[0]
                and _pos(node) > _pos(last[0])
                and not _precedes(node, use_node, contexts, frames)
            ]
            return all(
                _is_generator_expr(
                    value,
                    node,
                    contexts,
                    assigns,
                    shadows,
                    torch_root_aliases,
                    generator_aliases,
                )
                for node, value in [last, *overrides]
            )
        return False
    if isinstance(expr, ast.IfExp):
        return _is_generator_expr(
            expr.body,
            use_node,
            contexts,
            assigns,
            shadows,
            torch_root_aliases,
            generator_aliases,
        ) and _is_generator_expr(
            expr.orelse,
            use_node,
            contexts,
            assigns,
            shadows,
            torch_root_aliases,
            generator_aliases,
        )
    if isinstance(expr, ast.Call):
        f = expr.func
        if isinstance(f, ast.Name) and f.id in generator_aliases:
            return True
        if isinstance(f, ast.Attribute):
            if f.attr == "Generator" and _root_name(f.value) in torch_root_aliases:
                return True
            if f.attr == "manual_seed" and _is_generator_expr(
                f.value,
                use_node,
                contexts,
                assigns,
                shadows,
                torch_root_aliases,
                generator_aliases,
            ):
                return True
    return False


def _random_split_unseeded(
    c: ast.Call,
    contexts,
    assigns,
    shadows,
    torch_root_aliases,
    generator_aliases,
) -> bool:
    """random_split(dataset, lengths) with no recognisable generator.

    generator is the third positional parameter. An explicit keyword or safe
    positional generator counts only when it resolves to a torch.Generator();
    literal None, unknown variables and *args/**kwargs expansions do not count
    as seeded, to avoid silently suppressing genuine findings.
    """
    gen = _explicit_generator(c)
    if gen is None:
        return True
    return not _is_generator_expr(
        gen,
        c,
        contexts,
        assigns,
        shadows,
        torch_root_aliases,
        generator_aliases,
    )


def scan_source(src: str, label: str = "<src>", cells=None) -> list[Finding]:
    from .cvcheck import scan_cv
    from .flow import merge, scan_flow

    tree, keys, nodes, error = _parse_source(src)
    if tree is None or keys is None or nodes is None:
        return [Finding("low", "parse_error", label, error or "invalid syntax")]
    index = _node_index(nodes)
    return merge(
        _scan_core(src, label, cells, tree=tree, keys=keys, nodes=nodes, index=index),
        scan_flow(src, label, cells, tree=tree, keys=keys, nodes=nodes, index=index)
        + scan_cv(src, label, cells, tree=tree, keys=keys, nodes=nodes, index=index),
    )


def _scan_core(
    src: str,
    label: str = "<src>",
    cells=None,
    *,
    tree: ast.AST | None = None,
    keys: dict[int, str] | None = None,
    nodes: tuple[ast.AST, ...] | None = None,
    index: dict[type, list[ast.AST]] | None = None,
) -> list[Finding]:
    if tree is None or keys is None:
        tree, keys, nodes, error = _parse_source(src)
        if tree is None or keys is None:
            return [Finding("low", "parse_error", label, error or "invalid syntax")]
    if nodes is None:
        nodes = tuple(ast.walk(tree))
    if index is None:
        index = _node_index(nodes)
    ctor, calls, funcs, assigns = {}, [], set(), []
    # Estimators imported under a local name (`from ... import KBinsDiscretizer as KBD`).
    # Matching a class on its local name only hides it from the hint lists (issue #333).
    sk_aliases: dict[str, str] = {}
    for n in index.get(ast.ImportFrom, ()):
        if (n.module or "").startswith("sklearn"):
            for al in n.names:
                if al.asname:
                    sk_aliases[al.asname] = al.name

    pandas_aliases, get_dummies_aliases = set(), set()
    torch_aliases, random_split_aliases, manual_seed_aliases = set(), set(), set()
    torch_root_aliases = set()
    generator_aliases = set()
    foreign_random_splits: set[str] = set()
    module_aliases = set()
    imports_torch = False
    torch_star = False

    for n in index.get(ast.Assign, ()):
        assigns.append(n)
        if isinstance(n.value, ast.Call):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    ctor[t.id] = _step(n.value, sk_aliases)
    calls = list(index.get(ast.Call, ()))
    for n in index.get(ast.ImportFrom, ()):
        if (n.module or "").startswith("sklearn.preprocessing"):
            for al in n.names:
                if al.name in FUNCS:
                    funcs.add(al.asname or al.name)
        elif n.module == "pandas":
            for al in n.names:
                if al.name == "get_dummies":
                    get_dummies_aliases.add(al.asname or al.name)
        elif (n.module or "").split(".")[0] == "torch":
            imports_torch = True
            module = n.module or ""
            for al in n.names:
                if al.name == "*":
                    torch_star = True
                    continue
                alias = al.asname or al.name
                torch_aliases.add(alias)
                if al.name == "random_split":
                    random_split_aliases.add(alias)
                elif al.name == "manual_seed" and module in {"torch", "torch.random"}:
                    manual_seed_aliases.add(alias)
                elif al.name == "Generator" and module == "torch":
                    generator_aliases.add(alias)
                if module == "torch" and al.name == "random":
                    torch_root_aliases.add(alias)
        else:
            for al in n.names:
                alias = al.asname or al.name
                if al.name == "random_split":
                    foreign_random_splits.add(alias)
    for n in index.get(ast.Import, ()):
        for al in n.names:
            alias = al.asname or al.name.split(".")[0]
            module_aliases.add(alias)
            if al.name == "pandas":
                pandas_aliases.add(al.asname or "pandas")
            if al.name.split(".")[0] == "torch":
                imports_torch = True
                torch_aliases.add(alias)
                if al.name in {"torch", "torch.random"}:
                    torch_root_aliases.add(alias)

    for n in (*index.get(ast.FunctionDef, ()), *index.get(ast.AsyncFunctionDef, ())):
        if n.name == "random_split":
            foreign_random_splits.add(n.name)
    for n in index.get(ast.ClassDef, ()):
        if n.name == "random_split":
            foreign_random_splits.add(n.name)
    for n in index.get(ast.Assign, ()):
        for target in n.targets:
            if "random_split" in _tnames(target):
                foreign_random_splits.add("random_split")
    for n in (*index.get(ast.AnnAssign, ()), *index.get(ast.NamedExpr, ())):
        if "random_split" in _tnames(n.target):
            foreign_random_splits.add("random_split")

    assigns.sort(key=lambda n: n.lineno)

    def is_split(c):
        if _name(c) == "train_test_split":
            return True
        f = c.func
        return (
            isinstance(f, ast.Attribute)
            and f.attr == "split"
            and isinstance(f.value, ast.Name)
            and any(k in ctor.get(f.value.id, "") for k in ("Fold", "Split"))
        )

    split_calls = sorted((c for c in calls if is_split(c)), key=lambda c: c.lineno)
    splits = [c.lineno for c in split_calls]
    first = min(splits) if splits else None

    # dataflow: which names hold the FULL dataset that a split divides?
    tts = sorted(
        (c for c in calls if _name(c) == "train_test_split"), key=lambda c: c.lineno
    )
    tts_line = tts[0].lineno if tts else first
    full = set()
    if split_calls:
        for s in split_calls:
            if _name(s) == "train_test_split":
                for a in s.args:
                    full |= _all_names(a)
            else:
                if s.args:
                    full |= _all_names(s.args[0])
            for kw in s.keywords:
                if kw.arg in ("X", "y"):
                    full |= _all_names(kw.value)

        defs = {}
        for a in assigns:
            if not _is_tts(a.value):
                for t in a.targets:
                    for nm in _tnames(t):
                        defs.setdefault(nm, []).append(a.value)
        work = list(full)
        while work:
            nm = work.pop()
            for v in defs.get(nm, []):
                for x in _all_names(v):
                    if (
                        x not in full
                        and x not in module_aliases
                        and (
                            x in defs
                            or isinstance(v, (ast.Call, ast.Attribute, ast.Subscript))
                        )
                    ):
                        full.add(x)
                        work.append(x)

        changed = True
        while changed:
            changed = False
            for a in assigns:
                if _is_tts(a.value):
                    continue
                if _derives_from_full(a.value, full):
                    for t in a.targets:
                        for nm in _tnames(t):
                            if nm not in full:
                                full.add(nm)
                                changed = True

    # every name assigned anywhere in the file, whatever frame it holds
    bound: set = set()
    for a in assigns:
        if a.targets:
            bound |= set().union(*(_tnames(t) for t in a.targets))

    # names and string columns the split treats as the label (label argument(s) only, args[1:]):
    # train_test_split(X, y) -> y; df["target"] -> "target"; X's columns are features, never the label
    target: set = set()
    if tts:
        for a in tts[0].args[1:]:
            target |= _all_names(a) | _strings(a)

    # Issue #4: detect future-looking features derived from the target.
    # Track target variables and aliases assigned from target-derived expressions.
    # Only a bare target variable is a target name. For df["target"],
    # track the column name, not the dataframe variable "df".
    target_names = {
        arg.id for arg in (tts[0].args[1:] if tts else []) if isinstance(arg, ast.Name)
    }
    target_columns = {
        s for arg in (tts[0].args[1:] if tts else []) for s in _strings(arg)
    }
    target_derived = set(target_names)
    changed = True
    while changed:
        changed = False
        for assignment in assigns:
            if assignment.lineno >= first if first is not None else False:
                continue
            value_names = _all_names(assignment.value)
            value_selected = _selected_names(assignment.value)
            if (
                value_names & target_derived
                or value_selected & (target_names | target_columns)
                or value_selected & _TARGET_LIKE_COLUMNS
            ):
                for target_node in assignment.targets:
                    for name in _tnames(target_node):
                        if name not in target_derived:
                            target_derived.add(name)
                            changed = True

    def uses_target(expr):
        selected = _selected_names(expr)
        labels = target_names | target_columns | _TARGET_LIKE_COLUMNS
        return bool((_all_names(expr) & target_derived) or (selected & labels))

    def loc(line):
        if cells:
            hit = [(s, i) for s, i in cells if s <= line]
            if hit:
                s, i = hit[-1]
                return f"{label}[cell {i}]:{line - s + 1}"
        return f"{label}:{line}"

    out = []

    # Classification evidence decides whether the no_stratify message may claim
    # a class-balance risk. Without it the finding still fires, with neutral
    # wording: the file may be regression, where stratify=<labels> would raise.
    classification_hint = any(
        k in CLASSIFICATION_ESTIMATORS or k.endswith("Classifier")
        for k in ctor.values()
    ) or any(_name(c) in CLASSIFICATION_METRICS for c in calls)

    # Future-looking target features leak information from later observations.
    if first is not None:
        for c in sorted(calls, key=lambda x: (x.lineno, x.col_offset)):
            if c.lineno >= first or not isinstance(c.func, ast.Attribute):
                continue
            method = c.func.attr
            receiver = c.func.value
            if not uses_target(receiver):
                continue

            shift_period = (
                c.args[0]
                if c.args
                else next(
                    (kw.value for kw in c.keywords if kw.arg in {"periods", "period"}),
                    None,
                )
            )
            future_shift = (
                method == "shift"
                and isinstance(shift_period, ast.UnaryOp)
                and isinstance(shift_period.op, ast.USub)
                and isinstance(shift_period.operand, ast.Constant)
                and isinstance(shift_period.operand.value, (int, float))
                and shift_period.operand.value > 0
            )
            centered_rolling = method == "rolling" and any(
                kw.arg == "center"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
                for kw in c.keywords
            )
            if future_shift or centered_rolling:
                reason = (
                    "negative shift exposes future target values"
                    if future_shift
                    else "centered rolling windows include future target values"
                )
                out.append(
                    Finding(
                        "high",
                        "future_target_feature_before_split",
                        loc(c.lineno),
                        f"{ast.unparse(c)} creates a future-looking target feature before "
                        f"the split at {loc(first)}: {reason}",
                        stable_key=keys[id(c)],
                    )
                )

    # Issue #12: get_dummies on the full dataset before splitting learns the
    # category vocabulary from held-out rows. This is low severity because it
    # usually affects feature-column consistency rather than target information.
    if first is not None:
        for c in sorted(calls, key=lambda x: (x.lineno, x.col_offset)):
            if _name(c) != "get_dummies":
                continue
            nested_in_split = bool(tts and any(c is node for node in ast.walk(tts[0])))
            if c.lineno >= first and not nested_in_split:
                continue
            result_flows_into_split = any(
                c is node
                and bool(
                    set().union(*(_tnames(target) for target in assignment.targets))
                    & full
                )
                for assignment in assigns
                if assignment.lineno < first
                for node in ast.walk(assignment.value)
            )
            if (
                result_flows_into_split
                or nested_in_split
                or (c.args and _all_names(c.args[0]) & full)
            ):
                out.append(
                    Finding(
                        "low",
                        "get_dummies_before_split",
                        loc(c.lineno),
                        f"{ast.unparse(c)} encodes the full dataset before the split "
                        f"at {loc(first)}; category columns are learned using held-out rows",
                        stable_key=keys[id(c)],
                    )
                )

    # random_split() draws from torch's global RNG unless given a generator.
    # Seeding only counts when it precedes the split on the same execution path.
    contexts = _execution_contexts(tree) if imports_torch else {}
    generator_assigns, generator_shadows = (
        _bindings(nodes, contexts) if imports_torch else ({}, {})
    )
    helper_defs: dict[str, list] = {}
    verified_helper_ids: set[int] = set()
    seed_calls = []
    if imports_torch:
        for fn in index.get(ast.FunctionDef, ()):
            if fn.name not in GLOBAL_SEEDERS:
                continue
            frames = contexts.get(id(fn))
            if frames is None:
                continue
            helper_defs.setdefault(fn.name, []).append((fn, frames))
            if _helper_seeds_torch(
                fn, contexts, torch_root_aliases, manual_seed_aliases, torch_star
            ):
                verified_helper_ids.add(id(fn))
        for c in calls:
            if _seeds_torch_globally(
                c, torch_root_aliases, manual_seed_aliases, torch_star
            ) or (
                isinstance(c.func, ast.Name)
                and c.func.id in GLOBAL_SEEDERS
                and _helper_call_seeds_torch(
                    c,
                    c.func.id,
                    contexts,
                    generator_assigns,
                    generator_shadows,
                    helper_defs,
                    verified_helper_ids,
                )
            ):
                seed_calls.append(c)

    for c in sorted(calls, key=lambda x: (x.lineno, x.col_offset)):
        f = c.func
        nm = _name(c)

        is_get_dummies = (isinstance(f, ast.Name) and f.id in get_dummies_aliases) or (
            isinstance(f, ast.Attribute)
            and f.attr == "get_dummies"
            and isinstance(f.value, ast.Name)
            and f.value.id in pandas_aliases
        )

        if is_get_dummies and first is not None and c.lineno < first:
            flows_to_split = any(
                any(isinstance(n, ast.Call) and n is c for n in ast.walk(a.value))
                and bool(set().union(*(_tnames(t) for t in a.targets)) & full)
                for a in assigns
                if a.lineno == c.lineno
            )
            if flows_to_split:
                out.append(
                    Finding(
                        "low",
                        "get_dummies_before_split",
                        loc(c.lineno),
                        f"pandas.get_dummies() runs before the split at {loc(first)}, "
                        "so held-out categories can shape the encoded columns",
                        stable_key=keys[id(c)],
                    )
                )

        # low severity: reproducibility - a random split nobody can rerun
        if (
            nm == "train_test_split"
            and not _has_seed(c)
            and not _kw_false(c, "shuffle")
        ):
            out.append(
                Finding(
                    "low",
                    "no_random_state",
                    loc(c.lineno),
                    "train_test_split() without random_state: a different split on every run, so results are not reproducible",
                    stable_key=keys[id(c)],
                )
            )
        elif nm in SHUFFLED_SPLITS and not _has_seed(c) and _kw_true(c, "shuffle"):
            out.append(
                Finding(
                    "low",
                    "no_random_state",
                    loc(c.lineno),
                    f"{nm}(shuffle=True) without random_state: folds differ on every run, so results are not reproducible",
                    stable_key=keys[id(c)],
                )
            )
        elif nm in ALWAYS_SHUFFLED and not _has_seed(c):
            out.append(
                Finding(
                    "low",
                    "no_random_state",
                    loc(c.lineno),
                    f"{nm}() without random_state: it always shuffles, so folds differ on every run, so results are not reproducible",
                    stable_key=keys[id(c)],
                )
            )
        elif (
            imports_torch
            and _random_split_call(
                c,
                torch_aliases,
                random_split_aliases,
                foreign_random_splits,
                torch_star,
            )
            and _random_split_unseeded(
                c,
                contexts,
                generator_assigns,
                generator_shadows,
                torch_root_aliases,
                generator_aliases,
            )
            and not any(_precedes(seed, c, contexts) for seed in seed_calls)
        ):
            out.append(
                Finding(
                    "low",
                    "no_random_state",
                    loc(c.lineno),
                    "random_split() has no confirmed torch.Generator: the split can use "
                    "torch's global RNG, so it may differ on every run and results are "
                    "not reproducible",
                    stable_key=keys[id(c)],
                )
            )
        # low severity: an unstratified split of a classification target can
        # skew the class ratio between train and test. Only the (X, y, ...)
        # shape is flagged: a single-array split has no separate labels to
        # stratify on here, and shuffle=False is a deliberate ordered split
        # (stratify is incompatible with it).
        if (
            nm == "train_test_split"
            and len(c.args) >= 2
            and not _has_stratify(c)
            and not _kw_false(c, "shuffle")
        ):
            out.append(
                Finding(
                    "low",
                    "no_stratify",
                    loc(c.lineno),
                    (
                        "train_test_split() without stratify: on an imbalanced "
                        "classification target, an unstratified split can skew the "
                        "class ratio between train and test, so pass stratify=<labels> "
                        "to preserve it"
                        if classification_hint
                        else "train_test_split() without stratify: if the target is "
                        "categorical, an unstratified split can skew the class ratio "
                        "between train and test; pass stratify=<labels>. For a "
                        "regression target, ignore this."
                    ),
                    # Namespaced: no_random_state can fire on the same call and
                    # already carries the bare node key; stable keys must stay
                    # distinct per finding.
                    stable_key=f"no_stratify:{keys[id(c)]}",
                )
            )
        if isinstance(f, ast.Name) and f.id in funcs:
            cls, call = f.id, f.id
        elif isinstance(f, ast.Attribute) and f.attr in FIT:
            b = f.value
            if isinstance(b, ast.Name):
                cls = ctor.get(b.id, "")
            elif isinstance(b, ast.Call):
                cls = _step(b, sk_aliases)
            else:
                cls = ""
            if not any(h in cls for h in HINTS):
                continue
            call = f"{cls}.{f.attr}"
        else:
            continue
        args = ", ".join(ast.unparse(a) for a in c.args)
        if EVAL.search(args):
            sev = "medium" if any(b in cls for b in BENIGN) else "high"
            out.append(
                Finding(
                    sev,
                    "fit_on_eval_data",
                    loc(c.lineno),
                    f"{call}({args}) learns from evaluation data",
                    stable_key=keys[id(c)],
                )
            )
        elif first is not None and c.lineno < first:
            if any(r in cls for r in RESAMPLE):
                kind = "resample_before_split"
            elif any(b in cls for b in BENIGN):
                kind = "encoder_before_split"
            elif any(t in cls for t in TARGET_ENCODERS):
                kind = "target_encode_before_split"
            elif any(h in cls for h in FEATURE_SELECTION):
                kind = "feature_selection_before_split"
            elif any(u in cls for u in UNSURE):
                kind = "transformer_before_split"
            else:
                kind = "preprocess_before_split"
            out.append(
                Finding(
                    _sev(cls),
                    kind,
                    loc(c.lineno),
                    f"{call}() runs before the split at {loc(first)}",
                    stable_key=keys[id(c)],
                )
            )
        elif (
            tts_line is not None
            and c.lineno > tts_line
            and any((_names(a) & full) or _derives_from_full(a, full) for a in c.args)
        ):
            out.append(
                Finding(
                    "medium",
                    "fit_on_full_data",
                    loc(c.lineno),
                    f"{call}({args}) fits on the full dataset after the split at {loc(tts_line)}; "
                    "fine only for a final refit",
                    stable_key=keys[id(c)],
                )
            )

    # issue #20: features built from the target or from group statistics computed on all rows.
    # .agg/.apply usually build summary tables (EDA), so only a result written into a column
    # (e.g. df['m'] = df.groupby(...).agg(...)) counts as a feature; .transform is row-aligned already.
    assigned_cols = set()
    for a in assigns:
        if a.targets and isinstance(a.targets[0], ast.Subscript):
            for n in ast.walk(a.value):
                if isinstance(n, ast.Call):
                    assigned_cols.add(id(n))
    for c in sorted(calls, key=lambda x: (x.lineno, x.col_offset)):
        f = c.func
        if not (
            isinstance(f, ast.Attribute) and f.attr in ("transform", "agg", "apply")
        ):
            continue
        if f.attr in ("agg", "apply") and id(c) not in assigned_cols:
            continue
        if first is None or c.lineno >= first:
            continue
        sel, base = None, None
        if (
            isinstance(f.value, ast.Subscript)
            and isinstance(f.value.value, ast.Call)
            and _name(f.value.value) == "groupby"
        ):
            sel, base = f.value.slice, f.value.value
        elif isinstance(f.value, ast.Call) and _name(f.value) == "groupby":
            base = f.value
        if base is None:
            continue
        if _unrelated_to_split(_all_names(base.func.value), full, bound):
            continue
        used = (_all_names(sel) | _strings(sel)) if sel is not None else set()
        group_keys = set()
        for a in base.args:
            group_keys |= _all_names(a) | _strings(a)
        if used & target or group_keys & target:
            out.append(
                Finding(
                    "high",
                    "target_encode_before_split",
                    loc(c.lineno),
                    f"{ast.unparse(c)} builds a feature from the target across all rows "
                    f"before the split at {loc(first)}",
                    stable_key=keys[id(c)],
                )
            )
        else:
            out.append(
                Finding(
                    "medium",
                    "group_stat_before_split",
                    loc(c.lineno),
                    f"{ast.unparse(c)} uses group statistics from all rows before the "
                    f"split at {loc(first)}; held-out rows help build the feature",
                    stable_key=keys[id(c)],
                )
            )
    # issue #77: hand-rolled scaling with full-data statistics before the split,
    # e.g. (X - X.mean()) / X.std() or X / X.max(). Statistics taken from a train
    # partition only occur after the split, so they are never reported.
    STATS = {"mean", "std", "var", "min", "max", "median", "quantile"}

    def stat_recv(n):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in STATS
        ):
            if (
                n.args
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id in ("np", "numpy")
            ):
                return set().union(*(_all_names(a) for a in n.args))
            return _all_names(n.func.value)
        return None

    if first is not None:
        inner = {
            id(k)
            for b in nodes
            if isinstance(b, ast.BinOp)
            for k in (b.left, b.right)
            if isinstance(k, ast.BinOp)
        }
        binops = [b for b in nodes if isinstance(b, ast.BinOp)]
        for b in sorted(binops, key=lambda x: (x.lineno, x.col_offset)):
            if id(b) in inner or b.lineno >= first:
                continue
            recv, skip = set(), set()
            for n in ast.walk(b):
                r = stat_recv(n)
                if r is not None:
                    recv |= r
                    skip |= {id(m) for m in ast.walk(n)}
            if not recv:
                continue
            if _unrelated_to_split(recv, full, bound):
                continue
            outside = {
                m.id
                for m in ast.walk(b)
                if isinstance(m, ast.Name) and id(m) not in skip
            }
            if outside & recv:
                out.append(
                    Finding(
                        "high",
                        "manual_scale_before_split",
                        loc(b.lineno),
                        f"{ast.unparse(b)} scales with statistics from all rows "
                        f"before the split at {loc(first)}",
                        stable_key=keys[id(b)],
                    )
                )

    # fillna with a statistic computed on all rows before the split (e.g. df.fillna(df.mean())).
    if first is not None:
        for c in sorted(calls, key=lambda x: (x.lineno, x.col_offset)):
            if _name(c) != "fillna" or c.lineno >= first:
                continue
            vals = list(c.args) + [kw.value for kw in c.keywords]
            stat_names = set()
            for v in vals:
                for n in ast.walk(v):
                    if (
                        isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute)
                        and n.func.attr in ("mean", "median", "mode")
                    ):
                        stat_names |= _all_names(n.func.value)
            if not stat_names:
                continue
            if _unrelated_to_split(_all_names(c.func.value) | stat_names, full, bound):
                continue
            out.append(
                Finding(
                    "medium",
                    "fillna_before_split",
                    loc(c.lineno),
                    f"{ast.unparse(c)} imputes with a statistic from all rows "
                    f"before the split at {loc(first)}",
                    stable_key=keys[id(c)],
                )
            )

    # Target-derived aggregates pasted back with map/merge, and frequency
    # encodings built from the full column, both before the split.
    if first is not None:
        column_assign_calls = set()
        for a in assigns:
            if a.lineno >= first:
                continue
            targets = (
                set().union(*(_tnames(t) for t in a.targets)) if a.targets else set()
            )
            if targets & full or any(
                isinstance(t, ast.Subscript) and (_all_names(t) & full)
                for t in a.targets
            ):
                for n in ast.walk(a.value):
                    if isinstance(n, ast.Call):
                        column_assign_calls.add(id(n))

        target_stats, freq_stats = set(), set()
        for a in assigns:
            if a.lineno >= first:
                continue
            value_calls = [n for n in ast.walk(a.value) if isinstance(n, ast.Call)]
            named = (
                set().union(*(_tnames(t) for t in a.targets)) if a.targets else set()
            )
            aggregates = any(
                isinstance(n.func, ast.Attribute)
                and n.func.attr in ("mean", "median", "agg", "sum", "count", "size")
                for n in value_calls
            )
            if uses_target(a.value) and aggregates:
                target_stats |= named
            if any(_name(n) == "value_counts" for n in value_calls):
                freq_stats |= named

        seen_target_lines = set()
        for c in sorted(calls, key=lambda x: (x.lineno, x.col_offset)):
            if c.lineno >= first or not isinstance(c.func, ast.Attribute):
                continue
            method = c.func.attr
            if method not in ("map", "replace", "merge"):
                continue
            if id(c) not in column_assign_calls:
                continue
            exprs = list(c.args) + [
                kw.value
                for kw in c.keywords
                if kw.arg not in ("on", "how", "suffixes", "validate", "copy")
            ]
            expr_names = (
                set().union(*(_all_names(e) for e in exprs)) if exprs else set()
            )
            direct_target = any(uses_target(e) for e in exprs)
            direct_freq = any(
                isinstance(n, ast.Call) and _name(n) == "value_counts"
                for e in exprs
                for n in ast.walk(e)
            )
            if expr_names & target_stats or direct_target:
                if c.lineno in seen_target_lines:
                    continue
                seen_target_lines.add(c.lineno)
                out.append(
                    Finding(
                        "high",
                        "target_encode_before_split",
                        loc(c.lineno),
                        f"{ast.unparse(c)} turns a target-derived statistic into a feature "
                        f"before the split at {loc(first)}; held-out labels shape the encoding",
                        stable_key=keys[id(c)],
                    )
                )
            elif expr_names & freq_stats or direct_freq:
                out.append(
                    Finding(
                        "low",
                        "frequency_encode_before_split",
                        loc(c.lineno),
                        f"{ast.unparse(c)} encodes category frequency using every row before "
                        f"the split at {loc(first)}; held-out rows help set the values",
                        stable_key=keys[id(c)],
                    )
                )

    # Post-split target statistics. A statistic read from the frame the split
    # divided still saw the held-out labels, so turning it into a feature after
    # the split leaks exactly like the pre-split case. Statistics read from a
    # train/test partition are legitimate and stay silent. Only the visible
    # frame aliases and pandas idempotent operations are followed.
    if first is not None:
        split_inputs: set = set()
        partitions: set = set()
        for s in split_calls:
            if _name(s) == "train_test_split":
                for a in s.args:
                    split_inputs |= _all_names(a)
                for kw in s.keywords:
                    if kw.arg in ("X", "y"):
                        split_inputs |= _all_names(kw.value)
            elif s.args:
                # A `KFold`/`GroupShuffleSplit`/`TimeSeriesSplit` loop yields
                # index arrays, not partitions, but the frame it divides is
                # still the full frame every fold draws from (#656).
                split_inputs |= _all_names(s.args[0])
        for a in assigns:
            if _is_tts(a.value):
                for t in a.targets:
                    partitions |= _tnames(t)

        def frame_aliases(seed: set, *, sources: bool) -> set:
            out = set(seed)
            changed = True
            while changed:
                changed = False
                for a in assigns:
                    if _is_tts(a.value) or not _frame_preserving_expr(a.value):
                        continue
                    names = _all_names(a.value) - module_aliases
                    targets = (
                        set().union(*(_tnames(t) for t in a.targets))
                        if a.targets
                        else set()
                    )
                    if not targets:
                        continue
                    if names & out:
                        for nm in targets - out:
                            out.add(nm)
                            changed = True
                    if sources and targets & out:
                        for nm in names - out:
                            out.add(nm)
                            changed = True
            return out

        full_frames = frame_aliases(split_inputs, sources=True)
        partitions = frame_aliases(partitions, sources=False)

        # calls whose result lands in a column, including df.assign(col=...);
        # map/merge/join only need their result to be assigned somewhere.
        column_writes = set()
        assigned_calls = set()
        write_frames: dict[int, set] = {}
        for a in assigns:
            assigned_calls |= {
                id(n) for n in ast.walk(a.value) if isinstance(n, ast.Call)
            }
            frame_names = set()
            for t in a.targets:
                frame_names |= (
                    _all_names(t.value) if isinstance(t, ast.Subscript) else _tnames(t)
                )
            exprs = []
            if a.targets and isinstance(a.targets[0], ast.Subscript):
                exprs.append(a.value)
            exprs += [
                kw.value
                for n in ast.walk(a.value)
                if isinstance(n, ast.Call) and _name(n) == "assign"
                for kw in n.keywords
            ]
            for n in ast.walk(a.value):
                if isinstance(n, ast.Call) and _name(n) == "assign":
                    frame_names |= _all_names(n.func.value)
            for e in exprs:
                for n in ast.walk(e):
                    if isinstance(n, ast.Call):
                        column_writes.add(id(n))
                        write_frames.setdefault(id(n), set()).update(frame_names)

        # A statistic written into the split frame only reaches a model if the
        # frame is read afterwards; an unused write is analysis, not leakage.
        # Display calls are excluded so printing the encoded frame stays silent.
        display_nodes = {
            id(x)
            for n in nodes
            if isinstance(n, ast.Call) and _name(n) in ("print", "display")
            for x in ast.walk(n)
        }

        def reaches_model(c) -> bool:
            frames = write_frames.get(id(c), set())
            if not frames:
                return True  # unknown target: keep the conservative verdict
            if frames & partitions:
                return True
            end = getattr(c, "end_lineno", c.lineno)
            return any(
                isinstance(n, ast.Name)
                and isinstance(n.ctx, ast.Load)
                and n.id in frames
                and getattr(n, "lineno", 0) > end
                and id(n) not in display_nodes
                for n in nodes
            )

        # target-derived aggregates of a full frame, whichever side of the split.
        # One level of groupby-object alias is followed: g = df.groupby("c")["t"].
        AGG = STATS | {"agg", "sum", "count", "size", "nunique"}
        groupby_objs: dict[str, bool] = {}
        for a in assigns:
            if _is_tts(a.value):
                continue
            v = a.value.value if isinstance(a.value, ast.Subscript) else a.value
            if (
                isinstance(v, ast.Call)
                and _name(v) == "groupby"
                and (_all_names(v.func.value) & full_frames)
            ):
                target_ish = uses_target(a.value)
                for t in a.targets:
                    for nm in _tnames(t):
                        groupby_objs[nm] = target_ish
        target_stats, group_stats = set(), set()
        for a in assigns:
            if _is_tts(a.value):
                continue
            names = _all_names(a.value)
            if not (names & (full_frames | set(groupby_objs))):
                continue
            calls_in = [n for n in ast.walk(a.value) if isinstance(n, ast.Call)]
            if not any(
                isinstance(n.func, ast.Attribute) and n.func.attr in AGG
                for n in calls_in
            ):
                continue
            named = set().union(*(_tnames(t) for t in a.targets))
            if uses_target(a.value) or any(groupby_objs.get(nm) for nm in names):
                target_stats |= named
                continue
            grouped = any(_name(n) == "groupby" for n in calls_in) or any(
                nm in groupby_objs for nm in names
            )
            if grouped:
                group_stats |= named

        # category frequencies built from the frame the split divided (#654)
        freq_stats = set()
        for a in assigns:
            if _is_tts(a.value) or not (_all_names(a.value) & full_frames):
                continue
            if any(
                isinstance(n, ast.Call) and _name(n) == "value_counts"
                for n in ast.walk(a.value)
            ):
                freq_stats |= (
                    set().union(*(_tnames(t) for t in a.targets))
                    if a.targets
                    else set()
                )

        for stats in (target_stats, group_stats, freq_stats):
            changed = True
            while changed:
                changed = False
                for a in assigns:
                    if not (isinstance(a.value, ast.Name) and a.value.id in stats):
                        continue
                    for t in a.targets:
                        for nm in _tnames(t):
                            if nm not in stats:
                                stats.add(nm)
                                changed = True

        for c in sorted(calls, key=lambda x: (x.lineno, x.col_offset)):
            if c.lineno < first or not isinstance(c.func, ast.Attribute):
                continue
            method = c.func.attr
            sel, base = None, None
            if method in ("transform", "agg", "apply") and id(c) in column_writes:
                if (
                    isinstance(c.func.value, ast.Subscript)
                    and isinstance(c.func.value.value, ast.Call)
                    and _name(c.func.value.value) == "groupby"
                ):
                    sel, base = c.func.value.slice, c.func.value.value
                elif (
                    isinstance(c.func.value, ast.Call)
                    and _name(c.func.value) == "groupby"
                ):
                    base = c.func.value
                alias = (
                    isinstance(c.func.value, ast.Name)
                    and c.func.value.id in groupby_objs
                )
                if base is not None:
                    if not (_all_names(base.func.value) & full_frames):
                        continue
                    used = (
                        (_all_names(sel) | _strings(sel)) if sel is not None else set()
                    )
                    group_keys = set()
                    for a in base.args:
                        group_keys |= _all_names(a) | _strings(a)
                    is_target = bool(
                        uses_target(c) or used & target or group_keys & target
                    )
                elif alias:
                    is_target = bool(groupby_objs.get(c.func.value.id))
                else:
                    continue
                if not reaches_model(c):
                    continue
                if is_target:
                    out.append(
                        Finding(
                            "high",
                            "target_encode_after_split",
                            loc(c.lineno),
                            f"{ast.unparse(c)} builds a target-derived feature from "
                            f"every row after the split at {loc(first)}; statistics "
                            "over the full frame include the held-out labels",
                            stable_key=keys[id(c)],
                        )
                    )
                else:
                    out.append(
                        Finding(
                            "medium",
                            "group_stat_after_split",
                            loc(c.lineno),
                            f"{ast.unparse(c)} builds a feature from full-frame group "
                            f"statistics after the split at {loc(first)}; held-out rows "
                            "help set the value",
                            stable_key=keys[id(c)],
                        )
                    )
            elif (
                method in ("map", "merge", "join", "replace")
                and id(c) in assigned_calls
            ):
                receiver = _all_names(c.func.value)
                if not (
                    receiver & partitions
                    or (receiver & full_frames and reaches_model(c))
                ):
                    continue
                exprs = [
                    e
                    for e in list(c.args)
                    + [
                        kw.value
                        for kw in c.keywords
                        if kw.arg not in ("on", "how", "suffixes", "validate", "copy")
                    ]
                    if not (isinstance(e, ast.Constant) and isinstance(e.value, str))
                ]
                names = set().union(*(_all_names(e) for e in exprs)) if exprs else set()
                inline = any(
                    uses_target(e)
                    and any(
                        isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute)
                        and n.func.attr in AGG
                        for n in ast.walk(e)
                    )
                    and (_all_names(e) & full_frames)
                    for e in exprs
                )
                if names & target_stats or inline:
                    out.append(
                        Finding(
                            "high",
                            "target_encode_after_split",
                            loc(c.lineno),
                            f"{ast.unparse(c)} maps a target-derived statistic computed on "
                            f"the full frame into records after the split at {loc(first)}; "
                            "the held-out labels shape the encoding",
                            stable_key=keys[id(c)],
                        )
                    )
                elif names & group_stats:
                    out.append(
                        Finding(
                            "medium",
                            "group_stat_after_split",
                            loc(c.lineno),
                            f"{ast.unparse(c)} maps a full-frame group statistic into "
                            f"records after the split at {loc(first)}; held-out rows "
                            "help set the value",
                            stable_key=keys[id(c)],
                        )
                    )
                elif names & freq_stats or any(
                    isinstance(n, ast.Call)
                    and _name(n) == "value_counts"
                    and (_all_names(n.func.value) & full_frames)
                    for e in exprs
                    for n in ast.walk(e)
                ):
                    out.append(
                        Finding(
                            "low",
                            "frequency_encode_after_split",
                            loc(c.lineno),
                            f"{ast.unparse(c)} maps a category frequency computed on the "
                            f"full frame into records after the split at {loc(first)}; "
                            "held-out rows help set the value",
                            stable_key=keys[id(c)],
                        )
                    )

    # Time-ordered data split with shuffling enabled: adjacent timestamps leak
    # across the boundary even when no column is literally named "target".
    if first is not None:
        time_like = re.compile(
            r"(date|time|timestamp|datetime|month|year|week|day)", re.IGNORECASE
        )
        calendar = {
            "day_of_week",
            "weekday",
            "day_name",
            "dayofweek",
            "month_name",
            "month",
            "quarter",
            "hour",
            "minute",
            "week_of_year",
        }
        sorted_names = set()
        for a in assigns:
            if a.lineno >= first:
                continue
            value = a.value
            if not (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Attribute)
                and value.func.attr == "sort_values"
            ):
                continue
            by = list(value.args) + [
                kw.value for kw in value.keywords if kw.arg in ("by", "key")
            ]
            labels = set().union(*(_strings(x) for x in by)) if by else set()
            # a cyclic calendar attribute is a categorical feature, not a time axis
            labels = {s for s in labels if s.lower() not in calendar}
            receiver = _all_names(value.func.value)
            if any(time_like.search(s) for s in labels) or any(
                time_like.search(n) for n in receiver
            ):
                sorted_names |= set().union(*(_tnames(t) for t in a.targets))
        split_names = set()
        for c in tts:
            for arg in list(c.args) + [
                kw.value for kw in c.keywords if kw.arg in ("X", "y")
            ]:
                split_names |= _all_names(arg)
        if sorted_names & split_names:
            for c in tts:
                shuffle = next(
                    (kw.value for kw in c.keywords if kw.arg == "shuffle"), None
                )
                if isinstance(shuffle, ast.Constant) and shuffle.value is False:
                    continue
                explicit = isinstance(shuffle, ast.Constant) and shuffle.value is True
                out.append(
                    Finding(
                        "high" if explicit else "medium",
                        "temporal_split_shuffle",
                        loc(c.lineno),
                        "train_test_split() shuffles data that was sorted by a time "
                        "column; use shuffle=False or a time-based split so future rows "
                        "cannot land in the training set",
                        stable_key=keys[id(c)],
                    )
                )
    return out


def scan_file(path) -> list[Finding]:
    p = Path(path)
    txt = p.read_text(encoding="utf-8", errors="ignore")
    if p.suffix.lower() != ".ipynb":
        return scan_source(txt, str(p))
    try:
        nb = json.loads(txt)
    except ValueError as e:
        return [Finding("low", "parse_error", str(p), str(e))]
    if not isinstance(nb, dict):
        return [Finding("low", "parse_error", str(p), "notebook JSON is not an object")]
    parts, cells, line = [], [], 1
    executed = []
    # nbformat 3 nests cells under worksheets and stores the source in "input";
    # reading only nb["cells"] made an old notebook look like an empty, clean one.
    raw_cells = nb.get("cells")
    if raw_cells is None:
        worksheets = nb.get("worksheets")
        # Flatten in order, as nbformat's v3 -> v4 upgrade does, so every cell keeps
        # the [cell N] it would have in v4. A worksheet without a cell list is
        # unreadable, not empty: raw_cells stays None and becomes a parse_error.
        if isinstance(worksheets, list) and all(
            isinstance(ws, dict) and isinstance(ws.get("cells"), list)
            for ws in worksheets
        ):
            raw_cells = [c for ws in worksheets for c in ws["cells"]]
    if not isinstance(raw_cells, list):
        return [Finding("low", "parse_error", str(p), "notebook has no cell list")]
    for i, c in enumerate(raw_cells):
        if not isinstance(c, dict) or c.get("cell_type") != "code":
            continue
        count = c.get("execution_count", c.get("prompt_number"))
        if isinstance(count, int) and not isinstance(count, bool):
            executed.append((i, count))
        src = c.get("source", c.get("input", ""))
        if isinstance(src, list):
            src = "".join(src)
        lines = []
        for l in src.splitlines():
            if l.lstrip().startswith(("%", "!")):
                l = l[: len(l) - len(l.lstrip())] + "pass"
            lines.append(l)
        cells.append((line, i))
        parts.append("\n".join(lines))
        line += max(len(lines), 1)
    out = scan_source("\n".join(parts), str(p), cells)
    order_finding = None
    if len(executed) >= 2:
        counts = [count for _, count in executed]
        if counts != sorted(counts):
            order_finding = Finding(
                "low",
                "notebook_out_of_order_execution",
                str(p),
                "code cells were executed out of order (execution_count "
                + ", ".join(str(count) for count in counts)
                + "); runtime state may not match cell order, so a split or "
                "preprocessing step can run in a different order than it appears",
            )
    if not any(f.kind == "parse_error" for f in out):
        return out + ([order_finding] if order_finding else [])
    # A single bad cell (e.g. a "%%writefile" body that is not Python) makes the whole
    # notebook unparseable, hiding the leaks in every other cell. Skip only the cells that
    # fail to parse on their own and keep scanning the rest with unchanged line offsets.
    bad = []
    for idx, part in enumerate(parts):
        try:
            ast.parse(part)
        except SyntaxError as e:
            bad.append((idx, e))
    if not bad:
        return out
    for idx, _ in bad:
        parts[idx] = "\n".join(["pass"] * (parts[idx].count("\n") + 1))
    out = scan_source("\n".join(parts), str(p), cells)
    skipped = [f"cell {cells[idx][1]} skipped: {e}" for idx, e in bad]
    return [
        *out,
        *([order_finding] if order_finding else []),
        Finding("low", "parse_error", str(p), "; ".join(skipped)),
    ]


# Every suffix a caller may name explicitly. ``scan_targets`` keeps ``.sql``
# out of directory scans unless SQL is enabled, but an explicit ``.sql`` file is
# always analyzed, so a caller validating an explicit target uses this set.
SOURCE_SUFFIXES = frozenset({".py", ".ipynb", ".sql"})


def scan_targets(path, *, sql=None) -> list[Path]:
    """Files ``scan_path`` would scan, in deterministic order.

    Shared so callers that need progress (or a total count) enumerate exactly
    the same set the one-shot scan uses. A directory scan keeps only regular
    files whose real path stays inside that directory, so a FIFO, a directory
    named ``*.py`` or a symlink pointing outside is skipped instead of read.

    Raises ``FileNotFoundError`` when ``path`` does not exist: a typo must not
    be mistaken for a valid scan that found nothing. An existing directory with
    no scannable files is still a valid empty scan.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"scan target not found: {path}")
    suffixes = {".py", ".ipynb"}
    if sql is not None and sql.enabled:
        suffixes.add(".sql")
    if p.is_file():
        return [p]
    if not p.is_dir():
        return []
    base = p.resolve()
    return [
        f
        for f in sorted(p.rglob("*"))
        if f.suffix.lower() in suffixes
        and f.is_file()
        and contained(base, f.resolve())
        and not (SKIP & set(f.parts))
    ]


def scan_path(path, *, sql=None, target=None) -> list[Finding]:
    """Scan Python/notebook files, plus ``.sql`` files when enabled or explicit.

    Directories include ``.sql`` only when SQL settings are enabled; an explicit
    ``.sql`` file is always analyzed because the caller named it. Raises
    ``FileNotFoundError`` when ``path`` does not exist.
    """
    files = scan_targets(path, sql=sql)
    out = []
    for f in files:
        if f.suffix.lower() == ".sql":
            from .sqlscan import scan_sql_file

            out += scan_sql_file(f, settings=sql, target=target)
        else:
            out += scan_file(f)
    return out
