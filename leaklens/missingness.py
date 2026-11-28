"""Conservative, split-aware missingness audit.

The audit looks for patterns where *why* a value is missing may carry
information the model would not legitimately have at prediction time:

* missingness associated with the target (a missing-value indicator can encode
  the outcome or a post-outcome process);
* missingness that differs substantially between train and test;
* missingness that differs across entities (``--group``).

All calculations are deterministic, use only pandas/numpy, and never copy raw
rows, cell values or group identifiers into findings. Ordinary missingness is
not reported; every signal needs both a minimum effect size and a minimum
sample size.

The audit is split in two so a chunked engine can reuse it: :class:`MissingnessStats`
accumulates counts (and nothing else) and :func:`report_from_stats` applies the
thresholds.  ``audit_missingness`` is the in-memory composition of the two, so a
caller that never sees a whole frame can produce the same report.

Statistical limitations: the numeric-target check is a point-biserial Pearson
correlation (it detects linear association only), and the categorical checks
use a two-proportion z approximation. There is no multiple-comparison
correction; instead the default effect-size floors and ``z >= 3`` keep the
false-positive rate low. A finding is a reason to investigate, not proof of a
leak.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .evidence import Evidence
from .leakage import Finding

MIN_Z = 3.0
MAX_GROUPS = 500
_SAFE_LIMIT = 300

# A numeric target with at most this many classes can be treated categorically;
# beyond it the numeric path is the one the in-memory audit would take.
_NUMERIC_CLASS_CAP = 64
# Non-numeric targets are tracked by value so class rates stay exact; beyond
# this many classes the per-class check is skipped explicitly.
_CATEGORICAL_CLASS_CAP = 10_000
# Group values tracked while streaming; far above MAX_GROUPS qualifying groups.
_GROUP_VALUE_CAP = 100_000


@dataclass(frozen=True, slots=True)
class MissingnessSettings:
    """Thresholds for the missingness audit (documented in docs/CONFIGURATION.md)."""

    enabled: bool = True
    min_rows: int = 200
    min_group_rows: int = 30
    min_missing: int = 30
    min_rate_delta: float = 0.15
    min_group_delta: float = 0.25
    min_correlation: float = 0.30


DEFAULT_SETTINGS = MissingnessSettings()


@dataclass(frozen=True, slots=True)
class MissingnessReport:
    """Findings plus an explicit account of what was checked and skipped."""

    status: str
    rows: int
    findings: tuple[Finding, ...] = ()
    checked_columns: int = 0
    target_checked: bool = False
    split_checked: bool = False
    group_checked: bool = False
    skipped: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "rows": self.rows,
            "checked_columns": self.checked_columns,
            "target_checked": self.target_checked,
            "split_checked": self.split_checked,
            "group_checked": self.group_checked,
            "skipped": {key: self.skipped[key] for key in sorted(self.skipped)},
            "findings": len(self.findings),
        }


@dataclass
class ColumnStats:
    """Counts for one feature column; no raw values are retained."""

    missing: int = 0
    present: int = 0
    distinct: int = -1  # -1 until the caller applies the exact count
    # Target moments over rows where the target is usable (non-null, finite).
    target_missing: int = 0
    target_sum_missing: float = 0.0
    target_sum2_missing: float = 0.0
    target_present: int = 0
    target_sum_present: float = 0.0
    target_sum2_present: float = 0.0
    target_sum_usable: float = 0.0
    target_sum2_usable: float = 0.0
    target_min: float = math.inf
    target_max: float = -math.inf
    # Categorical target: class label -> row count (usable rows only).
    class_total: dict[str, int] = field(default_factory=dict)
    class_missing: dict[str, int] = field(default_factory=dict)
    classes_capped: bool = False
    # Group: group value -> missing count (train rows only).
    group_missing: dict[Any, int] = field(default_factory=dict)


@dataclass
class MissingnessStats:
    """Everything the thresholds need, and nothing that identifies a row.

    ``from_frame`` builds it from one or two frames; a chunked engine fills the
    same fields incrementally with :meth:`add_frame`, so both paths run the
    identical decision code in :func:`report_from_stats`.
    """

    columns: dict[str, ColumnStats] = field(default_factory=dict)
    rows: int = 0
    target: str | None = None
    target_present: bool = False
    target_rows: int = 0
    target_distinct: int = 0
    target_numeric_dtype: bool = False
    target_numeric_moments: bool = False
    target_classes_capped: bool = False
    # column -> (train_missing, train_rows, test_missing, test_rows)
    split: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    group: str | None = None
    group_present: bool = False
    group_rows: int = 0
    group_sizes: dict[Any, int] = field(default_factory=dict)
    group_too_many: bool = False
    test_seen: bool = False

    @property
    def numeric_target(self) -> bool:
        return self.target_numeric_dtype and self.target_distinct > 20

    def column(self, name: str) -> ColumnStats:
        stats = self.columns.get(name)
        if stats is None:
            stats = self.columns[name] = ColumnStats()
        return stats

    def add_frame(
        self,
        frame: pd.DataFrame,
        *,
        target: str,
        group: str | None,
        role: str = "train",
    ) -> None:
        """Accumulate one frame or chunk; ``role`` is ``train`` or ``test``."""
        self.target = target
        if target not in frame.columns:
            return
        if role == "test":
            self.test_seen = True
            for name in self.columns:
                if name == target or name == group or name not in frame.columns:
                    continue
                previous = self.split.get(
                    name, (self.column(name).missing, self.rows, 0, 0)
                )
                mask = frame[name].isna().to_numpy(dtype=bool)
                self.split[name] = (
                    previous[0],
                    previous[1],
                    previous[2] + int(mask.sum()),
                    previous[3] + int(mask.size),
                )
            return
        self.rows += len(frame)
        self.target_present = True
        self.target_numeric_dtype = bool(pd.api.types.is_numeric_dtype(frame[target]))
        y = frame[target]
        valid = y.notna().to_numpy(dtype=bool)
        self.target_rows += int(valid.sum())
        numeric_dtype = self.target_numeric_dtype
        values = (
            pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
            if numeric_dtype
            else None
        )
        usable = valid & np.isfinite(values) if values is not None else valid
        class_cap = _NUMERIC_CLASS_CAP if numeric_dtype else _CATEGORICAL_CLASS_CAP
        codes, labels = pd.factorize(y[valid], sort=False)
        labels = [str(label) for label in labels]
        group_codes = None
        group_labels: list[Any] = []
        if group is not None and group in frame.columns:
            self.group = group
            self.group_present = True
            raw_codes, raw_labels = pd.factorize(frame[group], sort=False)
            known = raw_codes >= 0
            self.group_rows += int(known.sum())
            if not self.group_too_many:
                counts = np.bincount(raw_codes[known], minlength=len(raw_labels))
                for code, label in enumerate(raw_labels):
                    _bump(
                        self.group_sizes,
                        _key(label),
                        int(counts[code]),
                        _GROUP_VALUE_CAP,
                        self,
                    )
            group_codes = raw_codes
            group_labels = [_key(label) for label in raw_labels]
        for name in frame.columns:
            if name == target or name == group:
                continue
            stats = self.column(str(name))
            mask = frame[name].isna().to_numpy(dtype=bool)
            stats.missing += int(mask.sum())
            stats.present += int((~mask).sum())
            if values is not None:
                self._add_moments(stats, values[usable], mask[usable])
            else:
                indicator = mask[usable]
                stats.target_missing += int(indicator.sum())
                stats.target_present += int(indicator.size - indicator.sum())
            _add_classes(stats, codes, mask[valid], labels, class_cap)
            if group_codes is not None and not self.group_too_many:
                known = group_codes >= 0
                counts = np.bincount(
                    group_codes[known],
                    weights=mask[known].astype(np.int64),
                    minlength=len(group_labels),
                ).astype(np.int64)
                for code, label in enumerate(group_labels):
                    if counts[code]:
                        _bump(
                            stats.group_missing,
                            label,
                            int(counts[code]),
                            _GROUP_VALUE_CAP,
                            self,
                        )

    @staticmethod
    def _add_moments(
        stats: ColumnStats, values: np.ndarray, indicator: np.ndarray
    ) -> None:
        present = ~indicator
        stats.target_missing += int(indicator.sum())
        stats.target_present += int(present.sum())
        if indicator.any():
            chosen = values[indicator]
            stats.target_sum_missing += float(np.sum(chosen))
            stats.target_sum2_missing += float(np.sum(chosen * chosen))
        if present.any():
            chosen = values[present]
            stats.target_sum_present += float(np.sum(chosen))
            stats.target_sum2_present += float(np.sum(chosen * chosen))
        stats.target_sum_usable += float(np.sum(values))
        stats.target_sum2_usable += float(np.sum(values * values))
        if values.size:
            stats.target_min = min(stats.target_min, float(values.min()))
            stats.target_max = max(stats.target_max, float(values.max()))

    def apply_distinct(self, columns: dict[str, int], target: int) -> MissingnessStats:
        """Set the exact distinct counts a chunked ingest cannot know per chunk."""
        for name, count in columns.items():
            self.column(name).distinct = int(count)
        self.target_distinct = int(target)
        return self

    def finish(self) -> MissingnessStats:
        """Mark the stats complete; ``apply_distinct`` should have been called."""
        return self


def _key(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _nunique(series: pd.Series, mask: np.ndarray) -> int:
    try:
        return int(series[mask].nunique(dropna=True))
    except TypeError:  # unhashable values
        return 2


def _add_classes(
    stats: ColumnStats,
    codes: np.ndarray,
    mask: np.ndarray,
    labels: list[str],
    cap: int,
) -> None:
    """Merge one chunk's per-class counts; nothing but totals is retained."""
    if stats.classes_capped or not labels:
        return
    totals = np.bincount(codes, minlength=len(labels))
    missing = np.bincount(
        codes, weights=mask.astype(np.int64), minlength=len(labels)
    ).astype(np.int64)
    for code, label in enumerate(labels):
        if label not in stats.class_total and len(stats.class_total) >= cap:
            stats.classes_capped = True
            return
        stats.class_total[label] = stats.class_total.get(label, 0) + int(totals[code])
        stats.class_missing[label] = stats.class_missing.get(label, 0) + int(
            missing[code]
        )


def _bump(
    store: dict, key: Any, amount: int, cap: int, stats: MissingnessStats
) -> None:
    if key not in store and len(store) >= cap:
        stats.group_too_many = True
        return
    store[key] = store.get(key, 0) + amount


def stats_from_frame(
    df: pd.DataFrame,
    target: str,
    *,
    test: pd.DataFrame | None = None,
    group: str | None = None,
) -> MissingnessStats:
    """Accumulate the counts for an in-memory frame (and optional test frame)."""
    stats = MissingnessStats()
    stats.add_frame(df, target=target, group=group, role="train")
    distinct = {
        str(name): _nunique(df[name], ~df[name].isna().to_numpy())
        for name in df.columns
        if name != target and name != group
    }
    target_distinct = (
        _nunique(df[target], df[target].notna().to_numpy())
        if target in df.columns
        else 0
    )
    stats.apply_distinct(distinct, target_distinct)
    if test is not None:
        stats.add_frame(test, target=target, group=group, role="test")
    return stats.finish()


def _safe(value: Any) -> str:
    text = " ".join(str(value).split())
    return text[:_SAFE_LIMIT]


def _two_proportion_z(m1: int, n1: int, m2: int, n2: int) -> float:
    if n1 <= 0 or n2 <= 0:
        return 0.0
    p1, p2 = m1 / n1, m2 / n2
    pooled = (m1 + m2) / (n1 + n2)
    variance = pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2)
    if variance <= 0:
        return 0.0 if p1 == p2 else math.inf
    return abs(p1 - p2) / math.sqrt(variance)


def _skip_reason(stats: ColumnStats, settings: MissingnessSettings) -> str | None:
    if stats.missing == 0:
        return "no_missing"
    if stats.present == 0:
        return "all_missing"
    if stats.distinct >= 0 and stats.distinct <= 1:
        return "constant"
    if stats.missing < settings.min_missing:
        return "too_few_missing"
    if stats.present < settings.min_group_rows:
        return "too_few_present"
    return None


def _finding(
    kind: str,
    severity: str,
    column: Any,
    detail: str,
    *,
    source: str,
    description: str,
    observed: str,
    expected: str,
) -> Finding:
    location = _safe(column)
    return Finding(
        severity,
        kind,
        str(column),
        detail,
        evidence=(
            Evidence(
                source=source,
                kind="statistic",
                description=description,
                location=location or None,
                observed=observed,
                expected=expected,
            ),
        ),
    )


def _sorted_class_keys(stats: ColumnStats) -> list[str]:
    try:
        return sorted(stats.class_total)
    except TypeError:  # pragma: no cover - mixed class types
        return list(stats.class_total)


def _target_findings(
    stats: MissingnessStats,
    features: list[str],
    settings: MissingnessSettings,
    skipped: dict[str, int],
) -> tuple[list[Finding], bool]:
    if stats.target_rows < settings.min_rows:
        skipped["target_too_few_rows"] = skipped.get("target_too_few_rows", 0) + 1
        return [], False
    numeric = stats.numeric_target
    findings: list[Finding] = []
    for name in features:
        column = stats.column(name)
        reason = _skip_reason(column, settings)
        if reason is not None:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        rows = column.target_missing + column.target_present
        if column.target_missing < settings.min_missing:
            skipped["too_few_missing"] = skipped.get("too_few_missing", 0) + 1
            continue
        if numeric:
            if rows and column.target_min == column.target_max:
                skipped["target_constant"] = skipped.get("target_constant", 0) + 1
                continue
            mean = (column.target_sum_usable / rows) if rows else 0.0
            n_missing = column.target_missing
            n_present = column.target_present
            if rows == 0 or n_missing == 0 or n_present == 0:
                continue
            centered = column.target_sum2_usable - rows * mean * mean
            denominator = (n_missing * n_present / rows) * centered
            if denominator <= 0:
                skipped["target_constant"] = skipped.get("target_constant", 0) + 1
                continue
            mean_missing = column.target_sum_missing / n_missing
            mean_present = column.target_sum_present / n_present
            correlation = float(
                n_missing * (mean_missing - mean) / math.sqrt(denominator)
            )
            if (
                not np.isfinite(correlation)
                or abs(correlation) < settings.min_correlation
            ):
                continue
            kind = "missingness_target_signal"
            findings.append(
                _finding(
                    kind,
                    "medium",
                    name,
                    f"missingness is associated with the target (point-biserial "
                    f"r={correlation:.2f}); a missing-value indicator may encode "
                    f"information that is unavailable at prediction time",
                    source="data",
                    description="missingness is correlated with the numeric target",
                    observed=(
                        f"r={correlation:.2f}; target mean {mean_missing:.3f} when "
                        f"missing vs {mean_present:.3f} when present; "
                        f"{n_missing} of {rows} rows missing"
                    ),
                    expected=(
                        f"|r| < {settings.min_correlation:.2f} and no target "
                        "association"
                    ),
                )
            )
            continue

        if column.classes_capped:
            skipped["target_classes_too_many"] = (
                skipped.get("target_classes_too_many", 0) + 1
            )
            continue
        rates: list[tuple[int, int, float]] = []
        for key in _sorted_class_keys(column):
            size = column.class_total[key]
            if size < settings.min_group_rows:
                continue
            missing = column.class_missing.get(key, 0)
            rates.append((missing, size, missing / size))
        if len(rates) < 2:
            skipped["target_classes_too_small"] = (
                skipped.get("target_classes_too_small", 0) + 1
            )
            continue
        rates.sort(key=lambda item: item[2])
        low, high = rates[0], rates[-1]
        delta = high[2] - low[2]
        z = _two_proportion_z(high[0], high[1], low[0], low[1])
        if delta < settings.min_rate_delta or z < MIN_Z:
            continue
        kind = "missingness_target_signal"
        findings.append(
            _finding(
                kind,
                "medium",
                name,
                f"missingness differs across target classes ({low[2]:.1%} vs "
                f"{high[2]:.1%}, delta {delta:.1%}); a missing-value indicator may "
                f"encode the target, so check whether the value is missing because "
                f"of the outcome or the labelling process",
                source="data",
                description="missingness differs across target classes",
                observed=(
                    f"missing rate {low[2]:.1%} vs {high[2]:.1%} across target "
                    f"classes (delta {delta:.1%}, z={z:.1f}); "
                    f"{column.target_missing} of {rows} rows missing"
                ),
                expected=(
                    f"missing-rate difference < {settings.min_rate_delta:.0%} "
                    f"and z < {MIN_Z:g}"
                ),
            )
        )
    return findings, True


def _split_findings(
    stats: MissingnessStats,
    target: str,
    group: str | None,
    settings: MissingnessSettings,
    skipped: dict[str, int],
) -> list[Finding]:
    findings: list[Finding] = []
    for column, (
        left_missing,
        left_rows,
        right_missing,
        right_rows,
    ) in stats.split.items():
        if column == target or column == group:
            continue
        if left_rows < settings.min_group_rows or right_rows < settings.min_group_rows:
            skipped["split_too_small"] = skipped.get("split_too_small", 0) + 1
            continue
        rate_train = left_missing / left_rows if left_rows else 0.0
        rate_test = right_missing / right_rows if right_rows else 0.0
        delta = abs(rate_train - rate_test)
        missing_total = left_missing + right_missing
        populated = max(left_rows - left_missing, right_rows - right_missing)
        complete_shift = (
            (rate_train == 1.0 and rate_test == 0.0)
            or (rate_train == 0.0 and rate_test == 1.0)
        ) and populated >= settings.min_missing
        if not complete_shift and (
            delta < settings.min_rate_delta or missing_total < settings.min_missing
        ):
            continue
        z = _two_proportion_z(left_missing, left_rows, right_missing, right_rows)
        if not complete_shift and z < MIN_Z:
            continue
        observed = f"train {rate_train:.1%} missing vs test {rate_test:.1%} missing" + (
            "; one split has no values at all"
            if complete_shift
            else f" (delta {delta:.1%}, z={z:.1f})"
        )
        kind = "missingness_split_shift"
        findings.append(
            _finding(
                kind,
                "medium",
                column,
                f"missingness differs between train ({rate_train:.1%}) and test "
                f"({rate_test:.1%}); if the split is random this suggests a "
                f"collection or join difference, and a missing indicator may behave "
                f"differently in production",
                source="split",
                description="missingness differs between the train and test splits",
                observed=observed,
                expected=(
                    f"missing-rate difference < {settings.min_rate_delta:.0%} "
                    f"and z < {MIN_Z:g}"
                ),
            )
        )
    return findings


def _group_findings(
    stats: MissingnessStats,
    features: list[str],
    group: Any,
    settings: MissingnessSettings,
    skipped: dict[str, int],
) -> list[Finding]:
    if stats.group_too_many:
        skipped["too_many_groups"] = skipped.get("too_many_groups", 0) + 1
        return []
    sizes = stats.group_sizes
    if not sizes or len(sizes) < 2:
        skipped["group_too_few_groups"] = skipped.get("group_too_few_groups", 0) + 1
        return []
    try:
        ordered = sorted(sizes)
    except TypeError:  # pragma: no cover - mixed group types
        ordered = list(sizes)
    qualifying = [value for value in ordered if sizes[value] >= settings.min_group_rows]
    if len(qualifying) < 2:
        skipped["group_too_small"] = skipped.get("group_too_small", 0) + 1
        return []
    if len(qualifying) > MAX_GROUPS:
        skipped["too_many_groups"] = skipped.get("too_many_groups", 0) + 1
        return []
    rows = stats.group_rows
    findings: list[Finding] = []
    for name in features:
        column = stats.column(name)
        reason = _skip_reason(column, settings)
        if reason is not None:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        missing_total = sum(column.group_missing.get(code, 0) for code in sizes)
        if missing_total < settings.min_missing:
            skipped["too_few_missing"] = skipped.get("too_few_missing", 0) + 1
            continue
        best: tuple[float, float, float, float, int] | None = None
        for code in qualifying:
            size = sizes[code]
            missing = column.group_missing.get(code, 0)
            rest_size = rows - size
            if rest_size <= 0:
                continue
            rest_missing = missing_total - missing
            delta = abs(missing / size - rest_missing / rest_size)
            z = _two_proportion_z(missing, size, rest_missing, rest_size)
            if delta < settings.min_group_delta or z < MIN_Z:
                continue
            candidate = (
                delta,
                z,
                missing / size,
                rest_missing / rest_size,
                len(qualifying),
            )
            if best is None or candidate[:2] > best[:2]:
                best = candidate
        if best is None:
            continue
        delta, z, rate_group, rate_rest, groups_checked = best
        kind = "missingness_group_signal"
        findings.append(
            _finding(
                kind,
                "low",
                name,
                f"missingness differs across {group} values "
                f"({rate_group:.1%} vs {rate_rest:.1%}); group membership may "
                f"determine whether a value is recorded. Group identifiers are not "
                f"included in this report",
                source="data",
                description="missingness is associated with entity/group membership",
                observed=(
                    f"{groups_checked} groups checked; missing rate differs by "
                    f"{delta:.1%} from the rest (z={z:.1f})"
                ),
                expected=(
                    f"group missing-rate difference < {settings.min_group_delta:.0%} "
                    f"and z < {MIN_Z:g}"
                ),
            )
        )
    return findings


def report_from_stats(
    stats: MissingnessStats, settings: MissingnessSettings | None = None
) -> MissingnessReport:
    """Apply the thresholds to accumulated counts; never mutates the stats."""
    settings = settings or DEFAULT_SETTINGS
    rows = stats.rows
    split_checked = stats.test_seen
    group_checked = stats.group_present
    if not settings.enabled:
        return MissingnessReport(
            "disabled", rows, split_checked=split_checked, group_checked=group_checked
        )
    if not stats.target_present:
        return MissingnessReport(
            "no_target", rows, split_checked=split_checked, group_checked=group_checked
        )
    if rows < settings.min_rows:
        return MissingnessReport(
            "insufficient_data",
            rows,
            split_checked=split_checked,
            group_checked=group_checked,
            skipped={"dataset_too_small": 1},
        )
    features = [
        name for name in stats.columns if name != stats.target and name != stats.group
    ]
    skipped: dict[str, int] = {}
    findings: list[Finding] = []
    target_found, target_checked = _target_findings(stats, features, settings, skipped)
    findings.extend(target_found)
    if split_checked:
        findings.extend(
            _split_findings(stats, stats.target or "", stats.group, settings, skipped)
        )
    if group_checked:
        findings.extend(
            _group_findings(stats, features, stats.group, settings, skipped)
        )
    return MissingnessReport(
        "ok",
        rows,
        findings=tuple(findings),
        checked_columns=len(features),
        target_checked=target_checked,
        split_checked=split_checked,
        group_checked=group_checked,
        skipped=skipped,
    )


def audit_missingness(
    df: pd.DataFrame,
    target: str,
    *,
    test: pd.DataFrame | None = None,
    group: str | None = None,
    settings: MissingnessSettings | None = None,
) -> MissingnessReport:
    """Run the conservative missingness audit; never mutates ``df`` or ``test``."""
    return report_from_stats(
        stats_from_frame(df, target, test=test, group=group), settings
    )
