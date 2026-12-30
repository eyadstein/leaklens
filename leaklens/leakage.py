from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .evidence import Evidence, coerce_evidence
from .fingerprint import fingerprint_for

# A numeric column must carry one of these words to be read as an identifier.
ID_NAME = re.compile(
    r"(^|[^a-z])(id|uuid|guid|key|index|idx|row)([^a-z]|$)", re.IGNORECASE
)

# The one severity vocabulary: the report-1 enum, the score weights and the
# exit gate all read it, so an unknown value is refused at construction.
SEVERITY_WEIGHTS = {"high": 35, "medium": 15, "low": 5}


@dataclass
class Finding:
    severity: str
    kind: str
    column: str
    detail: str
    evidence: tuple[Evidence, ...] = ()
    stable_key: str | None = None
    diagnostic: bool = False

    def __post_init__(self) -> None:
        self.evidence = coerce_evidence(self.evidence)
        if not isinstance(self.severity, str) or self.severity not in SEVERITY_WEIGHTS:
            raise ValueError("severity must be one of high, medium or low")
        if type(self.diagnostic) is not bool:
            raise TypeError("diagnostic must be a bool")
        if self.stable_key is not None:
            if not isinstance(self.stable_key, str):
                raise TypeError("stable_key must be a string or None")
            if len(self.stable_key) > 200 or any(
                ord(ch) < 32 or ord(ch) == 127 for ch in self.stable_key
            ):
                raise ValueError("stable_key is not a valid stable identifier")

    @property
    def fingerprint(self) -> str:
        """Stable identity for the logical finding (versioned SHA-256)."""
        return fingerprint_for(self)

    def to_dict(self, root: str | Path | None = None) -> dict:
        """Backward-compatible JSON payload; evidence and fingerprint are additive."""
        payload = {
            "severity": self.severity,
            "kind": self.kind,
            "column": self.column,
            "detail": self.detail,
            "evidence": [item.to_dict() for item in self.evidence],
            "fingerprint": fingerprint_for(self, root=root),
        }
        if self.diagnostic:
            payload["diagnostic"] = True
        return payload


def _encode(s: pd.Series) -> np.ndarray:
    if s.dtype.kind in "biuf":
        fill = s.median() if s.notna().any() else 0.0
        return s.astype(float).fillna(fill).to_numpy().reshape(-1, 1)
    return s.astype("category").cat.codes.to_numpy().astype(float).reshape(-1, 1)


def normalized_labels(series: pd.Series) -> pd.Series:
    """Label text used only to decide whether two labels conflict.

    Surrounding whitespace and a trailing full stop are formatting, not class
    identity, so ``">50K."`` and ``">50K"`` name the same class.  Case, internal
    spacing and numeric formatting are preserved: merging those could hide a
    genuinely different class.
    """
    return series.astype(str).str.strip().str.rstrip(".")


class _SkippedType:
    """Sentinel marking a column that could not be cross-validated."""

    __slots__ = ()


_SKIPPED = _SkippedType()


def single_feature_leaks(df, target, threshold=0.95, max_rows=20000, seed=0):
    d = df[df[target].notna()]
    if len(d) > max_rows:
        d = d.sample(max_rows, random_state=seed)
    y_raw = d[target]
    clf = y_raw.dtype.kind not in "iuf" or y_raw.nunique() <= 20
    if clf:
        y = y_raw.astype("category").cat.codes.to_numpy()
        scoring = "roc_auc" if len(np.unique(y)) == 2 else "balanced_accuracy"
        make = lambda: DecisionTreeClassifier(max_depth=4, random_state=seed)
    else:
        y = y_raw.astype(float).to_numpy()
        scoring = "r2"
        make = lambda: DecisionTreeRegressor(max_depth=4, random_state=seed)
    out = []
    for c in d.columns:
        if c == target:
            continue
        try:
            sc = float(
                cross_val_score(make(), _encode(d[c]), y, cv=5, scoring=scoring).mean()
            )
        except Exception:  # noqa: BLE001 - a column that cannot be cross-validated is skipped below
            sc = _SKIPPED
        if sc is _SKIPPED:
            continue
        if sc >= threshold:
            sev = "high"
        elif sc >= threshold - 0.1:
            sev = "medium"
        else:
            continue
        out.append(
            Finding(
                sev,
                "target_leakage",
                c,
                f"alone predicts target ({scoring}={sc:.3f})",
                evidence=(
                    Evidence(
                        source="data",
                        kind="statistic",
                        description=(
                            "one feature predicts the target at or above the "
                            "leakage threshold"
                        ),
                        location=c,
                        observed=f"{scoring}={sc:.3f}",
                        expected=f"{scoring} < {threshold:.3f}",
                    ),
                ),
            )
        )
    return out


def id_like_finding(column, ratio, numeric: bool, threshold_ratio: float = 0.98):
    """The one id_like finding, shared by the in-memory and scale engines."""
    evidence = (
        "identifier-like name and one value per row" if numeric else "one value per row"
    )
    return Finding(
        "medium",
        "id_like",
        column,
        f"{ratio:.1%} unique values; {evidence}",
        evidence=(
            Evidence(
                source="data",
                kind="statistic",
                description=(
                    "a column has a distinct value for nearly every "
                    "row and an identifier-like role"
                ),
                location=column,
                observed=f"{ratio:.1%} unique values",
                expected=(f"below {threshold_ratio:.0%} unique values for a feature"),
            ),
        ),
    )


def categorical_target_finding(column, gain, n_unique, rows):
    """The one categorical_target_leakage finding, shared by both engines."""
    return Finding(
        "high" if gain >= 0.9 else "medium",
        "categorical_target_leakage",
        column,
        f"category almost determines target (entropy reduction={gain:.2f}, "
        f"{n_unique} categories in {rows} rows); the column likely encodes the target",
        evidence=(
            Evidence(
                source="data",
                kind="statistic",
                description="a categorical column almost determines the target",
                location=column,
                observed=(
                    f"entropy reduction {gain:.2f} across {n_unique} "
                    f"categories in {rows} rows"
                ),
                expected="entropy reduction below 0.80 for a feature",
            ),
        ),
    )


def split_overlap_finding(shared, test_rows):
    return Finding(
        "high",
        "split_overlap",
        "*",
        f"{shared} test rows ({shared / test_rows:.1%}) also appear in train",
        evidence=(
            Evidence(
                source="split",
                kind="overlap",
                description="test rows are exact duplicates of train rows",
                observed=f"{shared} of {test_rows} test rows shared",
                expected="0 shared rows",
            ),
        ),
    )


def temporal_overlap_finding(time_col, train_max, test_min):
    return Finding(
        "high",
        "temporal_leakage",
        time_col,
        f"train extends to {train_max} but test starts {test_min}",
        evidence=(
            Evidence(
                source="split",
                kind="ordering",
                description=("the training window ends after the test window starts"),
                location=time_col,
                observed="max(train time) > min(test time)",
                expected="max(train time) <= min(test time)",
            ),
        ),
    )


def dtype_drift_finding(column, train_dtype, test_dtype):
    """One shared column whose dtype differs between the two frames."""
    return Finding(
        "low",
        "dtype_drift",
        column,
        f"dtype {train_dtype} in train but {test_dtype} in test",
        evidence=(
            Evidence(
                source="split",
                kind="statistic",
                description="a shared column has a different dtype in train and test",
                location=column,
                observed=f"train={train_dtype}, test={test_dtype}",
                expected="the same dtype in both splits",
            ),
        ),
        diagnostic=True,
    )


def _dtype_family(dtype) -> str:
    """Collapse numeric dtypes into one family; keep other dtypes as written."""
    try:
        if pd.api.types.is_bool_dtype(dtype):
            return "bool"
        if pd.api.types.is_numeric_dtype(dtype):
            return "numeric"
    except (TypeError, ValueError):
        pass
    return str(dtype)


def dtype_drift_types(columns, train_dtypes, test_columns, test_dtypes):
    """Dtype-drift findings from column-name and dtype-string sequences."""
    test = {str(name): str(dtype) for name, dtype in zip(test_columns, test_dtypes)}
    out = []
    for name, dtype in zip(columns, train_dtypes):
        key = str(name)
        if key not in test:
            continue
        train_text = str(dtype)
        test_text = test[key]
        if _dtype_family(train_text) != _dtype_family(test_text):
            out.append(dtype_drift_finding(key, train_text, test_text))
    return out


def dtype_drift(train, test):
    """Report shared columns whose dtype differs between train and test.

    Findings are diagnostics: they never change the trust score or exit gate.
    Identical dtypes produce no finding. All numeric dtypes are one accepted
    family, so int64 vs int32 and numeric widening (for example int64 vs
    float64) are out of scope and produce no finding. A numeric column that
    arrives as object, or any other non-equivalent dtype pair, is reported with
    both dtype strings; values are never coerced.
    """
    return dtype_drift_types(train.columns, train.dtypes, test.columns, test.dtypes)


def group_risk_finding(group_col, share):
    return Finding(
        "medium",
        "group_leakage_risk",
        group_col,
        f"{share:.0%} of rows share a {group_col} with other rows; a random split leaks entities, split by group",
        evidence=(
            Evidence(
                source="data",
                kind="statistic",
                description=(
                    "most rows share a group identifier with other rows, so a "
                    "random split can place one entity on both sides"
                ),
                location=group_col,
                observed=f"{share:.0%} of rows share a {group_col} with other rows",
                expected="below 50% of rows sharing a group",
            ),
        ),
    )


def group_overlap_finding(group_col, shared_groups, affected, test_rows):
    return Finding(
        "high",
        "group_overlap",
        group_col,
        f"{shared_groups} {group_col} values in both splits ({affected / test_rows:.1%} of test rows)",
        evidence=(
            Evidence(
                source="split",
                kind="overlap",
                description=(
                    "group identifiers occur in both splits, so a model can "
                    "memorise the same entity"
                ),
                location=group_col,
                observed=f"{shared_groups} shared groups; {affected} affected test rows",
                expected="0 shared groups",
            ),
        ),
    )


def feature_overlap_finding(
    *, shared, examined, total_test, total_train, sampled, conflicts
):
    """The feature_overlap finding for both the sampled and exact paths."""
    rows = "row" if shared == 1 else "rows"
    if conflicts:
        cro = "row" if conflicts == 1 else "rows"
        lead = (
            f"{conflicts} test {cro} in a {examined}-row sample of {total_test} rows"
            if sampled
            else f"{conflicts} test {cro}"
        )
        return Finding(
            "high",
            "feature_overlap",
            "*",
            f"{lead} share a feature vector with train rows but "
            f"carry a different label; duplicate samples with conflicting labels "
            f"leak across the split",
            evidence=(
                Evidence(
                    source="split",
                    kind="overlap",
                    description=(
                        "test rows share a feature vector with train rows but "
                        "carry a different label"
                    ),
                    observed=lead,
                    expected="no shared feature vectors across the split",
                ),
            ),
        )
    if sampled:
        detail = (
            f"{shared} of the {examined} test rows examined share an identical "
            f"feature vector with train rows (a deterministic sample of "
            f"{total_test} test and {total_train} train rows; the label column is "
            f"ignored); deduplicate before splitting"
        )
    else:
        detail = (
            f"{shared} test {rows} ({shared / examined:.1%}) share an identical "
            f"feature vector with train rows (the label column is ignored); "
            f"deduplicate before splitting"
        )
    return Finding(
        "medium",
        "feature_overlap",
        "*",
        detail,
        evidence=(
            Evidence(
                source="split",
                kind="overlap",
                description=(
                    "test rows share an identical feature vector with train rows"
                ),
                observed=(
                    f"{shared} of {examined} examined test rows"
                    + (" (deterministic sample)" if sampled else "")
                ),
                expected="no identical feature vectors across the split",
            ),
        ),
    )


def near_duplicate_finding(*, matches, examined, total_test, total_train, sampled):
    if sampled:
        detail = (
            f"{matches} of the {examined} test rows examined match a train row after "
            f"case/whitespace normalisation and rounding numbers to 4 decimals (a "
            f"deterministic sample of {total_test} test and {total_train} train "
            f"rows); check for near-duplicate samples before splitting"
        )
        observed = f"{matches} of {examined} examined test rows matched ({total_test} declared)"
    else:
        detail = (
            f"{matches} test rows ({matches / examined:.1%}) match a train row after "
            f"case/whitespace normalisation and rounding numbers to 4 decimals; "
            f"check for near-duplicate samples before splitting"
        )
        observed = f"{matches} of {examined} test rows matched"
    return Finding(
        "medium",
        "near_duplicate_overlap",
        "*",
        detail,
        evidence=(
            Evidence(
                source="split",
                kind="duplicate",
                description=(
                    "test rows match train rows after case/whitespace and "
                    "numeric normalisation"
                ),
                observed=observed,
                expected="0 matches after normalisation",
            ),
        ),
    )


def id_like(df, target, ratio=0.98, exclude=()):
    """Near-unique columns that behave like a per-row identifier.

    String columns are reported on uniqueness alone: identifiers there rarely
    have a predictable name. A numeric column is only reported when its name
    says identifier (`*_id`, `uuid`, `key`, `index`, `row`, ...): a unique
    measurement or a timestamp is a feature, not an identifier. Known
    limitation: a numeric identifier with an uninformative name (e.g.
    `customer`) is not reported here; single_feature_leaks still catches it
    when it predicts the target.

    ``exclude`` holds columns the caller has already given a role (the declared
    time column): a string timestamp is unique per row by nature, so flagging it
    as an identifier is noise rather than evidence.
    """
    out = []
    if len(df) < 50:
        return out
    skip = set(exclude)
    for c in df.columns:
        if c == target or c in skip:
            continue
        kind = df[c].dtype.kind
        if kind not in "OSUiuf":
            continue
        numeric = kind in "iuf"
        if numeric and not ID_NAME.search(str(c)):
            continue
        r = df[c].nunique(dropna=True) / len(df)
        if r >= ratio:
            out.append(id_like_finding(c, r, numeric, ratio))
    return out


def split_overlap(train, test):
    cols = [c for c in train.columns if c in test.columns]
    a = set(pd.util.hash_pandas_object(train[cols], index=False))
    n = int(pd.util.hash_pandas_object(test[cols], index=False).isin(a).sum())
    if n == 0:
        return []
    return [split_overlap_finding(n, len(test))]


def _renders_naive(series):
    """True when no parseable value in the column carries a UTC offset."""
    try:
        parsed = pd.to_datetime(series, errors="coerce")
    except (TypeError, ValueError):
        # Mixed offsets: keep the explicit UTC offset in rendered output.
        return False
    return getattr(parsed.dtype, "tz", None) is None


def temporal_extents(train, test, time_col):
    """Latest train and earliest test timestamp as UTC, or None when unusable.

    Timestamps are UTC-normalised so an export that mixes timezone-aware and
    naive values stays comparable. Naive values are interpreted as UTC. The
    third element is True when neither column carries an offset, so callers
    keep rendering the offset-free text they always have.
    """
    a = pd.to_datetime(train[time_col], errors="coerce", utc=True)
    b = pd.to_datetime(test[time_col], errors="coerce", utc=True)
    naive = _renders_naive(train[time_col]) and _renders_naive(test[time_col])
    train_max = a.max()
    test_min = b.min()
    if naive:
        if pd.notna(train_max):
            train_max = train_max.tz_localize(None)
        if pd.notna(test_min):
            test_min = test_min.tz_localize(None)
    return (
        train_max if pd.notna(train_max) else None,
        test_min if pd.notna(test_min) else None,
        naive,
    )


def temporal_overlap(train, test, time_col):
    a, b, _ = temporal_extents(train, test, time_col)
    if a is not None and b is not None and a > b:
        return [temporal_overlap_finding(time_col, a, b)]
    return []


def categorical_target_leaks(df, target, threshold=0.95, min_rows=50):
    """High-cardinality categorical columns that encode the target.

    Distinct from id_like (which checks uniqueness ratio >=0.98): this checks
    whether knowing the category alone determines (or strongly predicts) the
    target via conditional-entropy reduction. A column is flagged when each
    category is near-pure w.r.t. the target while having many categories.
    Requires >=50 rows to avoid small-sample false positives.
    """
    out = []
    if len(df) < min_rows or target not in df.columns:
        return out
    y = df[target].astype("category").cat.codes
    y_counts = y.value_counts(normalize=True)
    if len(y_counts) < 2:
        return out
    base_entropy = float(-(y_counts * np.log(y_counts)).sum())
    if base_entropy == 0:
        return out
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        # Only categorical/object/string columns with many categories qualify.
        if s.dtype.kind not in "OSU" and str(s.dtype) not in ("category", "object"):
            continue
        n_unique = s.nunique(dropna=True)
        # High cardinality: at least 10 categories, but not so many it's an ID
        # (id_like handles the >=98% uniqueness case; require <= 50% unique ratio).
        if n_unique < 10 or n_unique / max(len(df), 1) > 0.5:
            continue
        codes = s.astype("category").cat.codes
        if codes.min() < 0:
            continue
        # Conditional entropy H(Y|X)
        cond = 0.0
        sizes = codes.value_counts()
        for code, count in sizes.items():
            mask = codes == code
            yy = y[mask]
            yc = yy.value_counts(normalize=True)
            cond += (count / len(df)) * float(-(yc * np.log(yc)).sum())
        gain = 1.0 - (cond / base_entropy)
        if gain < 0.8:
            continue
        out.append(categorical_target_finding(c, gain, n_unique, len(df)))
    return out


def _floats(series) -> np.ndarray:
    """Finite-friendly float view, including pandas nullable integer dtypes."""
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.astype("Float64").to_numpy(dtype="float64", na_value=np.nan)


def _pair_expressions(a, b):
    """The bounded arithmetic shapes checked for one column pair."""
    yield "+", a + b
    yield "-", a - b
    yield "-", b - a
    yield "*", a * b
    if np.all(b != 0):
        yield "/", a / b
    if np.all(a != 0):
        yield "/", b / a


def target_composition_leaks(
    df,
    target,
    max_rows=20000,
    seed=0,
    max_columns=32,
    min_rows=50,
):
    """A numeric target reproduced by one +, -, * or / of two features.

    This is a statistical check, not a proof. A match on (almost) every row is
    what a target derived from features looks like: ``cnt = casual +
    registered`` in the Bike Sharing dataset. A pair that is legitimate because
    both columns are known before the outcome is reported too, so the finding
    says "reproduces", not "leaks". Weighted sums, three-column combinations,
    expressions that reuse one column twice (``target = 2*a`` or ``a*a``) and
    learned expressions are deliberately out of scope: they cannot be told
    apart from a strong regression fit without claiming more than a
    cross-validated score can prove. Bounded to 32 candidate columns, a
    20,000-row sample and six expressions per pair, so the cost stays linear in
    rows and quadratic in the column cap.
    """
    target_series = df[target] if target in df.columns else None
    if (
        not isinstance(target_series, pd.Series)
        or target_series.dtype.kind not in "biuf"
    ):
        return []
    d = df[df[target].notna()]
    if len(d) > max_rows:
        d = d.sample(max_rows, random_state=seed)
    if d[target].nunique() < 2:
        return []
    t_all = _floats(d[target])
    candidates = []
    for column in d.columns:
        if column == target:
            continue
        series = d[column]
        if not isinstance(series, pd.Series):
            continue
        if series.dtype.kind not in "biuf" or series.nunique(dropna=True) < 2:
            continue
        candidates.append(column)
        if len(candidates) >= max_columns:
            break
    if len(candidates) < 2:
        return []
    finite = t_all[np.isfinite(t_all)]
    if len(finite) < min_rows:
        return []
    exact_tol = 1e-12 * max(1.0, float(np.abs(finite).max()))
    # float32 columns carry ~1e-7 relative rounding, so the float64 tolerance
    # would demote an exact float32 composition to medium, which no gate fails.
    if any(str(d[c].dtype).lower() == "float32" for c in [target, *candidates]):
        exact_tol = 1e-6 * max(1.0, float(np.abs(finite).max()))
    # A target recorded on a 1, 0.1, 0.01 or 0.001 grid: a residual below half a
    # grid unit is rounding, not a different value. The 2%-of-IQR tier alone
    # misses a coarsely rounded ratio whose IQR is small.
    half_step = None
    with np.errstate(over="ignore", invalid="ignore"):
        for digits in range(4):
            scale = 10.0**digits
            if np.all(np.abs(finite * scale - np.round(finite * scale)) <= 1e-6):
                half_step = 0.5 / scale
                break
    out = []
    for index, first in enumerate(candidates):
        a_all = _floats(d[first])
        for second in candidates[index + 1 :]:
            b_all = _floats(d[second])
            keep = np.isfinite(a_all) & np.isfinite(b_all) & np.isfinite(t_all)
            if int(keep.sum()) < min_rows:
                continue
            t, a, b = t_all[keep], a_all[keep], b_all[keep]
            q75, q25 = np.percentile(t, [75, 25])
            spread = float(q75 - q25)
            for symbol, values in _pair_expressions(a, b):
                with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                    values = np.asarray(values, dtype="float64")
                if not np.all(np.isfinite(values)):
                    continue
                residual = np.abs(t - values)
                worst = float(residual.max())
                rows = len(t)
                within = int((residual <= exact_tol).sum())
                if within / rows >= 0.999:
                    severity = "high"
                    detail = (
                        f"target is reproduced by {first} {symbol} {second} on "
                        f"{within} of {rows} rows (max residual {worst:.3g}); the "
                        "target may be derived from these features"
                    )
                    observed = (
                        f"{within}/{rows} rows within tolerance; "
                        f"max |target - ({first} {symbol} {second})| = {worst:.3g}"
                    )
                elif half_step is not None and worst <= half_step:
                    severity = "medium"
                    detail = (
                        f"target is reproduced by {first} {symbol} {second} to "
                        f"within rounding on {rows} rows (max residual {worst:.3g})"
                    )
                    observed = (
                        f"max |target - ({first} {symbol} {second})| = {worst:.3g}, "
                        f"target on a {2 * half_step:g} grid"
                    )
                elif spread > 0 and worst <= 0.02 * spread:
                    severity = "medium"
                    detail = (
                        f"target is reproduced by {first} {symbol} {second} to "
                        f"within {worst / spread * 100:.3g}% of its interquartile "
                        f"range on {rows} rows"
                    )
                    observed = (
                        f"max |target - ({first} {symbol} {second})| = {worst:.3g} "
                        f"over {rows} rows, within 2% of the target IQR"
                    )
                else:
                    continue
                label = f"{first} {symbol} {second}"
                out.append(
                    Finding(
                        severity,
                        "target_composition",
                        label,
                        detail,
                        evidence=(
                            Evidence(
                                source="data",
                                kind="statistic",
                                description=(
                                    "one arithmetic expression of two features "
                                    "reproduces the target"
                                ),
                                location=label,
                                observed=observed,
                                expected="no arithmetic reconstruction of the target",
                            ),
                        ),
                    )
                )
                break
    return out


def scan(df, target, threshold=0.95, exclude=()):
    return (
        single_feature_leaks(df, target, threshold)
        + id_like(df, target, exclude=exclude)
        + categorical_target_leaks(df, target)
        + target_composition_leaks(df, target)
    )


def score(findings) -> int:
    """Trust score; opt-in diagnostics never count against it.

    A :class:`Finding` cannot carry an unknown severity (``__post_init__``
    refuses it), so the fallback only guards duck-typed findings from other code.
    """
    return max(
        0,
        100
        - sum(
            SEVERITY_WEIGHTS.get(f.severity, 0)
            for f in findings
            if not getattr(f, "diagnostic", False)
        ),
    )


def group_risk(df, group_col):
    if group_col not in df.columns:
        return [
            Finding(
                "low",
                "group_missing",
                group_col,
                "group column not found",
                evidence=(
                    Evidence(
                        source="data",
                        kind="pattern",
                        description=(
                            "the requested group column is absent, so entity "
                            "overlap cannot be checked"
                        ),
                        location=group_col,
                        observed="column not found",
                        expected="the named group column exists",
                    ),
                ),
            )
        ]
    sizes = df.groupby(group_col).size()
    share = float(sizes[sizes > 1].sum() / max(len(df), 1))
    if share < 0.5:
        return []
    return [group_risk_finding(group_col, share)]


def group_overlap(train, test, group_col):
    if group_col not in train.columns or group_col not in test.columns:
        return []
    shared = set(train[group_col].dropna()) & set(test[group_col].dropna())
    if not shared:
        return []
    n = int(test[group_col].isin(shared).sum())
    return [group_overlap_finding(group_col, len(shared), n, len(test))]


def _bounded_pair(train, test, max_rows):
    """Deterministic, bounded copies plus the declared row counts.

    The third value is ``(len(train), len(test))`` before sampling, so a caller
    can say how much of the split it actually examined.
    """
    if max_rows <= 0:
        return None, None, None
    a = train if len(train) <= max_rows else train.sample(max_rows, random_state=0)
    b = test if len(test) <= max_rows else test.sample(max_rows, random_state=0)
    return a.reset_index(drop=True), b.reset_index(drop=True), (len(train), len(test))


def feature_overlap(train, test, target=None, max_rows=50_000):
    """Test rows whose feature vector also appears in train.

    ``split_overlap`` hashes every shared column, including the label.  Rows that
    share features but carry a different label are invisible there, yet they are
    exactly the duplicates that inflate held-out scores (the model has seen the
    features and memorised one of the conflicting labels).
    """
    a, b, totals = _bounded_pair(train, test, max_rows)
    if a is None or b is None or a.empty or b.empty:
        return []
    total_train, total_test = totals
    sampled = len(a) < total_train or len(b) < total_test
    cols = [c for c in a.columns if c in b.columns and c != target]
    if not cols:
        return []
    try:
        left = pd.util.hash_pandas_object(a[cols], index=False)
        right = pd.util.hash_pandas_object(b[cols], index=False)
    except (TypeError, ValueError):
        return []
    overlap = right.isin(set(left))
    n = int(overlap.sum())
    if n == 0:
        return []
    conflicts = 0
    if target is not None and target in a.columns and target in b.columns:
        train_labels = (
            pd.DataFrame(
                {
                    "hash": left.to_numpy(),
                    "label": normalized_labels(a[target]).to_numpy(),
                }
            )
            .groupby("hash")["label"]
            .agg(set)
            .to_dict()
        )
        # An unlabelled row is not evidence of a conflicting label: an empty
        # label column in the test file used to turn every overlap into a
        # conflict and fail the gate.
        labelled = b[target].notna().to_numpy()
        test_labels = (
            pd.DataFrame(
                {
                    "hash": right[overlap & labelled].to_numpy(),
                    "label": normalized_labels(
                        b.loc[overlap & labelled, target]
                    ).to_numpy(),
                }
            )
            .drop_duplicates()
            .itertuples(index=False)
        )
        conflicts = sum(
            1 for h, label in test_labels if label not in train_labels.get(h, set())
        )
    return [
        feature_overlap_finding(
            shared=n,
            examined=len(b),
            total_test=total_test,
            total_train=total_train,
            sampled=sampled,
            conflicts=conflicts,
        )
    ]


def near_duplicate_overlap(train, test, target=None, max_rows=20_000, max_columns=64):
    """Rows that match after case/whitespace normalisation and numeric rounding.

    This is deliberately conservative: it does not claim fuzzy matching, only
    that two rows are identical once text is lower-cased/stripped and numbers
    are rounded to four decimals.  The label column is ignored when ``target``
    is given, because near-duplicates with different labels are the most
    damaging case.  A cheap deterministic sample keeps runtime bounded.
    """
    a, b, totals = _bounded_pair(train, test, max_rows)
    if a is None or b is None or a.empty or b.empty:
        return []
    total_train, total_test = totals
    sampled = len(a) < total_train or len(b) < total_test
    cols = [c for c in a.columns if c in b.columns and c != target]
    if not cols or len(cols) > max_columns:
        return []
    try:
        norm_a = a[cols].copy()
        norm_b = b[cols].copy()
        for c in cols:
            if pd.api.types.is_numeric_dtype(
                norm_a[c]
            ) and pd.api.types.is_numeric_dtype(norm_b[c]):
                norm_a[c] = norm_a[c].round(4)
                norm_b[c] = norm_b[c].round(4)
            else:
                norm_a[c] = norm_a[c].astype(str).str.strip().str.lower()
                norm_b[c] = norm_b[c].astype(str).str.strip().str.lower()
        left = pd.util.hash_pandas_object(norm_a, index=False)
        right = pd.util.hash_pandas_object(norm_b, index=False)
    except (TypeError, ValueError):
        return []
    n = int(right.isin(set(left)).sum())
    if n == 0:
        return []
    return [
        near_duplicate_finding(
            matches=n,
            examined=len(b),
            total_test=total_test,
            total_train=total_train,
            sampled=sampled,
        )
    ]
