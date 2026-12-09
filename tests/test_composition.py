"""Target-composition detection: one arithmetic expression of two features."""

import numpy as np
import pandas as pd
import pytest

from leaklens.cli import main
from leaklens.leakage import scan, score, target_composition_leaks


def frame(**columns):
    return pd.DataFrame(columns)


def base(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "a": rng.integers(0, 100, n),
        "b": rng.integers(0, 100, n),
        "c": rng.integers(0, 100, n),
    }


def found(df, target="target"):
    return [f for f in scan(df, target) if f.kind == "target_composition"]


@pytest.mark.parametrize(
    ("name", "build", "severity"),
    [
        ("add", lambda d, r: d["a"] + d["b"], "high"),
        ("subtract", lambda d, r: d["a"] - d["b"], "high"),
        ("multiply", lambda d, r: d["a"] * d["b"], "high"),
        ("count_total", lambda d, r: d["a"] + d["b"], "high"),
    ],
)
def test_exact_composition_is_high(name, build, severity):
    data = base()
    data["target"] = build(data, None)
    findings = target_composition_leaks(pd.DataFrame(data), "target")
    assert len(findings) == 1, name
    assert findings[0].kind == "target_composition"
    assert findings[0].severity == severity
    assert findings[0].column in {"a + b", "a - b", "a * b"}


def test_division_is_high():
    rng = np.random.default_rng(5)
    a = rng.uniform(1, 10, 300)
    b = rng.uniform(1, 10, 300)
    df = frame(a=a, b=b, c=rng.normal(size=300), target=a / b)
    findings = target_composition_leaks(df, "target")
    assert [f.severity for f in findings] == ["high"]
    assert findings[0].column == "a / b"


def test_rounded_integer_target_is_medium():
    rng = np.random.default_rng(7)
    a = rng.uniform(0, 100, 300)
    b = rng.uniform(0, 100, 300)
    df = frame(a=a, b=b, target=np.round(a + b))
    findings = target_composition_leaks(df, "target")
    assert [f.severity for f in findings] == ["medium"]
    assert "within rounding" in findings[0].detail


def test_small_noise_is_medium():
    rng = np.random.default_rng(11)
    a = rng.uniform(0, 10, 300)
    b = rng.uniform(0, 10, 300)
    df = frame(a=a, b=b, target=a + b + rng.normal(0, 0.01, 300))
    findings = target_composition_leaks(df, "target")
    assert [f.severity for f in findings] == ["medium"]


@pytest.mark.parametrize(
    "name",
    [
        "unrelated_sum",
        "single_correlated",
        "total_is_a_feature",
        "clean_regression",
        "clean_classification",
        "constant_and_missing",
        "duplicate_columns",
        "shuffled_target",
        "one_percent_noise",
        "small_sample",
        "three_components",
    ],
)
def test_legitimate_relationships_are_not_flagged(name):
    rng = np.random.default_rng(13)
    n = 300
    a = rng.uniform(0, 10, n)
    b = rng.uniform(0, 10, n)
    c = rng.uniform(0, 10, n)
    frames = {
        "unrelated_sum": frame(a=a, b=b, c=c, target=rng.uniform(0, 20, n)),
        "single_correlated": frame(a=a, b=b, c=c, target=5 * a + rng.normal(0, 0.5, n)),
        "total_is_a_feature": frame(a=a, b=b, total=a + b, target=rng.normal(0, 1, n)),
        "clean_regression": frame(
            a=a, b=b, c=c, target=3 * a + 2 * c + rng.normal(0, 2, n)
        ),
        "clean_classification": frame(
            a=a, b=b, c=c, target=(a + b > 5 * c).astype(int)
        ),
        "constant_and_missing": frame(
            constant=[7] * n,
            mostly_missing=[np.nan if i % 3 else rng.normal() for i in range(n)],
            a=a,
            b=b,
            target=rng.normal(0, 1, n),
        ),
        "duplicate_columns": frame(
            a=a, a_copy=a, b=b, target=2 * a + rng.normal(0, 1, n)
        ),
        "shuffled_target": frame(
            a=a, b=b, c=c, target=np.random.default_rng(17).permutation(a + b)
        ),
        "one_percent_noise": frame(a=a, b=b, target=a + b + rng.normal(0, 0.05, n)),
        "small_sample": frame(a=a[:12], b=b[:12], target=(a + b)[:12]),
        "three_components": frame(a=a, b=b, c=c, target=a + b + c),
    }
    assert target_composition_leaks(frames[name], "target") == []


def test_wide_dataset_has_no_accidental_pair():
    rng = np.random.default_rng(19)
    data = {f"f{index}": rng.normal(size=400) for index in range(30)}
    data["target"] = rng.normal(size=400)
    assert target_composition_leaks(pd.DataFrame(data), "target") == []


def test_complete_rows_are_used_when_a_component_has_gaps():
    rng = np.random.default_rng(23)
    a = rng.uniform(0, 10, 300)
    b = rng.uniform(0, 10, 300)
    b[rng.random(300) < 0.4] = np.nan
    df = frame(a=a, b=b, target=a + np.nan_to_num(b))
    findings = target_composition_leaks(df, "target")
    assert len(findings) == 1
    assert findings[0].severity == "high"


def test_column_cap_documents_the_bound():
    rng = np.random.default_rng(29)
    data = {f"f{index}": rng.normal(size=200) for index in range(33)}
    data["a"] = rng.uniform(0, 10, 200)
    data["b"] = rng.uniform(0, 10, 200)
    data["target"] = data["a"] + data["b"]
    assert target_composition_leaks(pd.DataFrame(data), "target") == []


def test_target_repetition_in_a_feature_keeps_its_own_kind():
    data = base()
    data["target"] = data["a"] + data["b"]
    data["copy"] = data["target"]
    kinds = {f.kind: f.severity for f in scan(pd.DataFrame(data), "target")}
    assert kinds["target_composition"] == "high"
    assert kinds["target_leakage"] == "high"


def test_scan_reports_bike_style_target_and_the_gate_fails(tmp_path, capsys):
    rng = np.random.default_rng(31)
    n = 120
    casual = rng.integers(0, 50, n)
    registered = rng.integers(0, 50, n)
    df = frame(casual=casual, registered=registered, temp=rng.normal(size=n))
    df["cnt"] = casual + registered
    findings = scan(df, "cnt")
    composition = [f for f in findings if f.kind == "target_composition"]
    assert len(composition) == 1
    assert composition[0].column == "casual + registered"
    assert score(findings) <= 65

    path = tmp_path / "bike.csv"
    df.to_csv(path, index=False)
    assert main([str(path), "--target", "cnt"]) == 1
    assert "target_composition" in capsys.readouterr().out


def test_findings_are_deterministic():
    data = base()
    data["target"] = data["a"] + data["b"]
    df = pd.DataFrame(data)
    first = [f.to_dict() for f in target_composition_leaks(df, "target")]
    second = [f.to_dict() for f in target_composition_leaks(df, "target")]
    assert first == second


def test_non_numeric_target_is_ignored():
    df = frame(a=np.arange(100), b=np.arange(100), label=["x"] * 100)
    assert target_composition_leaks(df, "label") == []


def test_infinite_target_values_do_not_create_a_finding():
    rng = np.random.default_rng(37)
    target = rng.uniform(0, 20, 120)
    target[:5] = np.inf
    df = frame(a=rng.uniform(0, 10, 120), b=rng.uniform(0, 10, 120), target=target)
    assert target_composition_leaks(df, "target") == []


def test_float32_exact_composition_is_high():
    rng = np.random.default_rng(41)
    a = rng.uniform(0, 10, 300).astype("float32")
    b = rng.uniform(0, 10, 300).astype("float32")
    df = frame(a=a, b=b, target=(a + b).astype("float64"))
    findings = target_composition_leaks(df, "target")
    assert [f.severity for f in findings] == ["high"]


def test_tiny_medium_tolerance_is_not_reported_as_zero_percent():
    rng = np.random.default_rng(43)
    a, b = rng.uniform(0, 10, 300), rng.uniform(0, 10, 300)
    df = frame(a=a, b=b, target=a + b + 1e-7)
    findings = target_composition_leaks(df, "target")
    assert [f.severity for f in findings] == ["medium"]
    assert "within 0.0%" not in findings[0].detail


def test_float64_offset_beyond_the_tolerance_is_not_reported():
    rng = np.random.default_rng(45)
    a, b = rng.integers(0, 100, 400), rng.integers(0, 100, 400)
    df = frame(a=a, b=b, target=a + b + 20)
    assert target_composition_leaks(df, "target") == []


def test_duplicated_column_names_do_not_crash():
    rng = np.random.default_rng(47)
    a = rng.integers(0, 100, 200)
    both = pd.DataFrame(np.column_stack([a, a]), columns=["x", "x"])
    both["target"] = a + a
    assert target_composition_leaks(both, "x") == []
    assert target_composition_leaks(both, "target") == []


def test_one_outlier_cannot_inflate_the_tolerance():
    rng = np.random.default_rng(51)
    n = 2000
    a, b = rng.uniform(0, 100, n), rng.uniform(0, 100, n)
    target = rng.uniform(0, 200, n)
    df = frame(a=a, b=b, target=target)
    assert target_composition_leaks(df, "target") == []
    inflated = target.copy()
    inflated[0] = 1e12
    assert target_composition_leaks(frame(a=a, b=b, target=inflated), "target") == []


def test_partial_reconstruction_reports_the_row_count():
    rng = np.random.default_rng(55)
    n = 2000
    a, b = rng.uniform(0, 10, n), rng.uniform(0, 10, n)
    target = a + b
    target[7] += 100  # one corrected row
    findings = target_composition_leaks(frame(a=a, b=b, target=target), "target")
    assert [f.severity for f in findings] == ["high"]
    assert "1999 of 2000 rows" in findings[0].detail
    assert "1999/2000 rows within tolerance" in findings[0].evidence[0].observed


def test_target_rounded_to_one_decimal_is_medium():
    rng = np.random.default_rng(53)
    a, b = rng.uniform(1, 100, 400), rng.uniform(1, 100, 400)
    df = frame(a=a, b=b, target=np.round(a / b, 1))
    findings = target_composition_leaks(df, "target")
    assert [f.severity for f in findings] == ["medium"]
    assert "0.1 grid" in findings[0].evidence[0].observed
