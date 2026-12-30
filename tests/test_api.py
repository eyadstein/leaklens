import io
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from leaklens.api import app

c = TestClient(app)


def _csv():
    r = np.random.default_rng(0)
    n = 300
    x = r.normal(size=n)
    d = pd.DataFrame({"x": x, "y": (x + r.normal(size=n) > 0).astype(int)})
    d["leak"] = d["y"] * 2.0
    return d.to_csv(index=False).encode()


def test_health():
    assert c.get("/health").json()["status"] == "ok"


def test_audit():
    r = c.post(
        "/audit", files={"file": ("d.csv", _csv(), "text/csv")}, data={"target": "y"}
    )
    assert r.status_code == 200 and r.json()["trust_score"] < 100


def test_audit_bad_target():
    r = c.post(
        "/audit", files={"file": ("d.csv", _csv(), "text/csv")}, data={"target": "nope"}
    )
    assert r.status_code == 422


def test_scan():
    src = (
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.model_selection import train_test_split\n"
        "sc = StandardScaler()\nX = sc.fit_transform(X)\na = train_test_split(X)\n"
    )
    assert c.post("/scan", json={"source": src}).json()["findings"]


def _assert_additive_finding(finding):
    assert set(finding) == {
        "severity",
        "kind",
        "column",
        "detail",
        "evidence",
        "fingerprint",
    }
    for field in ("severity", "kind", "column", "detail", "fingerprint"):
        assert isinstance(finding[field], str)
    assert isinstance(finding["evidence"], list)
    assert len(finding["fingerprint"]) == 64


def test_scan_payload_keeps_legacy_fields_and_adds_optional_ones():
    src = (
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.model_selection import train_test_split\n"
        "sc = StandardScaler()\nX = sc.fit_transform(X)\na = train_test_split(X)\n"
    )
    body = c.post("/scan", json={"source": src}).json()
    assert set(body) == {"trust_score", "findings"}
    assert body["findings"]
    for finding in body["findings"]:
        _assert_additive_finding(finding)


def test_scan_intelligence_is_opt_in_and_additive():
    plain = c.post("/scan", json={"source": BAD_SOURCE}).json()
    response = c.post("/scan", json={"source": BAD_SOURCE, "intelligence": True}).json()

    assert set(response) == {"trust_score", "findings", "intelligence"}
    assert response["trust_score"] == plain["trust_score"]
    assert response["findings"] == plain["findings"]
    graph = response["intelligence"]
    assert set(graph) == {
        "evidence",
        "clusters",
        "links",
        "confidence",
        "root_causes",
        "recommendations",
        "finding_count",
        "impact",
        "engine",
        "ai_enriched",
    }


def test_audit_intelligence_is_opt_in_and_additive():
    plain = c.post(
        "/audit", files={"file": ("d.csv", _csv(), "text/csv")}, data={"target": "y"}
    ).json()
    response = c.post(
        "/audit",
        files={"file": ("d.csv", _csv(), "text/csv")},
        data={"target": "y", "intelligence": "true"},
    ).json()

    assert "intelligence" not in plain
    assert response["trust_score"] == plain["trust_score"]
    assert response["findings"] == plain["findings"]
    assert response["intelligence"]["clusters"]
    assert response["intelligence"]["links"]


def test_scan_graph_baseline_is_opt_in_and_compatible_with_defaults():
    plain = c.post("/scan", json={"source": BAD_SOURCE}).json()
    first = c.post("/scan", json={"source": BAD_SOURCE, "include_graph_snapshot": True})
    snapshot = first.json()["graph_snapshot"]
    compared = c.post(
        "/scan", json={"source": BAD_SOURCE, "graph_baseline": snapshot}
    ).json()

    assert set(first.json()) == {"trust_score", "findings", "graph_snapshot"}
    assert set(compared) == {"trust_score", "findings", "graph_baseline"}
    assert compared["trust_score"] == plain["trust_score"]
    assert compared["findings"] == plain["findings"]
    assert compared["graph_baseline"]["counts"]["new"] == 0
    assert compared["graph_baseline"]["counts"]["resolved"] == 0
    assert compared["graph_baseline"]["resolution_complete"] is True


def test_scan_rejects_invalid_graph_baseline():
    response = c.post("/scan", json={"source": BAD_SOURCE, "graph_baseline": {"x": 1}})
    assert response.status_code == 422
    assert "invalid graph baseline" in response.json()["detail"]


def test_audit_graph_baseline_is_opt_in_and_additive():
    plain = c.post(
        "/audit", files={"file": ("d.csv", _csv(), "text/csv")}, data={"target": "y"}
    ).json()
    first = c.post(
        "/audit",
        files={"file": ("d.csv", _csv(), "text/csv")},
        data={"target": "y", "include_graph_snapshot": "true"},
    ).json()
    compared = c.post(
        "/audit",
        files={"file": ("d.csv", _csv(), "text/csv")},
        data={
            "target": "y",
            "graph_baseline": json.dumps(first["graph_snapshot"]),
        },
    ).json()

    assert "graph_snapshot" not in plain
    assert "graph_baseline" not in plain
    assert compared["trust_score"] == plain["trust_score"]
    assert compared["findings"] == plain["findings"]
    assert compared["graph_baseline"]["counts"]["new"] == 0


def test_audit_reports_dtype_drift_with_a_test_file():
    rng = np.random.default_rng(0)
    n = 60
    train = pd.DataFrame({"x": rng.normal(size=n), "y": rng.integers(0, 2, n)})
    test = pd.DataFrame(
        {"x": [f"v{index}" for index in range(n)], "y": rng.integers(0, 2, n)}
    )
    test_csv = test.to_csv(index=False).encode()
    files = {
        "file": ("train.csv", train.to_csv(index=False).encode(), "text/csv"),
        "test": ("test.csv", test_csv, "text/csv"),
    }
    response = c.post("/audit", files=files, data={"target": "y"})
    assert response.status_code == 200
    payload = response.json()
    drift = [item for item in payload["findings"] if item["kind"] == "dtype_drift"]
    assert len(drift) == 1
    assert drift[0]["column"] == "x" and drift[0]["diagnostic"] is True
    test_dtype = str(pd.read_csv(io.BytesIO(test_csv))["x"].dtype)
    assert "float64" in drift[0]["detail"] and test_dtype in drift[0]["detail"]
    assert payload["trust_score"] == 100


def test_audit_payload_keeps_legacy_fields_and_adds_optional_ones():
    body = c.post(
        "/audit", files={"file": ("d.csv", _csv(), "text/csv")}, data={"target": "y"}
    ).json()
    assert {"trust_score", "audit", "findings"} <= set(body)
    assert body["findings"]
    for finding in body["findings"]:
        _assert_additive_finding(finding)
    assert body["missingness"]["status"] in {"ok", "insufficient_data"}
    assert body["missingness"]["findings"] == len(
        [f for f in body["findings"] if f["kind"].startswith("missingness_")]
    )


def _baseline_from(findings):
    return {
        "schema": "leaklens-baseline",
        "version": 1,
        "fingerprint_schema": 1,
        "tool_version": "0.13.0",
        "findings": [
            {
                "fingerprint": f["fingerprint"],
                "kind": f["kind"],
                "severity": f["severity"],
                "column": f["column"],
            }
            for f in findings
        ],
    }


BAD_SOURCE = (
    "from sklearn.preprocessing import StandardScaler\n"
    "from sklearn.model_selection import train_test_split\n"
    "sc = StandardScaler()\nX = sc.fit_transform(X)\na = train_test_split(X)\n"
)


def test_scan_policy_is_additive():
    body = c.post("/scan", json={"source": BAD_SOURCE}).json()
    baseline = _baseline_from(body["findings"])
    baseline["findings"] = baseline["findings"][:1]
    response = c.post("/scan", json={"source": BAD_SOURCE, "baseline": baseline}).json()
    assert set(response) == {"trust_score", "findings", "policy"}
    assert response["policy"]["baseline"]["new"] >= 1
    assert response["policy"]["baseline"]["unchanged"] >= 1
    statuses = {f.get("status") for f in response["findings"]}
    assert statuses <= {"new", "unchanged"}


def test_scan_suppression_is_reported_without_removing_the_finding():
    body = c.post("/scan", json={"source": BAD_SOURCE}).json()
    target = body["findings"][0]
    response = c.post(
        "/scan",
        json={
            "source": BAD_SOURCE,
            "suppressions": [
                {"fingerprint": target["fingerprint"], "reason": "reviewed"}
            ],
        },
    ).json()
    suppressed = [f for f in response["findings"] if f.get("status") == "suppressed"]
    assert [f["fingerprint"] for f in suppressed] == [target["fingerprint"]]
    assert suppressed[0]["severity"] == target["severity"]
    assert suppressed[0]["suppression"]["reason"] == "reviewed"
    assert response["trust_score"] > body["trust_score"]
    assert response["policy"]["suppressions"]["suppressed"] == 1


def test_scan_rejects_invalid_policy():
    baseline = {"schema": "leaklens-baseline", "version": 99}
    response = c.post("/scan", json={"source": BAD_SOURCE, "baseline": baseline})
    assert response.status_code == 422
    response = c.post(
        "/scan",
        json={
            "source": BAD_SOURCE,
            "suppressions": [{"fingerprint": "abc", "reason": "x"}],
        },
    )
    assert response.status_code == 422


def test_audit_accepts_policy_form_fields():
    body = c.post(
        "/audit", files={"file": ("d.csv", _csv(), "text/csv")}, data={"target": "y"}
    ).json()
    baseline = _baseline_from(body["findings"])
    response = c.post(
        "/audit",
        files={"file": ("d.csv", _csv(), "text/csv")},
        data={"target": "y", "baseline": json.dumps(baseline)},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["policy"]["baseline"]["resolved"] == 0
    assert "missingness" in payload

    bad = c.post(
        "/audit",
        files={"file": ("d.csv", _csv(), "text/csv")},
        data={"target": "y", "baseline": "{not json"},
    )
    assert bad.status_code == 422


def test_predict_missing_model(tmp_path, monkeypatch):
    # The model is fixed by the server; a missing default artifact is a 404.
    (tmp_path / "models").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LEAKLENS_MODEL_PATH", raising=False)
    r = c.post("/predict", json={"rows": [{"x": 1}]})
    assert r.status_code == 404


def test_predict_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    from leaklens.arena import run

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LEAKLENS_MODEL_PATH", raising=False)
    r = np.random.default_rng(0)
    n = 400
    x = r.normal(size=n)
    d = pd.DataFrame(
        {
            "x": x,
            "c": r.choice(["a", "b"], n),
            "y": (x + r.normal(size=n) > 0).astype(int),
        }
    )
    models = tmp_path / "models"
    models.mkdir()
    run(
        d,
        "y",
        out_dir=str(models),
        tracking_uri=f"sqlite:///{(tmp_path / 'm.db').as_posix()}",
    )
    # The API resolves relative to CWD (tmp_path); the model sits in ./models/.
    resp = c.post(
        "/predict",
        json={
            "rows": [{"x": 2.0, "c": "a"}, {"x": -2.0, "c": "b"}],
            "model_path": "models/best.joblib",
        },
    )
    assert resp.status_code == 200
    assert len(resp.json()["predictions"]) == 2


# --- Phase 34: consistent audit-input validation (#581) --------------------

DUP_TARGET = b"a,a,y\n1,9,0\n2,8,1\n3,7,0\n4,6,1\n5,5,0\n6,4,1\n"
DUP_TRIPLE = b"a,a,a,y\n1,2,3,0\n2,3,4,1\n3,4,5,0\n4,5,6,1\n5,6,7,0\n6,7,8,1\n"
GENUINE_A1 = b"a,a.1,y\n1,9,0\n2,8,1\n3,7,0\n4,6,1\n5,5,0\n6,4,1\n"
ALL_NULL = b"x,y\n1,\n2,\n3,\n4,\n5,\n6,\n"
PARTIAL_NULL = b"x,y\n1,0\n2,\n3,1\n4,\n5,0\n6,1\n"


def _audit(payload, target):
    return c.post(
        "/audit",
        files={"file": ("data.csv", payload, "text/csv")},
        data={"target": target},
    )


def test_audit_duplicate_target_is_a_structured_422():
    response = _audit(DUP_TARGET, "a")

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "ambiguous_target"
    assert error["column"] == "a"
    assert error["positions"] == [0, 1]
    assert "--allow-duplicate-headers" in error["message"]
    assert "1,9" not in response.text


def test_audit_three_way_duplicate_target_lists_every_position():
    response = _audit(DUP_TRIPLE, "a")

    assert response.status_code == 422
    assert response.json()["error"]["positions"] == [0, 1, 2]


def test_audit_duplicate_non_target_still_audits():
    response = _audit(DUP_TARGET, "y")

    assert response.status_code == 200
    assert response.json()["trust_score"] is not None


def test_audit_genuine_dotted_name_is_not_a_duplicate():
    response = _audit(GENUINE_A1, "a.1")

    assert response.status_code == 200


def test_audit_all_null_target_is_422_not_500():
    response = _audit(ALL_NULL, "y")

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "all_null_target"
    assert error["column"] == "y"
    assert "no usable values" in error["message"]


def test_audit_partially_null_target_still_audits():
    response = _audit(PARTIAL_NULL, "y")

    assert response.status_code == 200
    assert response.json()["trust_score"] is not None


def test_audit_malformed_csv_is_a_400_without_internal_details():
    response = c.post(
        "/audit",
        files={"file": ("bad.csv", b"name;value;y\n\xff\xfe;2;0\n", "text/csv")},
        data={"target": "y"},
    )

    assert response.status_code == 400
    assert "Traceback" not in response.text
    assert "name;value" not in response.text


def test_audit_unexpected_failure_is_a_generic_500(monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("secret path C:\\private\\model.pkl and token abc123")

    monkeypatch.setattr("leaklens.api.scan", boom)
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post(
        "/audit",
        files={"file": ("d.csv", _csv(), "text/csv")},
        data={"target": "y"},
    )

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    for needle in ("secret", "private", "abc123", "Traceback"):
        assert needle not in response.text


def _xlsx_bytes(rows):
    openpyxl = pytest.importorskip("openpyxl")
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    for row in rows:
        sheet.append(row)
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def test_audit_duplicate_target_in_a_workbook_is_a_structured_422():
    payload = _xlsx_bytes([["a", "a", "y"], [1, 9, 0], [2, 8, 1], [3, 7, 0], [4, 6, 1]])
    response = c.post(
        "/audit",
        files={
            "file": (
                "data.xlsx",
                payload,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
        data={"target": "a"},
    )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "ambiguous_target"
    assert error["positions"] == [0, 1]
