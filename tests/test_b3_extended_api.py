from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.monitoring import store


@pytest.fixture
def client():
    return TestClient(app)


def test_manifest_and_all_studies_are_published(client):
    manifest = client.get("/b3-extended/manifest")
    studies = client.get("/b3-extended/studies")
    assert manifest.status_code == 200
    assert manifest.json()["primary_alpha"] == 0.05
    assert studies.status_code == 200
    assert studies.json()["count"] == 8
    assert {row["study_id"] for row in studies.json()["studies"]} == {
        "sample_size", "beta_analysis", "monte_carlo", "alpha_sensitivity",
        "toothbrush_analysis", "bootstrap", "contamination", "post_calibration_drift",
    }


@pytest.mark.parametrize("study_id", [
    "sample_size", "beta_analysis", "monte_carlo", "alpha_sensitivity",
    "toothbrush_analysis", "bootstrap", "contamination", "post_calibration_drift",
])
def test_study_metadata_and_protocol_config_are_available(client, study_id):
    response = client.get(f"/b3-extended/studies/{study_id}")
    assert response.status_code == 200
    assert response.json()["study_id"] == study_id
    assert str(response.json()["config"]["status"]).startswith("completed")


def test_source_table_filters_category_method_and_scope(client):
    response = client.get("/b3-extended/studies/sample_size/table", params={
        "file": "sample_size_aggregated_by_category.csv",
        "category": "bottle", "method": "Vanilla+B3", "scope": "photometric_shifts",
        "limit": 100,
    })
    assert response.status_code == 200
    result = response.json()
    assert result["total"] == 10
    assert all(row["category"] == "bottle" for row in result["rows"])
    assert all(row["method"] == "Vanilla+B3" for row in result["rows"])
    assert all(row["scope"] == "photometric_shifts" for row in result["rows"])


@pytest.mark.parametrize("scope,n_conditions", [
    ("photometric_shifts", 20), ("all_conditions", 25), ("neutral_conditions", 5),
])
def test_scope_filter_returns_only_the_declared_condition_count(client, scope, n_conditions):
    response = client.get("/b3-extended/studies/alpha_sensitivity/table", params={
        "file": "alpha_sensitivity_by_category.csv", "category": "bottle",
        "method": "Vanilla+B3", "scope": scope, "alpha": 0.05,
    })
    assert response.status_code == 200
    rows = response.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["scope"] == scope
    assert int(rows[0]["n_conditions"]) == n_conditions


def test_bootstrap_pair_and_metric_filter_stays_within_requested_scope(client):
    response = client.get("/b3-extended/studies/bootstrap/table", params={
        "file": "bootstrap_primary_pairs_perturbed_summary.csv",
        "category": "bottle", "method": "Vanilla+B3", "scope": "photometric_shifts",
        "metric": "fpr", "limit": 100,
    })
    assert response.status_code == 200
    rows = response.json()["rows"]
    assert rows
    assert all(row["scope"] == "photometric_shifts" for row in rows)
    assert all(row["category"] == "bottle" and row["metric"] == "fpr" for row in rows)
    assert all("Vanilla+B3" in (row["left_method"], row["right_method"]) for row in rows)


def test_beta_infinite_threshold_values_are_strict_json(client):
    response = client.get("/b3-extended/studies/beta_analysis/table", params={
        "file": "beta_summary_alpha005.csv", "n": 5,
    })
    assert response.status_code == 200
    row = response.json()["rows"][0]
    assert row["threshold_is_infinite"] is True
    assert row["beta_a"] is None
    assert row["marginal_conformal_bound"] == 0.0


def test_beta_curve_uses_published_finite_shape_or_explains_infinite_case(client):
    finite = client.get("/b3-extended/beta-curve", params={"n": 19, "alpha": 0.05})
    infinite = client.get("/b3-extended/beta-curve", params={"n": 5, "alpha": 0.05})
    assert finite.status_code == infinite.status_code == 200
    assert finite.json()["available"] is True
    assert len(finite.json()["curve"]) == 121
    assert infinite.json()["available"] is False
    assert "infinite" in infinite.json()["note"]


def test_downloads_are_limited_to_manifest_files(client):
    good = client.get("/b3-extended/files", params={
        "study_id": "beta_analysis", "file": "figures/beta_pdf_curves.png",
    })
    bad = client.get("/b3-extended/files", params={
        "study_id": "beta_analysis", "file": "../../../../.env",
    })
    assert good.status_code == 200
    assert good.headers["content-type"].startswith("image/png")
    assert bad.status_code == 404


def test_unpublished_table_and_unsupported_filter_are_rejected(client):
    missing = client.get("/b3-extended/studies/beta_analysis/table", params={
        "file": "../../secrets.csv",
    })
    unsupported = client.get("/b3-extended/studies/beta_analysis/table", params={
        "file": "beta_summary_alpha005.csv", "category": "bottle",
    })
    assert missing.status_code == 404
    assert unsupported.status_code == 422


def test_global_summary_uses_published_source_files(client):
    response = client.get("/b3-extended/summary")
    assert response.status_code == 200
    result = response.json()
    assert result["findings"]
    assert len(result["study_status"]) == 8


def test_infinite_deployment_calibration_cannot_be_activated(client, monkeypatch, tmp_path):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "monitoring.sqlite3")
    store.init_db()
    calibration_id = "infinite-threshold-test"
    with store.connect() as db:
        db.execute(
            "INSERT INTO calibrations VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (calibration_id, store.utcnow(), "bottle", "Vanilla+B3", "Brightness", 1.0,
             0.05, 5, 6, None, "staged", None, json.dumps({"threshold_is_infinite": True})),
        )
    response = client.post(f"/calibrations/{calibration_id}/activate")
    assert response.status_code == 409
    assert "infinite threshold" in response.json()["detail"]
    with store.connect() as db:
        row = db.execute("SELECT status FROM calibrations WHERE calibration_id=?", (calibration_id,)).fetchone()
    assert row["status"] == "staged"


def test_existing_scientific_and_system_endpoints_remain_available(client):
    assert client.get("/metadata").status_code == 200
    assert client.get("/experiments", params={"scope": "b3", "detail": "summary"}).status_code == 200
    assert client.get("/b3-extended/studies/not-a-study").status_code == 404
