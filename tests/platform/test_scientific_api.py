"""Contract checks for the read-only scientific results API."""
import json

from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


def test_sixteen_method_and_multiseed_tables_are_filterable_and_paged():
    methods = client.get("/experiments", params={"scope": "sixteen_methods", "detail": "summary", "limit": 1000})
    assert methods.status_code == 200
    payload = methods.json()
    assert payload["total"] == 48
    assert {row["method"] for row in payload["rows"]} == set(client.get("/metadata").json()["methods"])
    assert {row["scope"] for row in payload["rows"]} == {"photometric_shifts", "all_conditions", "neutral_conditions"}

    filtered = client.get("/experiments", params={"scope": "multiseed", "detail": "summary", "method": "B1+B2-A+B3", "limit": 100})
    assert filtered.status_code == 200
    assert len(filtered.json()["rows"]) == 3
    assert all(row["k_seeds"] == 3 for row in filtered.json()["rows"])

    page = client.get("/experiments", params={"scope": "multiseed", "detail": "predictions", "category": "grid", "condition": "brightness_1", "seed": 456, "limit": 7, "offset": 2})
    assert page.status_code == 200
    assert page.json()["total"] > 7
    assert len(page.json()["rows"]) == 7
    assert {row["category"] for row in page.json()["rows"]} == {"grid"}
    assert {row["seed"] for row in page.json()["rows"]} == {456}


def test_b3_severity_is_derived_from_historical_condition_export_read_only():
    response = client.get("/experiments", params={"scope": "b3", "category": "grid", "detail": "severity"})
    assert response.status_code == 200
    payload = response.json()
    assert "metrics_by_condition.csv" in payload["provenance"]
    assert payload["aggregation"] == "macro mean by published severity_order"
    assert {row["severity_order"] for row in payload["rows"]} == {0, 1, 2, 3, 4}
    assert not ("metrics_by_severity.csv" in payload["provenance"])


def test_scientific_tables_never_return_nonstandard_json_values():
    response = client.get("/experiments", params={"scope": "sixteen_methods", "detail": "condition", "category": "toothbrush", "method": "B1+B3", "limit": 100})
    assert response.status_code == 200
    json.dumps(response.json(), allow_nan=False)


def test_unrecognized_scientific_scope_and_details_are_rejected():
    assert client.get("/experiments", params={"scope": "../../artifacts", "detail": "summary"}).status_code == 422
    assert client.get("/experiments", params={"scope": "multiseed", "detail": "arbitrary_file"}).status_code == 422


def test_b1_extended_study_and_exploratory_grid_status_are_explicit():
    drift=client.get("/experiments",params={"scope":"b1_extended","detail":"drift_summary","method":"B1+B2-A+B3"})
    assert drift.status_code==200
    assert drift.json()["rows"]
    assert all(row["b2_alignment_drift_scope"]=="b3_threshold_only_b2_stats_matched_to_eval_condition" for row in drift.json()["rows"])
    coral=client.get("/experiments",params={"scope":"grid_diagnostics","detail":"coral_ablations","limit":2})
    assert coral.status_code==200
    assert {row["status"] for row in coral.json()["rows"]}=={"exploratory_diagnostic_only"}


def test_scientific_downloads_are_explicitly_allow_listed():
    items=client.get("/scientific/resources").json()["resources"]
    assert any(r["id"]=="grid_panel_01" for r in items)
    assert client.get("/scientific/files/grid_panel_01").status_code==200
    assert client.get("/scientific/files/..%2F..%2Fartifacts%2Fbottle_memory_bank.pt").status_code==404
