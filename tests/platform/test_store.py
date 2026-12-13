from datetime import datetime, timezone

import pytest

from src.monitoring import store


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "platform.sqlite3")
    store.init_db()
    return store.DB_PATH


def sample(prediction_id, source_mode, decision="Normal"):
    return {"prediction_id": prediction_id, "created_at": datetime.now(timezone.utc).isoformat(),
            "category": "bottle", "method": "Vanilla", "lighting_family": "Brightness", "lighting_factor": 1.0,
            "input_condition": "reference", "score": 1.2, "threshold": 1.4, "decision": decision,
            "inference_ms": 20., "model_version": "test", "calibration_version": "fixed"}


def test_demo_and_production_rows_are_separated(isolated_db):
    store.log_prediction(sample("p", "production", "Anomaly"), source_mode="production")
    store.log_prediction(sample("d", "demo"), source_mode="demo")
    assert len(store.records(source_mode="production")) == 1
    metrics = store.metrics()
    assert metrics["inspection_count"] == 1
    assert metrics["anomaly_count"] == 1
    assert metrics["alert_rate_is_fpr"] is False


def test_verified_label_can_be_attached(isolated_db):
    store.log_prediction(sample("p", "production"), source_mode="production")
    assert store.set_actual_label("p", True)
    assert store.records()[0]["actual_label"] == 1
    assert not store.set_actual_label("missing", True)
