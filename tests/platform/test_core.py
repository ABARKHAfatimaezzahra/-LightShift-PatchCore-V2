import io
import math

import numpy as np
import pytest
from PIL import Image

from src.b3_calibration import conformal_order_rank, conformal_threshold, conformal_predict
from src.serving.engine import METHODS, METHOD_BANK, METHOD_CONFORMAL, METHOD_REGISTRY, METHOD_VARIANT, decode_upload


def test_all_sixteen_scientific_methods_are_registered_with_explicit_provenance():
    assert len(METHODS) == 16
    assert METHODS[:8] == ("Vanilla", "Vanilla+B2-A", "Vanilla+B2-B", "Vanilla+B2-C", "Vanilla+B3", "Vanilla+B2-A+B3", "Vanilla+B2-B+B3", "Vanilla+B2-C+B3")
    assert METHODS[8:] == tuple(m.replace("Vanilla", "B1", 1) for m in METHODS[:8])
    assert "Vanilla+B2-A+B3" in METHODS
    assert len(METHOD_CONFORMAL) == 8
    assert all(METHOD_REGISTRY[m]["seed"] == 42 for m in METHODS)
    assert METHOD_BANK["B1+B2-A+B3"] == "B1"
    assert METHOD_VARIANT["B1+B2-C"] == "b2_c"


def test_conformal_rank_handles_small_samples():
    assert conformal_order_rank(19, .05) == 19
    assert math.isinf(conformal_threshold(np.array([1.0]), .05))


def test_conformal_threshold_is_exact_order_statistic_and_strict():
    scores = np.array([5., 1., 4., 2., 3.])
    threshold = conformal_threshold(scores, .2)
    assert threshold == 5.
    assert conformal_predict([threshold, threshold + .01], threshold).tolist() == [False, True]
    assert scores.tolist() == [5., 1., 4., 2., 3.]


def test_decode_upload_checks_format_and_content():
    buffer = io.BytesIO(); Image.new("RGB", (64, 64), "white").save(buffer, format="PNG")
    decoded = decode_upload("sample.png", buffer.getvalue())
    assert decoded.size == (64, 64)
    with pytest.raises(ValueError, match="Only PNG"):
        decode_upload("sample.gif", buffer.getvalue())
    with pytest.raises(ValueError, match="Invalid or unreadable"):
        decode_upload("sample.png", b"not an image")


def test_acquired_lighting_cannot_be_perturbed_twice():
    from src.serving.engine import PatchCoreEngine
    image = Image.new("RGB", (64,64), "gray")
    with pytest.raises(ValueError, match="second synthetic"):
        PatchCoreEngine().predict(image, category="bottle", method="Vanilla", family="Brightness", factor=1.0,
                                  input_condition="acquired_shift", apply_synthetic=True)


def test_http_health_metadata_and_input_validation():
    from fastapi.testclient import TestClient
    from api.main import app
    client=TestClient(app)
    health=client.get("/health")
    assert health.status_code == 200
    assert health.json()["ml_engine"]["methods"] == list(METHODS)
    metadata=client.get("/metadata").json()
    assert len(metadata["transformations"]) == 5
    assert len(metadata["methods"]) == 16
    assert metadata["operational_seed_default"] == 42
    assert metadata["method_registry"]["B1+B2-A+B3"]["memory_bank"] == "B1"
    response=client.post("/predict",files={"file":("bad.png",b"bad","image/png")},data={"category":"unknown","method":"Vanilla"})
    assert response.status_code == 422
