"""Slow artifact-backed test using normal calibration_source images only."""
import os
from pathlib import Path

import pandas as pd
import pytest

from src.config import ARTIFACTS_DIR, PROJECT_DIR, RESULTS_DIR, get_split_images
from src.lighting_shift import TRANSFORMATIONS
from src.patchcore import compute_anomaly_score, fit_knn, load_feature_extractor
from src.preprocessing import load_image


@pytest.mark.skipif(os.getenv("LIGHTSHIFT_RUN_ARTIFACT_TESTS") != "1", reason="set LIGHTSHIFT_RUN_ARTIFACT_TESTS=1 for real ResNet/memory-bank check")
def test_real_score_matches_saved_calibration_source():
    category="bottle"
    path=get_split_images("calibration_source", ARTIFACTS_DIR/f"{category}_splits.csv")[0]
    weights=Path(__import__("torch").hub.get_dir())/"checkpoints"/"resnet18-f37072fd.pth"
    if not weights.is_file(): pytest.skip("verified ResNet-18 weights not installed")
    extractor=load_feature_extractor()
    bank=__import__("torch").load(ARTIFACTS_DIR/f"{category}_memory_bank.pt",map_location="cpu",weights_only=True)
    score,_=compute_anomaly_score(load_image(path),extractor,fit_knn(bank))
    stored=pd.read_csv(RESULTS_DIR/"baseline"/category/"calibration_scores.csv")
    expected=stored.loc[stored.image.eq(path.name),"score"]
    assert len(expected)==1
    assert score == pytest.approx(float(expected.iloc[0]),rel=0,abs=1e-6)


@pytest.mark.skipif(os.getenv("LIGHTSHIFT_RUN_ARTIFACT_TESTS") != "1", reason="set LIGHTSHIFT_RUN_ARTIFACT_TESTS=1 for real ResNet/memory-bank check")
def test_b3_reuses_exact_same_real_score_and_heatmap():
    from fastapi.testclient import TestClient
    from api.main import app
    client=TestClient(app)
    category="bottle"
    path=get_split_images("calibration_source",ARTIFACTS_DIR/f"{category}_splits.csv")[0]
    data={"category":category,"lighting_family":"Brightness","lighting_factor":"1.0","input_condition":"reference","apply_synthetic":"false"}
    with path.open("rb") as stream:
        vanilla=client.post("/predict",files={"file":(path.name,stream.read(),"image/png")},data={**data,"method":"Vanilla","source_mode":"demo"})
    with path.open("rb") as stream:
        conformal=client.post("/predict",files={"file":(path.name,stream.read(),"image/png")},data={**data,"method":"Vanilla+B3","source_mode":"demo"})
    assert vanilla.status_code==conformal.status_code==200
    vanilla,conformal=vanilla.json(),conformal.json()
    assert vanilla["score"]==conformal["score"]
    assert vanilla["heatmap_png"]==conformal["heatmap_png"]
    assert vanilla["threshold"]!=conformal["threshold"]


@pytest.mark.skipif(os.getenv("LIGHTSHIFT_RUN_ARTIFACT_TESTS") != "1", reason="set LIGHTSHIFT_RUN_ARTIFACT_TESTS=1 for real ResNet/memory-bank check")
def test_all_eight_b1_methods_match_saved_real_mvtec_predictions():
    """Run every new production method on one real, identified MVTec test image."""
    from PIL import Image
    from src.serving.engine import METHODS, PatchCoreEngine

    source=RESULTS_DIR/"b1_finalisation"/"sixteen_methods"/"predictions_long_16_methods.csv"
    predictions=pd.read_csv(source)
    b1_methods=[m for m in METHODS if m.startswith("B1")]
    reference=predictions[(predictions.category=="bottle") & (predictions.condition_slug=="brightness_1") & predictions.method.isin(b1_methods)]
    assert set(reference.method)==set(b1_methods)
    row=reference.iloc[0]
    reference=reference[reference.path==row.path]
    assert set(reference.method)==set(b1_methods)
    image_path=PROJECT_DIR/str(row.path).replace("/","\\")
    if not image_path.is_file(): pytest.skip(f"MVTec AD sample unavailable: {image_path}")
    image=Image.open(image_path).convert("RGB")
    engine=PatchCoreEngine()
    for method in b1_methods:
        expected=reference[reference.method==method].iloc[0]
        actual=engine.predict(image,category="bottle",method=method,family="Brightness",factor=1.0)
        assert actual["memory_bank"]=="B1" and actual["seed"]==42
        assert actual["score"]==pytest.approx(float(expected.score),abs=1e-5,rel=0)
        if pd.isna(expected.threshold):
            assert actual["threshold_is_infinite"]
        else:
            assert actual["threshold"]==pytest.approx(float(expected.threshold),abs=1e-7,rel=0)
