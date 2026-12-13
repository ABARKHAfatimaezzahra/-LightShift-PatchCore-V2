from __future__ import annotations

import base64
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, FileResponse
from pydantic import BaseModel

from src.config import ARTIFACTS_DIR, CATEGORIES, DATA_DIR, RESULTS_DIR
from src.lighting_shift import TRANSFORMATIONS
from src.monitoring import store
from src.serving.engine import METHODS, METHOD_REGISTRY, METHOD_BANK, METHOD_SEED, METHOD_VARIANT, METHOD_CONFORMAL, PatchCoreEngine, decode_upload
from api.b3_extended import router as b3_extended_router

app = FastAPI(title="LightShift — Industrial Vision Inspection", version="2.0.0",
              description="Industrial anomaly inspection using the repository's verified PatchCore artifacts.")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("LIGHTSHIFT_CORS_ORIGINS", "http://localhost:8501").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["*"])
app.include_router(b3_extended_router)
engine = PatchCoreEngine()
store.init_db()


class ActualLabel(BaseModel):
    is_anomaly: bool


@app.get("/health", tags=["System"], summary="Service and artifact health")
def health():
    mlflow_uri=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    tracking="not_configured"
    if mlflow_uri.startswith(("http://","https://")):
        import urllib.request
        try:
            with urllib.request.urlopen(mlflow_uri.rstrip("/")+"/health",timeout=1.5): tracking="ok"
        except Exception: tracking="unavailable"
    return {"api": "ok", "ml_engine": engine.health(), "database": "ok",
            "mlflow": {"status":tracking,"uri":mlflow_uri}}


@app.get("/metadata", tags=["System"], summary="Supported methods, categories and light conditions")
def metadata():
    methods_by_category={category:engine.available_methods(category) for category in CATEGORIES}
    registry_by_category={}
    for category in CATEGORIES:
        registry_by_category[category]={}
        for method in METHODS:
            bank=METHOD_BANK[method];variant=METHOD_VARIANT[method]
            bank_path=ARTIFACTS_DIR/(f"{category}_memory_bank.pt" if bank=="Vanilla" else f"{category}_memory_bank_b1.pt")
            if bank=="B1":
                cal_root=RESULTS_DIR/"b1_finalisation"/"calibration"/"original_reference"/category
                threshold_path=cal_root/"conformal_thresholds.csv" if method in METHOD_CONFORMAL else cal_root/f"{category}_b1_source_threshold.json"
            elif method in METHOD_CONFORMAL:
                threshold_path=(RESULTS_DIR/"b3"/category/"conformal_thresholds.csv") if variant is None else (RESULTS_DIR/"b2_b3"/category/variant/"conformal_thresholds.csv")
            else: threshold_path=ARTIFACTS_DIR/f"{category}_threshold.json"
            registry_by_category[category][method]={**METHOD_REGISTRY[method],"available":method in methods_by_category[category],
                "memory_bank_path":bank_path.relative_to(RESULTS_DIR.parent).as_posix(),
                "threshold_artifact":threshold_path.relative_to(RESULTS_DIR.parent).as_posix(),
                "source_stats_mode":"original_reference" if variant else None,
                "alignment_stats_root":(RESULTS_DIR/"b2_b3"/category/variant/"alignment_stats").relative_to(RESULTS_DIR.parent).as_posix() if variant else None,
                "operational_seed":42}
    return {"categories": CATEGORIES, "methods": [m for m in METHODS if all(m in methods_by_category[c] for c in CATEGORIES)],
            "methods_by_category":methods_by_category,
            "method_registry": {m: {**METHOD_REGISTRY[m], "available_categories": [c for c in CATEGORIES if m in methods_by_category[c]]} for m in METHODS},
            "method_registry_by_category":registry_by_category,
            "operational_seed_default": 42,
            "experimental_seeds": [42, 123, 456],
            "seed_policy": "Operational inference uses seed 42. Seeds 123 and 456 are available in scientific analytics only.",
            "transformations": {k: list(v[1]) for k, v in TRANSFORMATIONS.items()},
            "input_conditions": ["reference", "acquired_shift"],
            "max_upload_bytes": 12 * 1024 * 1024, "formats": ["png", "jpg", "jpeg"]}


@app.get("/demo-images", tags=["Demonstration"], summary="List available dataset examples for demonstration")
def demo_images(category: str, split: str = "test", defect: str | None = None, limit: int = Query(100, ge=1, le=500)):
    category = category.lower()
    if category not in CATEGORIES or split not in {"train", "test"}:
        raise HTTPException(status_code=422, detail="Unsupported category or split")
    root = DATA_DIR / category / split
    if not root.is_dir(): raise HTTPException(status_code=404, detail="Dataset sample unavailable")
    folder = root / defect if defect else root
    paths = sorted(folder.glob("*.png")) if defect and folder.is_dir() else sorted(root.rglob("*.png"))
    items=[]
    for path in paths[:limit]:
        relative=path.relative_to(DATA_DIR).as_posix()
        mask = None
        if split == "test" and defect and defect != "good":
            candidate = DATA_DIR / category / "ground_truth" / defect / f"{path.stem}_mask.png"
            if candidate.is_file(): mask = candidate.relative_to(DATA_DIR).as_posix()
        items.append({"id": relative, "name": path.name, "defect_type": defect or (path.parent.name if split=="test" else "good"),
                      "ground_truth_available": bool(mask)})
    return {"items": items, "split": split, "category": category}


@app.get("/demo-image", tags=["Demonstration"], summary="Read one dataset demonstration image and optional ground truth")
def demo_image(image_id: str):
    from src.serving.engine import _png_data
    from src.preprocessing import load_image
    relative=Path(image_id)
    path=(DATA_DIR / relative).resolve()
    try: path.relative_to(DATA_DIR.resolve())
    except ValueError: raise HTTPException(status_code=422, detail="Image ID outside dataset")
    if not path.is_file() or path.suffix.lower() != ".png": raise HTTPException(status_code=404, detail="Dataset image not found")
    mask_path=None
    parts=relative.parts
    if len(parts)>=4 and parts[1]=="test" and parts[2]!="good":
        candidate=DATA_DIR/parts[0]/"ground_truth"/parts[2]/f"{path.stem}_mask.png"
        if candidate.is_file(): mask_path=candidate
    from PIL import Image
    return {"image_id":relative.as_posix(),"image_png":_png_data(load_image(path)),
            "ground_truth_png":_png_data(Image.open(mask_path).convert("L")) if mask_path else None,
            "label": "Anomaly" if mask_path else "Normal"}


@app.get("/tracking", tags=["Experiments"], summary="MLflow tracking endpoint status")
def tracking_status():
    return {"tracking_uri": os.getenv("MLFLOW_TRACKING_URI", "file:./data/platform/mlruns"),
            "experiment": "LightShift-PatchCore", "deployment_experiment": "LightShift-PatchCore-Deployments",
            "ui_url": os.getenv("MLFLOW_UI_URL", "http://localhost:5000"),
            "historical_import_script": "scripts/import_mlflow_history.py"}


@app.post("/predict", tags=["Inspection"], summary="Inspect one image with a real PatchCore model")
async def predict(file: UploadFile = File(...), category: str = Form(...), method: str = Form("Vanilla"),
                  lighting_family: str | None = Form(None), lighting_factor: float | None = Form(None),
                  input_condition: str = Form("reference"), apply_synthetic: bool = Form(False),
                  source_mode: str = Form("production"), calibration_id: str | None = Form(None)):
    try:
        if source_mode not in {"production", "demo"}:
            raise ValueError("source_mode must be production or demo")
        image = decode_upload(file.filename or "upload.png", await file.read())
        result = engine.predict(image, category=category, method=method,
                                family=lighting_family, factor=lighting_factor,
                                input_condition=input_condition, apply_synthetic=apply_synthetic,
                                calibration_id=calibration_id)
        store.log_prediction(result, source_mode=source_mode)
        return result
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        with store.connect() as db:
            db.execute("INSERT INTO service_events(created_at,level,service,message) VALUES(?,?,?,?)",
                       (store.utcnow(), "error", "api", str(exc)[:1000]))
        raise HTTPException(status_code=503, detail=f"Inspection failed: {exc}") from exc


@app.get("/metrics", tags=["Monitoring"], summary="Operational counts and latency")
def get_metrics():
    return {**store.metrics(), "service_state": "ok", "fpr_note": "Alert rate is not an FPR; labeled_metrics are computed only from manually verified labels."}


@app.get("/history", tags=["History"], summary="Filter inspection history")
def history(limit: int = Query(500, ge=1, le=5000), category: str | None = None,
            method: str | None = None, decision: str | None = None,
            since: str | None = None, source_mode: str | None = None,
            memory_bank: str | None = None, seed: int | None = None):
    return {"items": store.records(limit=limit, category=category, method=method,
                                   decision=decision, since=since, source_mode=source_mode,
                                   memory_bank=memory_bank, seed=seed)}


@app.patch("/history/{prediction_id}/label", tags=["History"], summary="Attach a verified ground truth label")
def label_prediction(prediction_id: str, body: ActualLabel):
    if not store.set_actual_label(prediction_id, body.is_anomaly):
        raise HTTPException(status_code=404, detail="Inspection not found")
    return {"prediction_id": prediction_id, "actual_label": body.is_anomaly}


@app.get("/history/export.csv", tags=["History"], summary="Export inspection history as CSV")
def history_csv(category: str | None = None, method: str | None = None, decision: str | None = None,
                source_mode: str | None = None, memory_bank: str | None = None, seed: int | None = None):
    rows = store.records(limit=5000, category=category, method=method, decision=decision,
                         source_mode=source_mode, memory_bank=memory_bank, seed=seed)
    return Response(store.export_csv(rows), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=lightshift-inspections.csv"})


@app.get("/experiments", tags=["Scientific results"], summary="Read allow-listed scientific result tables")
def experiments(scope: str = Query("eight_methods"), category: str | None = None,
                detail: str = Query("summary"), method: str | None = None,
                condition: str | None = None, seed: str | None = None,
                transformation: str | None = None, severity: int | None = None,
                limit: int = Query(250, ge=1, le=1000), offset: int = Query(0, ge=0, le=100000)):
    """Serve scientific exports by fixed IDs; result files are never writable via this route."""
    if category and category.lower() not in CATEGORIES:
        raise HTTPException(status_code=422, detail="Unknown category")
    old = {
        ("eight_methods", "summary"): "b2_b3/global_comparison/summary_metrics.csv",
        ("eight_methods", "family"): "b2_b3/global_comparison/metrics_by_family_global.csv",
        ("eight_methods", "severity"): "b2_b3/global_comparison/metrics_by_severity_global.csv",
        ("eight_methods", "condition"): "b2_b3/global_comparison/metrics_by_condition.csv",
        ("eight_methods", "budget"): "b2_b3/global_comparison/target_data_budget.csv",
        ("eight_methods", "latency"): "b2_b3/global_comparison/latency_metrics.csv",
        ("b3", "summary"): "b3/global_comparison/summary_metrics.csv",
        ("legacy", "summary"): "global_comparison/global_summary.csv",
    }
    new = {
        ("sixteen_methods", "summary"): "b1_finalisation/sixteen_methods/summary_global_16_methods.csv",
        ("sixteen_methods", "category"): "b1_finalisation/sixteen_methods/summary_by_category_16_methods.csv",
        ("sixteen_methods", "family"): "b1_finalisation/sixteen_methods/summary_by_family_16_methods.csv",
        ("sixteen_methods", "severity"): "b1_finalisation/sixteen_methods/summary_by_severity_16_methods.csv",
        ("sixteen_methods", "condition"): "b1_finalisation/sixteen_methods/metrics_by_condition_16_methods.csv",
        ("sixteen_methods", "budget"): "b1_finalisation/sixteen_methods/budgets_16_methods.csv",
        ("sixteen_methods", "contrasts"): "b1_finalisation/ablations/factorial_ablations.csv",
        ("sixteen_methods", "interactions"): "b1_finalisation/ablations/factorial_interactions.csv",
        ("sixteen_methods", "bootstrap"): "b1_finalisation/statistical_validation/bootstrap_paired_contrasts.csv",
        ("sixteen_methods", "predictions"): "b1_finalisation/sixteen_methods/predictions_long_16_methods.csv",
        ("b1_extended", "sample_size"): "b1_finalisation/extended_b3_analysis/b1_sample_size_sensitivity_by_category.csv",
        ("b1_extended", "alpha_sensitivity"): "b1_finalisation/extended_b3_analysis/b1_alpha_sensitivity_by_category.csv",
        ("b1_extended", "drift_summary"): "b1_finalisation/extended_b3_analysis/b1_post_calibration_drift_summary.csv",
        ("b1_extended", "drift_matrix"): "b1_finalisation/extended_b3_analysis/b1_post_calibration_drift_matrix_detailed.csv",
        ("b1_extended", "diagnostics"): "b1_finalisation/extended_b3_analysis/b1_toothbrush_and_category_diagnostics.csv",
        ("multiseed", "summary"): "phase_d/statistical_validation/multiseed_method_summary_global.csv",
        ("multiseed", "category"): "phase_d/statistical_validation/multiseed_method_summary_by_category.csv",
        ("multiseed", "condition"): "phase_d/multiseed/metrics_by_condition_3seeds.csv",
        ("multiseed", "predictions"): "phase_d/multiseed/predictions_long_3seeds.csv",
        ("multiseed", "contrasts"): "phase_d/ablations/multiseed_factorial_ablations.csv",
        ("multiseed", "interactions"): "phase_d/ablations/multiseed_factorial_interactions.csv",
        ("multiseed", "bootstrap"): "phase_d/statistical_validation/multiseed_bootstrap_paired_contrasts.csv",
        ("grid_diagnostics", "severity"): "phase_d/grid_diagnostics/grid_fn_by_defect_type.csv",
        ("grid_diagnostics", "scores"): "phase_d/grid_diagnostics/grid_score_distributions_summary.csv",
        ("grid_diagnostics", "coral_spectrum"): "phase_d/grid_diagnostics/coral_spectral_conditioning_all_categories.csv",
        ("grid_diagnostics", "coral_ablations"): "phase_d/grid_diagnostics/coral_diagnostic_ablation_results.csv",
        ("grid_diagnostics", "visual_cases"): "phase_d/grid_visual_cases/grid_visual_cases_manifest.json",
        ("bottle_reconstructed", "manifest"): "phase_d/bottle_reconstructed_exports/bottle_reconstruction_manifest.json",
        ("reproducibility", "manifest"): "phase_d/manifest.json",
        ("reproducibility", "tables"): "phase_d/scientific_tables/tables_manifest.json",
        ("reproducibility", "banks"): "phase_d/multiseed/bank_audit_multiseed.json",
    }
    # Preserve the legacy B3 severity contract by deriving its severity bins from the
    # historical condition export, which includes severity_order in every row.
    if scope == "b3" and detail == "severity" and category:
        path=RESULTS_DIR/"b3"/category.lower()/"metrics_by_condition.csv"
        if not path.is_file(): raise HTTPException(status_code=404, detail="B3 severity data unavailable")
        frame=pd.read_csv(path)
        numeric=[c for c in ("fpr","recall","precision","f1_score","image_auroc","average_precision","pixel_auroc","aupro") if c in frame]
        frame=frame.groupby("severity_order",dropna=False)[numeric].mean().reset_index()
        frame["n_conditions"]=pd.read_csv(path,usecols=["severity_order"]).groupby("severity_order").size().values
        return {"scope":scope,"category":category.lower(),"detail":detail,"provenance":f"b3/{category.lower()}/metrics_by_condition.csv","aggregation":"macro mean by published severity_order","rows":_records_json_safe(frame)}
    relative=old.get((scope,detail)) or new.get((scope,detail))
    # Historical per-category endpoints have the same stable, fixed set of filenames.
    if scope in {"eight_methods","b3"} and category and detail in {"summary","family","severity","condition","latency"}:
        relative=(f"b2_b3/{category.lower()}/test_evaluation/" if scope=="eight_methods" else f"b3/{category.lower()}/")+{
            "summary":"summary_metrics.csv","family":"metrics_by_family.csv","severity":"metrics_by_severity.csv","condition":"metrics_by_condition.csv","latency":"latency_metrics.csv"}[detail]
    if relative is None: raise HTTPException(status_code=422, detail="Unsupported scientific scope/detail")
    path=(RESULTS_DIR/relative).resolve()
    if not path.is_relative_to(RESULTS_DIR.resolve()): raise HTTPException(status_code=422, detail="Invalid scientific resource")
    if not path.is_file(): raise HTTPException(status_code=404, detail=f"Scientific result unavailable: {relative}")
    if path.suffix.lower()==".json":
        payload=json.loads(path.read_text(encoding="utf-8"))
        return {"scope":scope,"category":category,"detail":detail,"provenance":relative,"data":_records_json_safe(payload)}
    filters=(("category",category.lower() if category else None),("method",method),("seed",seed),("condition_slug",condition),("condition",condition),("transformation",transformation))
    def apply_filters(frame):
        for column,value in filters:
            if value is not None and column in frame.columns: frame=frame[frame[column].astype(str).str.casefold()==str(value).casefold()]
        if severity is not None and "severity_order" in frame.columns: frame=frame[pd.to_numeric(frame.severity_order,errors="coerce")==severity]
        return frame
    if path.name in {"predictions_long_3seeds.csv","predictions_long_16_methods.csv"}:
        # Stream the large image-level exports; only filtered rows for this page are retained.
        total=0; selected=[]; start=offset; stop=offset+limit
        for chunk in pd.read_csv(path,low_memory=False,chunksize=25000):
            matched=apply_filters(chunk); count=len(matched); chunk_start=total; chunk_stop=total+count
            if chunk_stop>start and chunk_start<stop:
                selected.append(matched.iloc[max(0,start-chunk_start):min(count,stop-chunk_start)])
            total=chunk_stop
        page=pd.concat(selected,ignore_index=True) if selected else pd.DataFrame()
    else:
        frame=apply_filters(pd.read_csv(path,low_memory=False));total=len(frame);page=frame.iloc[offset:offset+limit]
    if scope=="grid_diagnostics" and detail=="coral_ablations":
        page=page.copy();page["status"]="exploratory_diagnostic_only"
        page["status_note"]="Diagnostic exploratoire uniquement — non validé en production."
    return {"scope":scope,"category":category,"detail":detail,"provenance":relative,"total":total,"limit":limit,"offset":offset,
            "filters":{"method":method,"condition":condition,"seed":seed,"transformation":transformation,"severity":severity},
            "aggregation":"published table values; category macro/micro definitions are preserved by source export",
            "rows":_records_json_safe(page)}


@app.get("/scientific/resources", tags=["Scientific results"], summary="List explicitly downloadable scientific resources")
def scientific_resources():
    resources={
        "phase_c_manifest":"b1_finalisation/manifest.json",
        "phase_d_manifest":"phase_d/manifest.json",
        "phase_c_global_summary":"b1_finalisation/sixteen_methods/summary_global_16_methods.csv",
        "phase_c_budgets":"b1_finalisation/sixteen_methods/budgets_16_methods.csv",
        "phase_c_predictions":"b1_finalisation/sixteen_methods/predictions_long_16_methods.csv",
        "multiseed_summary":"phase_d/statistical_validation/multiseed_method_summary_global.csv",
        "multiseed_predictions":"phase_d/multiseed/predictions_long_3seeds.csv",
        "grid_visual_manifest":"phase_d/grid_visual_cases/grid_visual_cases_manifest.json",
        "bottle_reconstruction_manifest":"phase_d/bottle_reconstructed_exports/bottle_reconstruction_manifest.json",
        "tables_manifest":"phase_d/scientific_tables/tables_manifest.json",
        **{f"grid_panel_{i:02d}":f"phase_d/grid_visual_cases/{name}" for i,name in enumerate([
            "panel_01_tp_universal.png","panel_02_fn_universal.png","panel_03_recovered_by_b1.png",
            "panel_04_lost_after_b3.png","panel_05_coral_fail_adabn_pass.png","panel_06_unfavorable_to_b1.png"],1)},
        **{f"phase_d_table_{i}":f"phase_d/scientific_tables/{name}" for i,name in enumerate([
            "tab_16_methods_global_all_conditions.md","tab_16_methods_global_all_conditions.tex",
            "tab_16_methods_global_neutral_conditions.md","tab_16_methods_global_neutral_conditions.tex",
            "tab_16_methods_global_photometric_shifts.md","tab_16_methods_global_photometric_shifts.tex",
            "tab_phase_d_multiseed_global_photometric_shifts.md","tab_phase_d_multiseed_global_photometric_shifts.tex",
            "tab_phase_d_grid_recall_by_defect_type.md","tab_phase_d_grid_recall_by_defect_type.tex"],1)},
    }
    return {"resources":[{"id":key,"path":path,"url":f"/scientific/files/{key}"} for key,path in resources.items()]}


@app.get("/scientific/files/{resource_id}", tags=["Scientific results"], summary="Download an allow-listed scientific resource")
def download_scientific_resource(resource_id: str):
    from mimetypes import guess_type
    inventory=scientific_resources()["resources"]
    item=next((r for r in inventory if r["id"]==resource_id),None)
    if item is None: raise HTTPException(status_code=404,detail="Scientific resource is not in the download allow-list")
    path=(RESULTS_DIR/item["path"]).resolve()
    if not path.is_relative_to(RESULTS_DIR.resolve()) or not path.is_file():
        raise HTTPException(status_code=404,detail="Scientific resource is unavailable")
    return FileResponse(path,media_type=guess_type(path.name)[0] or "application/octet-stream",filename=path.name)


def _records_json_safe(value):
    if isinstance(value, pd.DataFrame): value=value.to_dict(orient="records")
    if isinstance(value, list): return [_records_json_safe(v) for v in value]
    if isinstance(value, dict): return {str(k):_records_json_safe(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [_records_json_safe(v) for v in value]
    if isinstance(value, (np.bool_,bool)): return bool(value)
    if isinstance(value, (np.integer,int)): return int(value)
    if isinstance(value, (np.floating,float)):
        n=float(value); return n if math.isfinite(n) else None
    return value


@app.get("/calibrations", tags=["Calibration"], summary="List scientific and deployment calibrations")
def calibrations(category: str | None = None):
    out = []
    for cat in ([category.lower()] if category else CATEGORIES):
        if cat not in CATEGORIES: raise HTTPException(status_code=422, detail="Unknown category")
        vanilla_source=ARTIFACTS_DIR/f"{cat}_threshold.json"
        if vanilla_source.is_file():
            item=json.loads(vanilla_source.read_text(encoding="utf-8"))
            out.append({"category":cat,"method":"Vanilla","threshold":item.get("threshold",item.get("threshold_value")),"threshold_protocol":"vanilla_source_q95","memory_bank":"Vanilla","seed":42,"record_type":"source_threshold"})
        b1_source=RESULTS_DIR/"b1_finalisation"/"calibration"/"original_reference"/cat/f"{cat}_b1_source_threshold.json"
        if b1_source.is_file():
            item=json.loads(b1_source.read_text(encoding="utf-8"))
            out.append({"category":cat,"method":"B1","threshold":item.get("b1_source_threshold"),"threshold_protocol":"b1_shared_source_q95","memory_bank":"B1","seed":42,"record_type":"source_threshold","small_sample_limitation_note":item.get("small_sample_limitation_note")})
        for method, path in (("Vanilla+B3", RESULTS_DIR / "b3" / cat / "conformal_thresholds.csv"),
                             *[(f"Vanilla+B2-{v[-1].upper()}+B3", RESULTS_DIR / "b2_b3" / cat / v / "conformal_thresholds.csv") for v in ("b2_a", "b2_b", "b2_c")]):
            if path.exists():
                frame = pd.read_csv(path).replace([np.inf, -np.inf], np.nan)
                frame = frame.astype(object).where(pd.notna(frame), None)
                out.extend({"category": cat, "method": method, **row} for row in frame.to_dict(orient="records"))
        b1_conformal=RESULTS_DIR/"b1_finalisation"/"calibration"/"original_reference"/cat/"conformal_thresholds.csv"
        if b1_conformal.is_file():
            frame=pd.read_csv(b1_conformal).replace([np.inf,-np.inf],np.nan).astype(object).where(pd.notna(pd.read_csv(b1_conformal)),None)
            out.extend({"category":cat,"memory_bank":"B1","seed":42,**row} for row in frame.to_dict(orient="records"))
    with store.connect() as db:
        deployment = []
        for row in db.execute("SELECT * FROM calibrations ORDER BY created_at DESC"):
            item=dict(row); item.pop("metadata_json",None); item.pop("artifact_path",None); deployment.append(item)
    return {"historical": out, "deployment": deployment}


@app.post("/compare", tags=["Scientific results"], summary="Compare methods on the same uploaded image")
async def compare(file: UploadFile = File(...), category: str = Form(...), methods: str = Form(...),
                  lighting_family: str | None = Form(None), lighting_factor: float | None = Form(None),
                  input_condition: str = Form("reference"), apply_synthetic: bool = Form(False)):
    try:
        image = decode_upload(file.filename or "upload.png", await file.read())
        selected = list(dict.fromkeys(json.loads(methods)))
        if not selected or not set(selected) <= set(METHODS): raise ValueError("methods must be selected from supported methods")
        results = [engine.predict(image, category=category, method=m, family=lighting_family, factor=lighting_factor,
                                  input_condition=input_condition, apply_synthetic=apply_synthetic) for m in selected]
        return {"category": category, "methods": results, "same_image": True}
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/calibrate", tags=["Calibration"], summary="Stage a new split-conformal threshold from normal images")
async def calibrate(files: list[UploadFile] = File(...), category: str = Form(...), method: str = Form("Vanilla+B3"),
                    lighting_family: str = Form(...), lighting_factor: float = Form(...),
                    alpha: float = Form(0.05), alignment_files: list[UploadFile] = File(default=[])):
    # New deployment thresholds are staged separately; no scientific threshold is overwritten.
    from src.b3_calibration import conformal_order_rank, conformal_threshold, json_safe_threshold
    from src.serving.engine import _condition_slug, METHOD_VARIANT
    from src.b2_alignment import align_features, align_features_b2b, align_coral, compute_feature_stats, covariance_stats, make_alignment
    from src.patchcore import extract_features, features_to_patches, score_patches
    from src.preprocessing import preprocess_image
    import hashlib, tempfile, torch
    if category.lower() not in CATEGORIES or method not in METHODS:
        raise HTTPException(status_code=422, detail="Unsupported category or method")
    if method not in METHOD_CONFORMAL:
        raise HTTPException(status_code=422, detail="Choose a B3 method for conformal calibration")
    if lighting_family not in TRANSFORMATIONS or float(lighting_factor) not in TRANSFORMATIONS[lighting_family][1]:
        raise HTTPException(status_code=422, detail="Condition must match one evaluated photometric condition")
    if not 0 < alpha < 1 or not 1 <= len(files) <= 500 or len(alignment_files) > 500:
        raise HTTPException(status_code=422, detail="alpha must be in (0,1); provide 1–500 B3 images and at most 500 B2 images")
    variant=METHOD_VARIANT[method]
    if variant in {"b2_a","b2_c"} and len(alignment_files)<2:
        raise HTTPException(status_code=422, detail="B2-A and B2-C need at least two independent B2 alignment images, separate from the B3 calibration lot.")
    if variant=="b2_b" and alignment_files:
        raise HTTPException(status_code=422, detail="B2-B is per-image and does not use a target B2 lot.")
    started = time.perf_counter(); scores = []
    alignment_artifact_path=None; alignment_override=None
    try:
        b3_images=[]; b3_hashes=[]
        for file in files:
            raw=await file.read(); image=decode_upload(file.filename or "upload.png",raw)
            b3_images.append(image); b3_hashes.append(hashlib.sha256(np.asarray(image).tobytes()).hexdigest())
        b2_images=[]; b2_hashes=[]
        for file in alignment_files:
            raw=await file.read(); image=decode_upload(file.filename or "alignment.png",raw)
            b2_images.append(image); b2_hashes.append(hashlib.sha256(np.asarray(image).tobytes()).hexdigest())
        if len(set(b3_hashes)) != len(b3_hashes) or len(set(b2_hashes)) != len(b2_hashes) or set(b3_hashes)&set(b2_hashes):
            raise ValueError("B2 alignment and B3 calibration lots must contain distinct image content.")
        bundle=engine._get_bundle(category.lower(), METHOD_BANK[method])
        source=None; alignment_override=None
        if variant:
            source_path=RESULTS_DIR/"b2_b3"/category.lower()/variant/"alignment_stats"/"source_stats.pt"
            source=torch.load(source_path,map_location="cpu",weights_only=True)
            if variant in {"b2_a","b2_c"}:
                with tempfile.TemporaryDirectory(prefix="lightshift-b2-") as temp_dir:
                    b2_paths=[]
                    for i,image in enumerate(b2_images):
                        p=Path(temp_dir)/f"b2_{i}.png"; image.save(p); b2_paths.append(p)
                    if variant=="b2_a":
                        target=compute_feature_stats(b2_paths,bundle.extractor)
                        alignment_override={"variant":"b2_a","target":target}
                    else:
                        target_cov=covariance_stats(b2_paths,bundle.extractor)
                        alignment_override={"variant":"b2_c","params":make_alignment(source,target_cov)}
        if alignment_override:
            alignment_artifact_path=Path(os.getenv("LIGHTSHIFT_CALIBRATION_DIR","data/platform/calibrations"))/f"{__import__('uuid').uuid4()}.alignment.pt"
            alignment_artifact_path.parent.mkdir(parents=True,exist_ok=True)
            torch.save(alignment_override,alignment_artifact_path)
        for image in b3_images:
            features=extract_features(preprocess_image(image),bundle.extractor)
            if variant=="b2_a": features=align_features(features,source,alignment_override["target"])
            elif variant=="b2_b": features=align_features_b2b(features,source)
            elif variant=="b2_c": features=align_coral(features,alignment_override["params"])
            scores.append(score_patches(features_to_patches(features),bundle.knn)[0])
        threshold = conformal_threshold(scores, alpha)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    import uuid
    calibration_id = str(uuid.uuid4()); created = store.utcnow()
    root = Path(os.getenv("LIGHTSHIFT_CALIBRATION_DIR", "data/platform/calibrations")); root.mkdir(parents=True, exist_ok=True)
    payload = {"calibration_id": calibration_id, "category": category.lower(), "method": method,
               "memory_bank": METHOD_BANK[method], "seed": METHOD_SEED[method],
               "alignment": METHOD_REGISTRY[method]["alignment"],
               "lighting_family": lighting_family, "lighting_factor": float(lighting_factor), "alpha": alpha,
               "n": len(scores), "rank": conformal_order_rank(len(scores), alpha),
               "threshold": json_safe_threshold(threshold), "threshold_is_infinite": math.isinf(threshold),
               "decision_rule": "score > threshold", "created_at": created,
               "source": "deployment-uploaded-normal-images", "scores": scores,
               "alignment_image_count":len(alignment_files), "alignment_artifact_path":str(alignment_artifact_path) if alignment_artifact_path else None,
               "images_saved": False, "elapsed_seconds": time.perf_counter()-started,
               "warning": "Finite-sample guarantee requires exchangeable calibration and future normal images under the same condition."}
    path = root / f"{calibration_id}.json"; path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with store.connect() as db:
        db.execute("INSERT INTO calibrations VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            calibration_id, created, category.lower(), method, lighting_family, float(lighting_factor), alpha,
            len(scores), payload["rank"], payload["threshold"], "staged", str(path), json.dumps(payload, allow_nan=False)))
    try:
        from src.tracking.mlflow_client import log_deployment_calibration
        log_deployment_calibration(payload, str(path))
    except Exception as exc:
        with store.connect() as db:
            db.execute("INSERT INTO service_events(created_at,level,service,message) VALUES(?,?,?,?)",
                       (store.utcnow(), "warning", "mlflow", str(exc)[:1000]))
    public={k: v for k, v in payload.items() if k != "scores"}
    public["score_values"]=scores
    public["status"]="staged"
    return public


@app.post("/calibrations/{calibration_id}/activate", tags=["Calibration"], summary="Activate a staged deployment calibration")
def activate_calibration(calibration_id: str):
    with store.connect() as db:
        row = db.execute("SELECT * FROM calibrations WHERE calibration_id=?", (calibration_id,)).fetchone()
        if row is None: raise HTTPException(status_code=404, detail="Calibration not found")
        if row["threshold"] is None or not math.isfinite(float(row["threshold"])):
            raise HTTPException(status_code=409, detail="This calibration has an infinite threshold and cannot be activated. Add enough distinct normal images to obtain a finite threshold; at alpha=0.05, at least 19 are required.")
        db.execute("UPDATE calibrations SET status='inactive' WHERE category=? AND method=? AND lighting_family=? AND lighting_factor=? AND status='active'",
                   (row["category"],row["method"],row["lighting_family"],row["lighting_factor"]))
        db.execute("UPDATE calibrations SET status='active' WHERE calibration_id=?", (calibration_id,))
    return {"calibration_id": calibration_id, "status": "active"}


@app.get("/monitoring/drift", tags=["Monitoring"], summary="Detect score-distribution drift against a historical reference")
def detect_drift(category: str, method: str, limit: int = Query(100, ge=5, le=5000)):
    from scipy.stats import ks_2samp, wasserstein_distance
    category = category.lower()
    if category not in CATEGORIES or method not in METHODS: raise HTTPException(status_code=422, detail="Unsupported category/method")
    if method not in engine.available_methods(category): raise HTTPException(status_code=422, detail="Method artifacts are unavailable for this category")
    recent = [r["score"] for r in store.records(limit=limit, category=category, method=method, source_mode="production")]
    bank=METHOD_BANK[method];variant=METHOD_VARIANT[method]
    if bank=="Vanilla" and variant is None:
        source=RESULTS_DIR/"baseline"/category/"calibration_scores.csv"
        if not source.is_file(): raise HTTPException(status_code=404,detail="Reference score sample unavailable")
        reference=pd.read_csv(source)
        baseline=reference.loc[reference.prediction.astype(str).str.lower().isin(["normale","normal"]),"score"].dropna().to_numpy(float)
        reference_name="historical calibration_source Vanilla scores"
    elif bank=="B1":
        source=RESULTS_DIR/"b1_finalisation"/"calibration"/"original_reference"/category/f"{category}_b1_calibration_source_scores.csv"
        if not source.is_file(): raise HTTPException(status_code=404,detail="B1 source score reference is unavailable")
        column={None:"b1_score","b2_a":"b1_b2_a_score","b2_b":"b1_b2_b_score","b2_c":"b1_b2_c_score"}[variant]
        reference=pd.read_csv(source)
        baseline=reference[column].dropna().to_numpy(float)
        reference_name=f"historical B1 calibration_source score column {column}"
    else:
        source=RESULTS_DIR/"b2_b3"/category/variant/"calibration_scores.csv"
        if not source.is_file(): raise HTTPException(status_code=404,detail="B2 reference score export is unavailable")
        reference=pd.read_csv(source)
        mask=reference.transformation.eq("Brightness") & np.isclose(reference.factor.astype(float),1.0)
        baseline=reference.loc[mask,"score"].dropna().to_numpy(float)
        reference_name="historical target_b3 neutral-condition normal calibration scores"
    if len(recent) < 5: return {"status": "insufficient_data", "n_recent": len(recent), "n_reference": len(baseline)}
    ks = ks_2samp(baseline, recent); distance = wasserstein_distance(baseline, recent)
    relative_mean = abs(float(np.mean(recent)-np.mean(baseline))) / max(float(np.std(baseline)), 1e-8)
    # Thresholds fixed before seeing a deployment sample: KS p<0.01 and mean shift > 0.5 reference SD.
    level = "alert" if ks.pvalue < 0.01 and relative_mean > 0.5 else "watch" if ks.pvalue < 0.01 or relative_mean > 0.5 else "stable"
    report = {"status": level, "n_recent": len(recent), "n_reference": len(baseline), "ks_statistic": float(ks.statistic),
              "ks_pvalue": float(ks.pvalue), "wasserstein": float(distance), "standardized_mean_shift": relative_mean,
              "reference_source": str(source.relative_to(RESULTS_DIR)), "reference_description":reference_name,
              "memory_bank":bank,"seed":42,"thresholds": {"ks_pvalue": 0.01, "standardized_mean_shift": 0.5},
              "recommendation": "Review the lighting and validate normal samples before recalibration." if level == "alert" else None}
    with store.connect() as db:
        db.execute("INSERT INTO drift_alerts(created_at,category,method,calibration_version,sample_count,reference_count,ks_stat,ks_pvalue,wasserstein,mean_shift,alert_level,detail_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                   (store.utcnow(),category,method,"historical-baseline",len(recent),len(baseline),float(ks.statistic),float(ks.pvalue),float(distance),relative_mean,level,json.dumps(report)))
    return report
