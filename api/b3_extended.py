"""Read-only, allow-listed API for the published B3 Extended studies."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse

from src.config import CATEGORIES, RESULTS_DIR
from src.serving.engine import METHODS

router = APIRouter(prefix="/b3-extended", tags=["B3 Extended Science"])
B3_ROOT = RESULTS_DIR / "b3_extended"
SCOPES = {"photometric_shifts", "all_conditions", "neutral_conditions"}
FILTER_CATEGORIES = {*CATEGORIES, "global_macro"}
STUDY_ORDER = (
    "sample_size", "beta_analysis", "monte_carlo", "alpha_sensitivity",
    "toothbrush_analysis", "bootstrap", "contamination", "post_calibration_drift",
)
STUDY_IDS = set(STUDY_ORDER)
FILTER_COLUMNS = {
    "category": ("category",),
    "method": ("method", "left_method", "right_method"),
    "scope": ("scope",),
    "n": ("n", "n_b3_calibration", "n_total_budget"),
    "alpha": ("alpha",),
    "metric": ("metric",),
    "transformation": ("transformation", "cal_transformation", "eval_transformation"),
    "condition": ("condition", "cal_condition", "eval_condition"),
    "cal_condition": ("cal_condition",),
    "eval_condition": ("eval_condition",),
    "family": ("family", "transformation"),
    "severity": ("severity_order", "eval_severity_order"),
    "distribution": ("distribution",),
    "regime": ("regime", "separation_regime"),
    "pair": ("pair_label", "pair_role"),
}


def _json_safe(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number):
            return None
        if math.isinf(number):
            return "+Infinity" if number > 0 else "-Infinity"
        return number
    if isinstance(value, Path):
        return value.as_posix()
    return value


@lru_cache(maxsize=4)
def _manifest_for(mtime_ns: int, size: int) -> dict[str, Any]:
    del mtime_ns, size
    path = B3_ROOT / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="B3 Extended results manifest is unavailable.") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="B3 Extended manifest could not be read.") from exc
    if not isinstance(manifest.get("studies"), dict):
        raise HTTPException(status_code=500, detail="B3 Extended manifest has an invalid study index.")
    return manifest


def _manifest() -> dict[str, Any]:
    path = B3_ROOT / "manifest.json"
    try:
        stat = path.stat()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="B3 Extended results manifest is unavailable.") from exc
    return _manifest_for(stat.st_mtime_ns, stat.st_size)


def _study(study_id: str) -> dict[str, Any]:
    if study_id not in STUDY_IDS:
        raise HTTPException(status_code=404, detail=f"Unknown B3 Extended study '{study_id}'.")
    entry = _manifest().get("studies", {}).get(study_id)
    if not isinstance(entry, dict):
        raise HTTPException(status_code=404, detail=f"Study '{study_id}' is not present in the manifest.")
    return entry


def _safe_path(relative: str, allowed: set[str]) -> Path:
    if not isinstance(relative, str) or relative not in allowed:
        raise HTTPException(status_code=404, detail="The requested research file is not in the published manifest.")
    posix = PurePosixPath(relative)
    if posix.is_absolute() or ".." in posix.parts or "\\" in relative:
        raise HTTPException(status_code=404, detail="The requested research file is not available.")
    if posix.parts[:2] != ("results", "b3_extended") or len(posix.parts) < 3:
        raise HTTPException(status_code=404, detail="The requested research file is not available.")
    root = B3_ROOT.resolve()
    path = (root / Path(*posix.parts[2:])).resolve()
    if not path.is_relative_to(root):
        raise HTTPException(status_code=404, detail="The requested research file is not available.")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="The published research file is missing.")
    return path


@lru_cache(maxsize=8)
def _read_csv(path_text: str, mtime_ns: int, size: int) -> pd.DataFrame:
    del mtime_ns, size
    try:
        return pd.read_csv(path_text, low_memory=False)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="The published result table is missing.") from exc
    except (OSError, pd.errors.ParserError, UnicodeError) as exc:
        raise HTTPException(status_code=500, detail="The published result table could not be parsed.") from exc


def _csv(relative: str, allowed: set[str]) -> pd.DataFrame:
    path = _safe_path(relative, allowed)
    stat = path.stat()
    return _read_csv(str(path), stat.st_mtime_ns, stat.st_size)


def _strict_json(data: Any, *, cache_seconds: int = 120) -> JSONResponse:
    return JSONResponse(
        content=_json_safe(data),
        headers={"Cache-Control": f"public, max-age={cache_seconds}"},
    )


@router.get("/manifest", summary="Published B3 Extended manifest")
def get_manifest():
    return _strict_json(_manifest(), cache_seconds=300)


@router.get("/summary", summary="Executive findings and study status")
def get_summary():
    manifest = _manifest()
    files = set(manifest.get("global_summary_files", []))
    findings_rel = next((path for path in files if path.endswith("/executive_key_findings.json")), None)
    status_rel = next((path for path in files if path.endswith("/study_status_overview.csv")), None)
    if findings_rel is None or status_rel is None:
        raise HTTPException(status_code=404, detail="The published global summary files are unavailable.")
    findings_path = _safe_path(findings_rel, files)
    status_path = _safe_path(status_rel, files)
    try:
        findings = json.loads(findings_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="Executive findings could not be read.") from exc
    status = _csv(status_rel, files).to_dict(orient="records")
    return _strict_json({"findings": findings, "study_status": status, "provenance": "B3 Extended published manifest and source files"})


@router.get("/beta-curve", summary="Analytical Beta density and CDF from the published parameter grid")
def get_beta_curve(n: int = Query(..., ge=0, le=100000), alpha: float = Query(0.05, gt=0, lt=1), points: int = Query(121, ge=25, le=401)):
    if not math.isfinite(alpha):
        raise HTTPException(status_code=422, detail="alpha must be finite and between 0 and 1.")
    item = _study("beta_analysis")
    allowed = {path for paths in item.get("files", {}).values() for path in paths if path.endswith(".csv")}
    relative = "results/b3_extended/beta_analysis/beta_detailed_grid.csv"
    if relative not in allowed:
        raise HTTPException(status_code=404, detail="The Beta parameter grid is not published.")
    df = _csv(relative, allowed)
    rows = df.loc[(pd.to_numeric(df["n"], errors="coerce") == n) & np.isclose(pd.to_numeric(df["alpha"], errors="coerce"), alpha, rtol=0, atol=1e-12)]
    if rows.empty:
        raise HTTPException(status_code=404, detail="No Beta result exists for this sample size and alpha.")
    row = rows.iloc[0].to_dict()
    applicable = str(row.get("beta_applicable", "")).strip().lower() in {"true", "1"}
    response: dict[str, Any] = {"n": n, "alpha": alpha, "summary": row, "available": False, "curve": []}
    if not applicable:
        response["note"] = "The published conformal threshold is infinite for this configuration; the continuous finite-threshold Beta law is not applicable."
        return _strict_json(response)
    try:
        shape_a, shape_b = float(row["beta_a"]), float(row["beta_b"])
        if not (math.isfinite(shape_a) and math.isfinite(shape_b) and shape_a > 0 and shape_b > 0):
            raise ValueError
        from scipy.stats import beta as beta_distribution
        xs = np.linspace(0.0001, 0.9999, points)
        pdf = beta_distribution.pdf(xs, shape_a, shape_b)
        cdf = beta_distribution.cdf(xs, shape_a, shape_b)
        response["available"] = True
        response["shape"] = {"a": shape_a, "b": shape_b}
        response["curve"] = [{"x": float(x), "pdf": float(y), "cdf": float(z)} for x, y, z in zip(xs, pdf, cdf)]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(status_code=500, detail="The published Beta shape parameters are invalid.") from exc
    return _strict_json(response)


@router.get("/studies", summary="List the eight B3 Extended studies")
def list_studies():
    manifest = _manifest()
    studies = []
    for study_id in STUDY_ORDER:
        item = manifest.get("studies", {}).get(study_id)
        if not isinstance(item, dict):
            continue
        studies.append({
            "study_id": study_id,
            "title": item.get("title", study_id),
            "status": item.get("status", "unavailable"),
            "data_provenance": item.get("data_provenance"),
            "limitations": item.get("limitations", []),
            "key_outputs": item.get("key_outputs", {}),
        })
    return _strict_json({"count": len(studies), "studies": studies})


@router.get("/studies/{study_id}", summary="Study metadata and protocol configuration")
def get_study(study_id: str):
    item = _study(study_id)
    config_rel = item.get("config_file")
    config = None
    if config_rel:
        allowed = {config_rel}
        path = _safe_path(config_rel, allowed)
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=500, detail="The study configuration could not be read.") from exc
    return _strict_json({"study_id": study_id, "metadata": item, "config": config})


@router.get("/studies/{study_id}/table", summary="Filter and page one manifest-listed study CSV")
def get_study_table(
    study_id: str,
    file: str = Query(..., min_length=1, max_length=180),
    category: str | None = None,
    method: str | None = None,
    scope: str | None = None,
    n: int | None = Query(None, ge=0, le=100000),
    alpha: float | None = Query(None, gt=0, lt=1),
    metric: str | None = None,
    transformation: str | None = None,
    condition: str | None = None,
    cal_condition: str | None = None,
    eval_condition: str | None = None,
    family: str | None = None,
    severity: str | None = None,
    distribution: str | None = None,
    regime: str | None = None,
    pair: str | None = None,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0, le=100000),
):
    item = _study(study_id)
    if category is not None and category not in FILTER_CATEGORIES:
        raise HTTPException(status_code=422, detail="category must be bottle, grid, toothbrush, or global_macro where an aggregate row exists.")
    if method is not None and method not in METHODS:
        raise HTTPException(status_code=422, detail="Unsupported method.")
    if scope is not None and scope not in SCOPES:
        raise HTTPException(status_code=422, detail="scope must be photometric_shifts, all_conditions, or neutral_conditions.")
    if alpha is not None and not math.isfinite(alpha):
        raise HTTPException(status_code=422, detail="alpha must be finite and between 0 and 1.")

    allowed = {path for paths in item.get("files", {}).values() for path in paths if path.endswith(".csv")}
    relative = f"results/b3_extended/{study_id}/{file}"
    if PurePosixPath(file).is_absolute() or ".." in PurePosixPath(file).parts or "\\" in file:
        raise HTTPException(status_code=404, detail="The requested result table is not available.")
    if relative not in allowed:
        raise HTTPException(status_code=404, detail="This CSV is not published for the selected study.")
    df = _csv(relative, allowed)
    requested = {
        "category": category, "method": method, "scope": scope, "n": n, "alpha": alpha,
        "metric": metric, "transformation": transformation, "condition": condition,
        "cal_condition": cal_condition, "eval_condition": eval_condition,
        "family": family, "severity": severity, "distribution": distribution,
        "regime": regime, "pair": pair,
    }
    applied: dict[str, str | int | float] = {}
    for key, value in requested.items():
        if value is None:
            continue
        columns = FILTER_COLUMNS[key]
        column = next((col for col in columns if col in df.columns), None)
        if column is None:
            raise HTTPException(status_code=422, detail=f"Filter '{key}' is not supported by this table.")
        if key in {"n", "alpha", "severity"}:
            numeric = pd.to_numeric(df[column], errors="coerce")
            if not np.isclose(numeric, float(value), rtol=0, atol=1e-12).any():
                raise HTTPException(status_code=422, detail=f"Unsupported value for filter '{key}'.")
            df = df.loc[np.isclose(numeric, float(value), rtol=0, atol=1e-12)]
        elif key == "method" and column in {"left_method", "right_method"}:
            mask = pd.Series(False, index=df.index)
            for candidate in ("left_method", "right_method"):
                if candidate in df.columns:
                    mask |= df[candidate].astype(str).eq(str(value))
            if not mask.any():
                raise HTTPException(status_code=422, detail="The selected method does not appear in this table.")
            df = df.loc[mask]
        else:
            if not df[column].astype(str).eq(str(value)).any():
                raise HTTPException(status_code=422, detail=f"Unsupported value for filter '{key}'.")
            df = df.loc[df[column].astype(str).eq(str(value))]
        applied[key] = value

    total = len(df)
    rows = df.iloc[offset:offset + limit].to_dict(orient="records")
    return _strict_json({
        "study_id": study_id,
        "file": file,
        "columns": list(df.columns),
        "filters": applied,
        "total": total,
        "offset": offset,
        "limit": limit,
        "rows": rows,
    }, cache_seconds=120)


@router.get("/files", summary="Download a manifest-listed B3 Extended CSV or figure")
def get_study_file(study_id: str = Query(...), file: str = Query(..., min_length=1, max_length=220)):
    manifest = _manifest()
    global_files = set(manifest.get("global_summary_files", []))
    if study_id == "global_summary":
        allowed = global_files
    else:
        item = _study(study_id)
        allowed = {item.get("config_file", "")}
        allowed.update(path for group in item.get("files", {}).values() for path in group)
    relative = f"results/b3_extended/{study_id}/{file}" if study_id != "global_summary" else f"results/b3_extended/{file}"
    path = _safe_path(relative, allowed)
    media_type = "image/png" if path.suffix.lower() == ".png" else "text/csv; charset=utf-8" if path.suffix.lower() == ".csv" else "application/json"
    return FileResponse(path, media_type=media_type, filename=path.name, headers={"Cache-Control": "public, max-age=300"})


@router.get("/figures", summary="Allow-listed figure URL and metadata")
def list_figures(study_id: str = Query(...)):
    item = _study(study_id)
    figures = [path.removeprefix(f"results/b3_extended/{study_id}/")
               for group in item.get("files", {}).values() for path in group if path.lower().endswith(".png")]
    return _strict_json({"study_id": study_id, "figures": figures})
