"""Cached inference adapter over the repository's verified PatchCore methods."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.b2_alignment import align_coral, align_features, align_features_b2b, make_alignment
from src.b3_calibration import json_safe_threshold
from src.config import ALPHA, ARTIFACTS_DIR, CATEGORIES, PROJECT_DIR, RESULTS_DIR
from src.lighting_shift import TRANSFORMATIONS
from src.patchcore import (create_anomaly_map, extract_features, features_to_patches,
                           fit_knn, load_feature_extractor, score_patches)
from src.preprocessing import load_image, preprocess_image

ALIGNMENTS = (None, "b2_a", "b2_b", "b2_c")
_ALIGNMENT_LABELS = ((None, None), ("B2-A", "b2_a"), ("B2-B", "b2_b"), ("B2-C", "b2_c"))
METHODS = tuple(
    f"{bank}{'+' + label if label else ''}{'+B3' if with_b3 else ''}"
    for bank in ("Vanilla", "B1")
    for with_b3 in (False, True)
    for label, _variant in _ALIGNMENT_LABELS
)
METHOD_VARIANT = {
    method: variant
    for bank in ("Vanilla", "B1")
    for label, variant in _ALIGNMENT_LABELS
    for with_b3 in (False, True)
    for method in [f"{bank}{'+' + label if label else ''}{'+B3' if with_b3 else ''}"]
}
METHOD_BANK = {method: ("B1" if method.startswith("B1") else "Vanilla") for method in METHODS}
METHOD_SEED = {method: 42 for method in METHODS}
METHOD_CONFORMAL = {method for method in METHODS if method.endswith("+B3")}
METHOD_REGISTRY = {
    method: {
        "method": method,
        "memory_bank": METHOD_BANK[method],
        "alignment": next((label for label, variant in _ALIGNMENT_LABELS if variant == METHOD_VARIANT[method]), None),
        "uses_b3": method in METHOD_CONFORMAL,
        "seed": METHOD_SEED[method],
        "operational": True,
        "score": "max_nearest_neighbor_distance",
    }
    for method in METHODS
}
TRANSFORM_KEYS = {"brightness": "Brightness", "contrast": "Contrast", "gamma": "Gamma",
                  "color temperature": "Color Temperature", "color_temperature": "Color Temperature",
                  "directional shading": "Directional Shading", "directional_shading": "Directional Shading"}
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_IMAGE_SIDE = 8192


def condition_label(family: str | None, factor: float | None) -> str:
    return "neutral" if family is None else f"{family}:{float(factor):g}"


def _threshold(value) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return math.inf
    return float(value)


@dataclass
class CategoryBundle:
    extractor: object
    memory_bank: torch.Tensor
    knn: object
    memory_bank_sha256: str


class PatchCoreEngine:
    """Loads pretrained weights, memory banks and fixed science artifacts once."""
    def __init__(self):
        self._lock = threading.RLock()
        self._extractor = None
        self._bundles: dict[tuple[str, str], CategoryBundle] = {}
        self._alignment: dict[tuple[str, str, str, float], object] = {}
        self._thresholds: dict[tuple[str, str, str, float], float] = {}

    def health(self) -> dict:
        weights_path = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
        banks = {
            c: {
                bank: (ARTIFACTS_DIR / (f"{c}_memory_bank.pt" if bank == "Vanilla" else f"{c}_memory_bank_b1.pt")).is_file()
                for bank in ("Vanilla", "B1")
            }
            for c in CATEGORIES
        }
        thresholds = {c: (ARTIFACTS_DIR / f"{c}_threshold.json").is_file() for c in CATEGORIES}
        per_category = {c: self.available_methods(c, weights_path) for c in CATEGORIES}
        common_methods = [m for m in METHODS if all(m in per_category[c] for c in CATEGORIES)]
        models_ready = all(banks[c]["Vanilla"] for c in CATEGORIES) and weights_path.is_file()
        complete = all(len(per_category[c]) == len(METHODS) for c in CATEGORIES)
        any_method = any(per_category[c] for c in CATEGORIES)
        engine_state = "fully_operational" if complete else ("partially_operational" if any_method else "unavailable")
        return {
            # Preserve `status` and `engine` ("ready" / "artifacts_missing") for frontend & API compatibility.
            "status": "ok",
            "api": "available",
            "engine": "ready" if models_ready else "artifacts_missing",
            "engine_status": engine_state,
            "all_methods_available": complete,
            "weights_available": weights_path.is_file(),
            "memory_banks": banks,
            "scientific_thresholds": thresholds,
            "categories": CATEGORIES,
            "methods": common_methods,
            "methods_by_category": per_category,
            "method_count_by_category": {c: len(per_category[c]) for c in CATEGORIES},
            "method_count_expected": len(METHODS),
            "all_methods_available_by_category": {c: len(per_category[c]) == len(METHODS) for c in CATEGORIES},
            "model_version": "resnet18-imagenet1k-v1-layer2-layer3-coreset10-seed42",
            "artifact_versions": self._artifact_versions(),
        }

    @staticmethod
    def available_methods(category: str, weights_path: Path | None = None) -> list[str]:
        if category not in CATEGORIES: return []
        weights_path = weights_path or Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
        bank_ok=(ARTIFACTS_DIR/f"{category}_memory_bank.pt").is_file()
        if not bank_ok or not weights_path.is_file(): return []
        available=[]
        for bank in ("Vanilla", "B1"):
            bank_path=ARTIFACTS_DIR/(f"{category}_memory_bank.pt" if bank=="Vanilla" else f"{category}_memory_bank_b1.pt")
            source_thr=ARTIFACTS_DIR/f"{category}_threshold.json" if bank=="Vanilla" else RESULTS_DIR/"b1_finalisation"/"calibration"/"original_reference"/category/f"{category}_b1_source_threshold.json"
            if not bank_path.is_file() or not source_thr.is_file(): continue
            b1_cal=RESULTS_DIR/"b1_finalisation"/"calibration"/"original_reference"/category
            for label, variant in ((None,None),("B2-A","b2_a"),("B2-B","b2_b"),("B2-C","b2_c")):
                method=f"{bank}{'+'+label if label else ''}"
                folder=RESULTS_DIR/"b2_b3"/category/(variant or "")
                alignment=folder/"alignment_stats"
                stats=True if variant is None else (alignment/"source_stats.pt").is_file()
                if variant in {"b2_a","b2_c"}:
                    expected = {f"target_b2_{_condition_slug(name, factor)}.pt" for name, (_, factors) in TRANSFORMATIONS.items() for factor in factors}
                    stats = stats and expected.issubset({p.name for p in alignment.glob("target_b2_*.pt")})
                if not stats: continue
                available.append(method)
                conf_path=(RESULTS_DIR/"b3"/category/"conformal_thresholds.csv" if bank=="Vanilla" and variant is None else
                    RESULTS_DIR/"b2_b3"/category/variant/"conformal_thresholds.csv" if bank=="Vanilla" else b1_cal/"conformal_thresholds.csv")
                if conf_path.is_file(): available.append(method+"+B3")
        return [m for m in METHODS if m in available]

    @staticmethod
    def _artifact_versions():
        versions = {}
        for path in sorted(ARTIFACTS_DIR.rglob("*_memory_bank*.pt")):
            stat = path.stat()
            versions[path.relative_to(ARTIFACTS_DIR).as_posix()] = {"file": path.name, "size_bytes": stat.st_size,
                                   "modified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stat.st_mtime))}
        return versions

    def _get_bundle(self, category: str, bank_family: str = "Vanilla") -> CategoryBundle:
        category = category.lower()
        if category not in CATEGORIES:
            raise ValueError(f"Unsupported category: {category}")
        if bank_family not in {"Vanilla", "B1"}:
            raise ValueError(f"Unsupported memory bank: {bank_family}")
        key=(category,bank_family)
        with self._lock:
            if key not in self._bundles:
                if self._extractor is None:
                    self._extractor = load_feature_extractor()
                bank_path = ARTIFACTS_DIR / (f"{category}_memory_bank.pt" if bank_family=="Vanilla" else f"{category}_memory_bank_b1.pt")
                if not bank_path.is_file():
                    raise FileNotFoundError(f"Memory bank is missing: {bank_path}")
                bank = torch.load(bank_path, map_location="cpu", weights_only=True)
                if bank.ndim != 2 or bank.shape[1] != 384 or not torch.isfinite(bank).all():
                    raise ValueError(f"Invalid memory bank: {category}")
                digest=hashlib.sha256(bank_path.read_bytes()).hexdigest()
                self._bundles[key] = CategoryBundle(self._extractor, bank, fit_knn(bank), digest)
            return self._bundles[key]

    def _alignment_for(self, category, variant, family, factor):
        key = (category, variant, family, float(factor))
        if key not in self._alignment:
            folder = RESULTS_DIR / "b2_b3" / category / variant / "alignment_stats"
            source_path = folder / "source_stats.pt"
            if not source_path.is_file():
                raise FileNotFoundError(f"B2 source statistics missing: {source_path}")
            source = torch.load(source_path, map_location="cpu", weights_only=True)
            if variant == "b2_b":
                self._alignment[key] = (source, None)
            else:
                target_path = folder / f"target_b2_{_condition_slug(family, factor)}.pt"
                if not target_path.is_file():
                    raise FileNotFoundError(f"B2 alignment statistics missing: {target_path}")
                target = torch.load(target_path, map_location="cpu", weights_only=True)
                params = make_alignment(source, target) if variant == "b2_c" else target
                self._alignment[key] = (source, params)
        return self._alignment[key]

    def _align(self, category, method, features, family, factor, override=None):
        variant = METHOD_VARIANT[method]
        if variant is None:
            return features
        source, params = self._alignment_for(category, variant, family, factor)
        if variant == "b2_a":
            return align_features(features, source, override["target"] if override else params)
        if variant == "b2_b":
            return align_features_b2b(features, source)
        return align_coral(features, override["params"] if override else params)

    def _load_threshold(self, category, method, family, factor):
        key = (category, method, family or "", float(factor or 1.0))
        if key in self._thresholds:
            return self._thresholds[key]
        bank=METHOD_BANK[method]
        if method in METHOD_CONFORMAL:
            variant = METHOD_VARIANT[method]
            path = (RESULTS_DIR / "b3" / category / "conformal_thresholds.csv") if bank=="Vanilla" and variant is None else (
                RESULTS_DIR / "b2_b3" / category / variant / "conformal_thresholds.csv") if bank=="Vanilla" else (
                RESULTS_DIR / "b1_finalisation" / "calibration" / "original_reference" / category / "conformal_thresholds.csv")
            frame = pd.read_csv(path)
            mask = frame.transformation.eq(family) & np.isclose(frame.factor.astype(float), float(factor))
            # Historical Vanilla exports use older PatchCore labels; Phase C B1
            # exports use the canonical serving IDs and must be method-filtered.
            if bank=="B1" and "method" in frame.columns: mask &= frame.method.eq(method)
            if not mask.any():
                raise ValueError(f"No calibrated threshold for {condition_label(family, factor)}")
            threshold = _threshold(frame.loc[mask, "threshold"].iloc[0])
        else:
            if bank=="Vanilla":
                path = ARTIFACTS_DIR / f"{category}_threshold.json"
                payload = json.loads(path.read_text(encoding="utf-8"))
                threshold = float(payload.get("threshold", payload.get("threshold_value")))
            else:
                path=RESULTS_DIR/"b1_finalisation"/"calibration"/"original_reference"/category/f"{category}_b1_source_threshold.json"
                payload=json.loads(path.read_text(encoding="utf-8")); threshold=float(payload["b1_source_threshold"])
        self._thresholds[key] = threshold
        return threshold

    def predict(self, image: Image.Image, *, category: str, method: str,
                family: str | None, factor: float | None,
                input_condition: str = "reference", apply_synthetic: bool = False,
                calibration_id: str | None = None) -> dict:
        category, method = category.lower(), method
        if method not in METHODS:
            raise ValueError("Unknown method")
        if method not in self.available_methods(category.lower()):
            raise FileNotFoundError(f"Method {method} is unavailable for category {category}; check its bank, alignment statistics and matching thresholds.")
        if input_condition not in {"reference", "acquired_shift"}:
            raise ValueError("input_condition must be reference or acquired_shift")
        family = TRANSFORM_KEYS.get(str(family).strip().lower(), family) if family else None
        if family is None and (METHOD_VARIANT[method] is not None or method in METHOD_CONFORMAL):
            # Neutral-condition target statistics and B3 thresholds are keyed by family.
            family, factor = "Brightness", 1.0
        if family is None:
            factor = 1.0
        else:
            if family not in TRANSFORMATIONS or factor is None or float(factor) not in TRANSFORMATIONS[family][1]:
                raise ValueError("Unsupported photometric family/factor; use an evaluated condition")
            factor = float(factor)
        if input_condition == "acquired_shift" and apply_synthetic:
            raise ValueError("A second synthetic transformation is not allowed for an acquired shifted image")
        original = image.convert("RGB")
        if original.width > MAX_IMAGE_SIDE or original.height > MAX_IMAGE_SIDE:
            raise ValueError("Image dimensions must not exceed 8192 x 8192 pixels")
        transformed = original
        if apply_synthetic and family:
            transformed = TRANSFORMATIONS[family][0](original, factor)
        # An acquired image is already in the named target condition; never perturb again.
        scoring_family = family if family else None
        scoring_factor = factor
        from src.monitoring.store import connect
        with connect() as db:
            if calibration_id:
                active = db.execute("SELECT * FROM calibrations WHERE calibration_id=? AND status='active'", (calibration_id,)).fetchone()
                if active is None:
                    raise ValueError("Calibration ID is not active")
            else:
                active = db.execute("SELECT * FROM calibrations WHERE category=? AND method=? AND lighting_family=? AND lighting_factor=? AND status='active' ORDER BY created_at DESC LIMIT 1",
                                    (category, method, scoring_family, float(scoring_factor))).fetchone()
        if active is not None and (active["category"] != category or active["method"] != method or
                                   active["lighting_family"] != scoring_family or
                                   abs(float(active["lighting_factor"]) - float(scoring_factor)) > 1e-12):
            raise ValueError("Active calibration does not match category, method and lighting condition")
        override = None
        if active is not None:
            metadata = json.loads(Path(active["artifact_path"]).read_text(encoding="utf-8"))
            if metadata.get("alignment_artifact_path"):
                override = torch.load(metadata["alignment_artifact_path"], map_location="cpu", weights_only=True)
        bundle = self._get_bundle(category, METHOD_BANK[method])
        start = time.perf_counter()
        features = extract_features(preprocess_image(transformed), bundle.extractor)
        features = self._align(category, method, features, scoring_family, scoring_factor, override)
        score, patch_scores = score_patches(features_to_patches(features), bundle.knn)
        anomaly_map = create_anomaly_map(patch_scores)
        threshold = self._load_threshold(category, method, scoring_family, scoring_factor)
        row = active
        if row is not None:
            threshold = math.inf if row["threshold"] is None else float(row["threshold"])
            calibration_id = row["calibration_id"]
        elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            "prediction_id": str(uuid.uuid4()), "category": category, "method": method,
            "lighting_family": scoring_family, "lighting_factor": scoring_factor,
            "input_condition": input_condition, "synthetic_transform_applied": bool(apply_synthetic and family),
            "score": score, "threshold": json_safe_threshold(threshold),
            "threshold_is_infinite": math.isinf(threshold),
            "decision": "Anomaly" if score > threshold else "Normal",
            "heatmap_png": _png_data(_heatmap_image(anomaly_map)),
            "overlay_png": _png_data(_overlay(original, anomaly_map)),
            "transformed_png": _png_data(transformed), "inference_ms": elapsed_ms,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "memory_bank": METHOD_BANK[method], "seed": METHOD_SEED[method],
            "memory_bank_shape": list(bundle.memory_bank.shape),
            "memory_bank_mib": float(bundle.memory_bank.numel() * bundle.memory_bank.element_size() / (1024 * 1024)),
            "memory_bank_sha256": bundle.memory_bank_sha256,
            "alignment": METHOD_REGISTRY[method]["alignment"],
            "uses_b3": method in METHOD_CONFORMAL,
            "threshold_protocol": "split_conformal_alpha_0.05" if method in METHOD_CONFORMAL else ("b1_shared_source_q95" if METHOD_BANK[method]=="B1" else "vanilla_source_q95"),
            "model_version": f"resnet18-imagenet1k-v1-layer2-layer3-coreset10-seed{METHOD_SEED[method]}",
            "calibration_version": f"deployment:{calibration_id}" if active is not None else ("historical-scientific-artifact" if method in METHOD_CONFORMAL else "vanilla-fixed-quantile"),
            "calibration_id": calibration_id,
            "score_interpretation": "Nearest-neighbour anomaly score; not a defect probability.",
        }


def _condition_slug(family: str, factor: float) -> str:
    value = format(float(factor), ".8g").replace("-", "m").replace(".", "p")
    return f"{'_'.join(family.strip().lower().split())}_{value}"


def _png_data(image: Image.Image) -> str:
    stream = io.BytesIO(); image.save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def _heatmap_image(anomaly_map: np.ndarray) -> Image.Image:
    values = np.asarray(anomaly_map, dtype=np.float32)
    # Shared absolute scale keeps heatmaps comparable across methods and images.
    norm = np.clip(values / 5.0, 0.0, 1.0)
    # Turbo RGB ramp, computed without changing the source anomaly map or score.
    import matplotlib
    matplotlib.use("Agg")
    rgb = (matplotlib.colormaps["jet"](norm)[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb)


def _overlay(original: Image.Image, anomaly_map: np.ndarray) -> Image.Image:
    heat = _heatmap_image(anomaly_map).resize(original.size, Image.Resampling.BILINEAR)
    return Image.blend(original, heat, 0.45)


def decode_upload(filename: str, payload: bytes) -> Image.Image:
    if len(payload) > MAX_UPLOAD_BYTES:
        raise ValueError("Image upload exceeds the 12 MiB limit")
    if Path(filename).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Only PNG, JPG and JPEG files are supported")
    try:
        with Image.open(io.BytesIO(payload)) as image:
            image.verify()
        image = Image.open(io.BytesIO(payload)).convert("RGB")
    except Exception as exc:
        raise ValueError("Invalid or unreadable image") from exc
    if image.width < 32 or image.height < 32 or image.width > MAX_IMAGE_SIDE or image.height > MAX_IMAGE_SIDE:
        raise ValueError("Image dimensions must be between 32 and 8192 pixels per side")
    return image
