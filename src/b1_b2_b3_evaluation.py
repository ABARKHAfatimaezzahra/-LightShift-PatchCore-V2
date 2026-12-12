"""Evaluate calibrated B1+B2-A/B/C systems on the independent MVTec test split.

The command writes only below ``results/b1_b2_b3_evaluation``. It never fits
alignment statistics or conformal thresholds from test data. A matching
interrupted run can be resumed from its validated image/map checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from src.b1_b2_b3_pipeline import (
    FEATURE_DIM,
    METHOD_NAMES,
    VARIANTS,
    _align_features,
    _load_b1_memory_bank,
    _score_variant,
    _validate_partitions,
)
from src.b2_alignment import make_alignment
from src.b3_pipeline import _condition_slug, verified_splits
from src.config import ALPHA, CATEGORIES, DATA_DIR, PROJECT_DIR, RESULTS_DIR, SEED
from src.lighting_shift import TRANSFORMATIONS
from src.metrics import compute_aupro, load_ground_truth
from src.patchcore import create_anomaly_map, extract_features, fit_knn, load_feature_extractor
from src.preprocessing import load_image, preprocess_image


EXPECTED_TEST_COUNTS = {"bottle": 83, "grid": 78, "toothbrush": 42}
EVALUATION_ROOT = RESULTS_DIR / "b1_b2_b3_evaluation"
IMAGE_SIZE = 224
PATCH_GRID = (28, 28)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_text(path: Path) -> str:
    return Path(path).resolve().relative_to(PROJECT_DIR.resolve()).as_posix()


def _condition_key(name: str, factor: float) -> tuple[str, float]:
    return str(name), float(factor)


def _atomic_bytes(path: Path, payload: bytes, *, replace: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        if path.read_bytes() == payload:
            return
        raise FileExistsError(f"Refus d'écraser un résultat existant : {path}")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp",
                                         delete=False) as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            tmp = Path(stream.name)
        if replace:
            os.replace(tmp, path)
        else:
            # Hard-link creation is atomic and fails if another writer created the destination.
            os.link(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: dict, *, replace: bool = False) -> None:
    data = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    _atomic_bytes(path, data, replace=replace)


def _atomic_csv(path: Path, frame: pd.DataFrame, *, replace: bool = False) -> None:
    _atomic_bytes(path, frame.to_csv(index=False, lineterminator="\n").encode("utf-8"), replace=replace)


def _save_maps_checkpoint(path: Path, maps: np.ndarray, paths: list[str]) -> None:
    """Create a map checkpoint once; semantically verify a partial prior write."""
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            old_maps = archive["anomaly_maps"]
            old_paths = archive["paths"].astype(str).tolist()
        if old_paths != paths or old_maps.shape != maps.shape or not np.array_equal(old_maps, maps):
            raise FileExistsError(f"Checkpoint existant différent, refus de le remplacer : {path}")
        return
    import io
    buffer = io.BytesIO()
    np.savez_compressed(buffer, anomaly_maps=maps, paths=np.asarray(paths, dtype="U"))
    _atomic_bytes(path, buffer.getvalue())


def _conditions() -> list[tuple[str, float, object, str]]:
    return [
        (name, float(factor), transform, _condition_slug(name, float(factor)))
        for name, (transform, factors) in TRANSFORMATIONS.items()
        for factor in factors
    ]


def _test_paths(category: str, splits: dict[str, list[Path]]) -> list[Path]:
    root = DATA_DIR / category / "test"
    paths = sorted(root.rglob("*.png"), key=lambda path: path.as_posix().lower())
    if len(paths) != EXPECTED_TEST_COUNTS[category]:
        raise ValueError(f"Effectif test inattendu pour {category}: {len(paths)}")
    train = {path.resolve() for group in splits.values() for path in group}
    test = {path.resolve() for path in paths}
    if len(test) != len(paths) or test & train:
        raise ValueError(f"Fuite ou doublon entre partitions pour {category}.")
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError(f"Un chemin de test est absent pour {category}.")
    return paths


def _load_calibration(category: str, variant: str, conditions: list[tuple[str, float, object, str]],
                      bank_path: Path, bank_hash: str, bank_shape: list[int],
                      splits: dict[str, list[Path]]):
    root = RESULTS_DIR / "b1_b2_b3" / category
    config_path = root / "calibration_config.json"
    provenance_path = root / variant / "provenance.json"
    threshold_path = root / variant / "conformal_thresholds.csv"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if (config.get("category") != category or config.get("phase") != "calibrate"
            or config.get("alpha") != ALPHA or config.get("seed") != SEED
            or config.get("variants") != list(VARIANTS)
            or config.get("methods") != METHOD_NAMES
            or config.get("test_data_opened") is not False
            or config.get("memory_bank_path") != _path_text(bank_path)
            or config.get("memory_bank_sha256") != bank_hash
            or config.get("memory_bank_shape") != bank_shape
            or config.get("memory_bank_dtype") != "torch.float32"):
        raise ValueError(f"Configuration de calibration incompatible: {config_path}")
    expected_conditions = [{"transformation": name, "factor": factor}
                          for name, factor, _, _ in conditions]
    if config.get("conditions") != expected_conditions:
        raise ValueError(f"Conditions de calibration différentes: {config_path}")

    expected_reference = {_path_text(path) for path in splits["reference"]}
    expected_target_b2 = {_path_text(path) for path in splits["target_b2"]}
    expected_target_b3 = {_path_text(path) for path in splits["target_b3"]}
    expected_fit = "target_b2" if variant in ("b2_a", "b2_c") else None
    if (provenance.get("variant") != variant
            or provenance.get("source_split") != "reference"
            or provenance.get("target_fit_split") != expected_fit
            or provenance.get("calibration_split") != "target_b3"
            or provenance.get("test_data_opened") is not False
            or provenance.get("memory_bank_path") != _path_text(bank_path)
            or provenance.get("memory_bank_sha256") != bank_hash
            or provenance.get("memory_bank_shape") != bank_shape
            or provenance.get("memory_bank_dtype") != "torch.float32"
            or provenance.get("memory_bank_transformed_by_b2") is not False
            or set(provenance.get("reference_paths", [])) != expected_reference
            or set(provenance.get("target_b2_paths", [])) != (expected_target_b2 if expected_fit else set())
            or set(provenance.get("target_b3_paths", [])) != expected_target_b3):
        raise ValueError(f"Provenance de calibration incompatible: {provenance_path}")

    table = pd.read_csv(threshold_path)
    required = {"category", "variant", "method", "transformation", "factor", "alpha", "n",
                "rank_ascending_1based", "threshold", "threshold_is_infinite", "decision_rule", "seed"}
    if not required.issubset(table.columns) or len(table) != len(conditions):
        raise ValueError(f"Table des seuils incomplète: {threshold_path}")
    table_keys = [_condition_key(row.transformation, row.factor) for row in table.itertuples()]
    expected_keys = [_condition_key(name, factor) for name, factor, _, _ in conditions]
    if len(set(table_keys)) != len(table_keys) or set(table_keys) != set(expected_keys):
        raise ValueError(f"Conditions de seuil manquantes/dupliquées: {threshold_path}")
    n = len(splits["target_b3"])
    if (not table.category.eq(category).all() or not table.variant.eq(variant).all()
            or not table.method.eq(METHOD_NAMES[variant]).all()
            or not np.allclose(table.alpha.to_numpy(float), ALPHA, rtol=0, atol=1e-15)
            or not table.n.eq(n).all()
            or not table.rank_ascending_1based.eq(math.ceil((n + 1) * (1 - ALPHA))).all()
            or not table.decision_rule.eq("anomaly_score > threshold").all()
            or not table.seed.eq(SEED).all()
            or table.threshold_is_infinite.astype(bool).any()
            or not np.isfinite(table.threshold.to_numpy(float)).all()):
        raise ValueError(f"Seuils ou métadonnées invalides: {threshold_path}")
    thresholds = {
        _condition_key(row.transformation, row.factor): float(row.threshold)
        for row in table.itertuples()
    }

    stats_dir = root / variant / "alignment_stats"
    source_path = stats_dir / "source_stats.pt"
    if not source_path.is_file():
        raise FileNotFoundError(f"Statistiques source absentes: {source_path}")
    source = torch.load(source_path, map_location="cpu", weights_only=True)
    target_stats = {}
    for _, _, _, slug in conditions:
        if variant == "b2_b":
            target_stats[slug] = (None, None)
            continue
        target_path = stats_dir / f"target_b2_{slug}.pt"
        if not target_path.is_file():
            raise FileNotFoundError(f"Statistiques B2 absentes: {target_path}")
        target = torch.load(target_path, map_location="cpu", weights_only=True)
        coral = make_alignment(source, target) if variant == "b2_c" else None
        target_stats[slug] = (target, coral)
    _validate_stats(source, variant, source_path)
    for slug, (target, coral) in target_stats.items():
        if target is not None:
            _validate_stats(target, variant, stats_dir / f"target_b2_{slug}.pt")
        if coral is not None and any(not torch.isfinite(t).all() for values in coral.values() for t in values):
            raise ValueError(f"Paramètres CORAL non finis pour {variant}/{slug}.")
    return thresholds, source, target_stats, {
        "config_path": _path_text(config_path), "config_sha256": _sha256(config_path),
        "provenance_path": _path_text(provenance_path), "provenance_sha256": _sha256(provenance_path),
        "threshold_path": _path_text(threshold_path), "threshold_sha256": _sha256(threshold_path),
        "source_stats_path": _path_text(source_path), "source_stats_sha256": _sha256(source_path),
        "target_stats_sha256": {
            slug: _sha256(stats_dir / f"target_b2_{slug}.pt")
            for _, _, _, slug in conditions if variant != "b2_b"
        },
    }


def _validate_stats(stats, variant: str, path: Path) -> None:
    if set(stats) != {"layer2", "layer3"}:
        raise ValueError(f"Couches statistiques invalides: {path}")
    for layer, value in stats.items():
        # Torchvision ResNet18 layer2/layer3 channels concatenate to 384.
        expected_channels = 128 if layer == "layer2" else 256
        if variant == "b2_c":
            if not isinstance(value, (tuple, list)) or len(value) != 2:
                raise ValueError(f"Statistiques CORAL invalides: {path}/{layer}")
            mean, cov = value
            valid = mean.shape == (expected_channels,) and cov.shape == (expected_channels, expected_channels)
            finite = torch.isfinite(mean).all() and torch.isfinite(cov).all()
        else:
            if not isinstance(value, dict) or set(value) != {"mean", "std"}:
                raise ValueError(f"Statistiques B2 invalides: {path}/{layer}")
            mean, std = value["mean"], value["std"]
            valid = mean.shape == (expected_channels,) and std.shape == (expected_channels,)
            finite = torch.isfinite(mean).all() and torch.isfinite(std).all()
        if not valid or not finite:
            raise ValueError(f"Dimensions ou valeurs statistiques invalides: {path}/{layer}")


def _validate_maps_masks(masks: np.ndarray, maps: np.ndarray) -> None:
    if masks.ndim != 3 or maps.ndim != 3 or masks.shape != maps.shape:
        raise ValueError(f"Dimensions cartes/masques incohérentes: {maps.shape} != {masks.shape}")
    if not np.isfinite(maps).all() or not np.isfinite(masks).all():
        raise ValueError("Masques ou cartes contenant des valeurs non finies.")


def _strict_prediction(scores, threshold: float) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(values).all() or not math.isfinite(float(threshold)):
        raise ValueError("Score ou seuil non fini.")
    return (values > float(threshold)).astype(np.int64)


def _metrics(labels: np.ndarray, scores: np.ndarray, predictions: np.ndarray,
             masks: np.ndarray, maps: np.ndarray) -> dict:
    _validate_maps_masks(masks, maps)
    result = {"n_images": int(len(labels)), "n_normal": int((labels == 0).sum()),
              "n_anomaly": int((labels == 1).sum()), "n_pixels": int(masks.size),
              "n_positive_pixels": int(masks.sum()), "metric_errors": {}}
    if len(np.unique(labels)) < 2:
        result["image_auroc"] = None
        result["image_auroc_error"] = "AUROC image indéfinie : une seule classe dans ce lot."
    else:
        result["image_auroc"] = float(roc_auc_score(labels, scores))
    try:
        result["average_precision"] = float(average_precision_score(labels, scores))
    except ValueError as exc:
        result["average_precision"] = None
        result["average_precision_error"] = str(exc)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    result.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                   "precision": float(precision_score(labels, predictions, zero_division=0)),
                   "recall": float(recall_score(labels, predictions, zero_division=0)),
                   "f1_score": float(f1_score(labels, predictions, zero_division=0))})
    pixel_labels = masks.ravel()
    pixel_scores = maps.ravel()
    if len(np.unique(pixel_labels)) < 2:
        result["pixel_auroc"] = None
        result["pixel_auroc_error"] = "Pixel AUROC indéfinie : une seule classe de pixels."
    else:
        result["pixel_auroc"] = float(roc_auc_score(pixel_labels, pixel_scores))
    try:
        result["aupro"] = float(compute_aupro(masks, maps, max_fpr=0.30, num_thresholds=200))
    except (ValueError, FloatingPointError) as exc:
        result["aupro"] = None
        result["aupro_error"] = str(exc)
    if not np.isfinite(scores).all() or not np.isfinite(maps).all():
        raise ValueError("Scores ou cartes d'anomalie non finis.")
    for key, value in result.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Métrique non finie: {key}={value}")
    return result


def _condition_dir(category_dir: Path, variant: str, slug: str) -> Path:
    return category_dir / variant / "conditions" / slug


def _read_checkpoint(directory: Path, expected_paths: list[str], category: str,
                     variant: str, transformation: str, factor: float, threshold: float):
    image_path = directory / "image_predictions.csv"
    map_path = directory / "anomaly_maps.npz"
    metrics_path = directory / "evaluation_metrics.json"
    if not all(path.is_file() for path in (image_path, map_path, metrics_path)):
        return None
    frame = pd.read_csv(image_path)
    with np.load(map_path, allow_pickle=False) as archive:
        maps = archive["anomaly_maps"].astype(np.float32, copy=False)
        paths = archive["paths"].astype(str).tolist()
    if (frame.path.astype(str).tolist() != expected_paths or paths != expected_paths
            or len(frame) != len(expected_paths)
            or not frame.category.eq(category).all() or not frame.variant.eq(variant).all()
            or not frame.transformation.eq(transformation).all()
            or not np.allclose(frame.factor.to_numpy(float), factor, rtol=0, atol=1e-12)
            or not np.allclose(frame.threshold.to_numpy(float), threshold, rtol=0, atol=1e-12)
            or not np.array_equal(frame.prediction.to_numpy(int),
                                  _strict_prediction(frame.score.to_numpy(float), threshold))
            or maps.shape != (len(frame), IMAGE_SIZE, IMAGE_SIZE)
            or not np.isfinite(frame.score.to_numpy(float)).all()
            or not np.isfinite(maps).all()):
        raise ValueError(f"Checkpoint d'évaluation invalide: {directory}")
    return frame, maps, json.loads(metrics_path.read_text(encoding="utf-8"))


def _run_category(category: str, *, feature_extractor=None, progress=True) -> pd.DataFrame:
    category = str(category).lower()
    if category not in CATEGORIES:
        raise ValueError(f"Catégorie inconnue: {category}")
    conditions = _conditions()
    if len(conditions) != 25:
        raise ValueError(f"25 conditions attendues, trouvé {len(conditions)}")
    splits = verified_splits(category)
    _validate_partitions(splits)
    test_paths = _test_paths(category, splits)
    expected_paths = [_path_text(path) for path in test_paths]

    bank, bank_path, bank_hash = _load_b1_memory_bank(category, len(splits["reference"]))
    if bank.dtype != torch.float32 or bank.shape[1] != FEATURE_DIM or not torch.isfinite(bank).all():
        raise ValueError(f"Banque B1 invalide: {bank_path}")
    calibration = {}
    for variant in VARIANTS:
        calibration[variant] = _load_calibration(
            category, variant, conditions, bank_path, bank_hash, list(bank.shape), splits
        )

    output_dir = EVALUATION_ROOT / category
    config = {
        "schema_version": 1, "phase": "test_evaluation", "category": category,
        "variants": list(VARIANTS), "alpha": ALPHA, "seed": SEED,
        "conditions": [{"transformation": name, "factor": factor, "slug": slug}
                       for name, factor, _, slug in conditions],
        "test_count": len(test_paths), "test_paths": expected_paths,
        "test_split": "test", "test_data_used_for_calibration_or_selection": False,
        "decision_rule": "anomaly_score > threshold",
        "metrics": ["image_auroc", "average_precision", "precision", "recall", "f1_score",
                    "confusion_matrix", "pixel_auroc", "aupro"],
        "bank_path": _path_text(bank_path), "bank_sha256": bank_hash,
        "bank_shape": list(bank.shape), "bank_dtype": str(bank.dtype),
        "calibration_hashes": {variant: value[3] for variant, value in calibration.items()},
    }
    config_path = output_dir / "evaluation_config.json"
    if output_dir.exists():
        if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise FileExistsError(f"Le dossier existe déjà et ne correspond pas à une reprise : {output_dir}")
        state_path = output_dir / "run_state.json"
        if not state_path.is_file():
            raise FileExistsError(f"Refus de remplacer les résultats existants : {output_dir}")
        existing_state = json.loads(state_path.read_text(encoding="utf-8"))
        if existing_state.get("status") == "completed":
            metrics_path = output_dir / "evaluation_metrics.csv"
            predictions_path = output_dir / "image_predictions.csv"
            if not metrics_path.is_file() or not predictions_path.is_file():
                raise ValueError(f"Résultats terminés incomplets : {output_dir}")
            old_metrics = pd.read_csv(metrics_path)
            old_predictions = pd.read_csv(predictions_path)
            expected_metric_keys = {(variant, slug) for variant in VARIANTS
                                    for _, _, _, slug in conditions}
            observed_metric_keys = set(zip(old_metrics.variant.astype(str),
                                           old_metrics.condition_slug.astype(str)))
            if (len(old_metrics) != 75 or observed_metric_keys != expected_metric_keys
                    or len(old_predictions) != len(test_paths) * 75
                    or not set(old_predictions.path.astype(str)).issubset(set(expected_paths))
                    or old_predictions.duplicated(["variant", "transformation", "factor", "path"]).any()
                    or not np.isfinite(old_predictions.score.to_numpy(float)).all()
                    or not np.isfinite(old_predictions.threshold.to_numpy(float)).all()
                    or not np.array_equal(
                        old_predictions.prediction.to_numpy(int),
                        (old_predictions.score.to_numpy(float)
                         > old_predictions.threshold.to_numpy(float)).astype(int),
                    )):
                raise ValueError(f"Résultats terminés invalides : {output_dir}")
            return old_metrics
        if existing_state.get("status") not in {"running", "interrupted"}:
            raise FileExistsError(f"Refus de remplacer les résultats existants : {output_dir}")
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        _atomic_json(config_path, config)
    state_path = output_dir / "run_state.json"
    state = {"status": "running", "category": category, "completed_variant_conditions": 0,
             "total_variant_conditions": len(conditions) * len(VARIANTS),
             "test_data_used_for_calibration_or_selection": False,
             "started_or_resumed_at_utc": pd.Timestamp.now(tz="UTC").isoformat()}
    _atomic_json(state_path, state, replace=state_path.exists())
    _atomic_json(output_dir / "provenance.json", {
        "test_split": "test", "test_paths": expected_paths,
        "train_splits_verified_disjoint": list(splits),
        "calibration_split": "target_b3", "test_used_for_calibration_or_selection": False,
        "bank_path": _path_text(bank_path), "bank_sha256": bank_hash,
        "calibration_sources": {variant: value[3] for variant, value in calibration.items()},
    })

    masks = []
    labels = []
    for path in test_paths:
        mask = load_ground_truth(path, DATA_DIR / category / "ground_truth", IMAGE_SIZE)
        if mask.shape != (IMAGE_SIZE, IMAGE_SIZE) or not np.isfinite(mask).all():
            raise ValueError(f"Masque invalide: {path}")
        if path.parent.name == "good" and np.any(mask):
            raise ValueError(f"Masque d'une image normale non nul: {path}")
        masks.append(mask.astype(np.uint8, copy=False))
        labels.append(int(path.parent.name != "good"))
    masks_array = np.stack(masks)
    labels_array = np.asarray(labels, dtype=np.int64)
    if len(np.unique(labels_array)) != 2:
        raise ValueError(f"Le split test de {category} doit contenir normaux et défauts.")

    knn = fit_knn(bank)
    if feature_extractor is None:
        feature_extractor = load_feature_extractor()
    metric_rows = []
    prediction_frames = []
    completed = 0
    try:
        for name, factor, transform, slug in conditions:
            for variant in VARIANTS:
                thresholds, source, target_by_slug, _ = calibration[variant]
                threshold = thresholds[_condition_key(name, factor)]
                out = _condition_dir(output_dir, variant, slug)
                checkpoint = _read_checkpoint(out, expected_paths, category, variant, name, factor, threshold)
                if checkpoint is not None:
                    frame, maps, metrics = checkpoint
                else:
                    records, map_rows = [], []
                    target, coral = target_by_slug[slug]
                    for index, path in enumerate(test_paths):
                        shifted = transform(load_image(path), factor)
                        raw = extract_features(preprocess_image(shifted), feature_extractor)
                        score, patch_scores, _ = _score_variant(
                            variant, raw, source, target, coral, knn, f"{slug}/{path.name}"
                        )
                        anomaly_map = create_anomaly_map(patch_scores, PATCH_GRID, IMAGE_SIZE)
                        if anomaly_map.shape != masks_array[index].shape or not np.isfinite(anomaly_map).all():
                            raise ValueError(f"Carte non finie ou dimensions incohérentes: {path}/{slug}")
                        records.append({"category": category, "variant": variant,
                                        "method": METHOD_NAMES[variant], "path": _path_text(path),
                                        "image": path.name, "defect_type": path.parent.name,
                                        "label": labels_array[index], "transformation": name,
                                        "factor": factor, "score": score, "threshold": threshold,
                                        "prediction": int(_strict_prediction([score], threshold)[0])})
                        map_rows.append(anomaly_map.astype(np.float32, copy=False))
                    frame = pd.DataFrame(records)
                    maps = np.stack(map_rows)
                    _validate_maps_masks(masks_array, maps)
                    metrics = _metrics(labels_array, frame.score.to_numpy(float),
                                        frame.prediction.to_numpy(int), masks_array, maps)
                    out.mkdir(parents=True, exist_ok=True)
                    _atomic_csv(out / "image_predictions.csv", frame)
                    _save_maps_checkpoint(out / "anomaly_maps.npz", maps, expected_paths)
                    _atomic_json(out / "evaluation_metrics.json", metrics)
                prediction_frames.append(frame)
                metric_rows.append({"category": category, "variant": variant,
                                    "method": METHOD_NAMES[variant], "transformation": name,
                                    "factor": factor, "condition_slug": slug,
                                    "threshold": threshold, **{k: v for k, v in metrics.items()
                                    if k != "metric_errors"}})
                completed += 1
                state.update({"completed_variant_conditions": completed,
                              "last_completed": f"{variant}/{slug}",
                              "updated_at_utc": pd.Timestamp.now(tz="UTC").isoformat()})
                _atomic_json(state_path, state, replace=True)
                if progress:
                    print(f"[{category}] {variant} {slug} ({completed}/75)", flush=True)
        frame = pd.DataFrame(metric_rows)
        predictions = pd.concat(prediction_frames, ignore_index=True)
        predictions_path = output_dir / "image_predictions.csv"
        _atomic_csv(predictions_path, predictions)
        metrics_path = output_dir / "evaluation_metrics.csv"
        _atomic_csv(metrics_path, frame)
        aggregate = (frame.groupby(["category", "variant", "method"], as_index=False)
                     .mean(numeric_only=True))
        aggregate["aggregation"] = "equal-weight mean over 25 conditions within category"
        _atomic_csv(output_dir / "variant_aggregate.csv", aggregate)
        state.update({"status": "completed", "completed_variant_conditions": len(metric_rows),
                      "completed_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                      "test_data_used_for_calibration_or_selection": False})
        _atomic_json(state_path, state, replace=True)
        return frame
    except BaseException as exc:
        state.update({"status": "interrupted", "updated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                      "error_type": type(exc).__name__, "error": str(exc),
                      "test_data_used_for_calibration_or_selection": False})
        _atomic_json(state_path, state, replace=True)
        raise


def run_evaluation(category: str, *, feature_extractor=None, progress=True) -> pd.DataFrame:
    """Run or safely resume one category. Existing unrelated outputs are refused."""
    return _run_category(category, feature_extractor=feature_extractor, progress=progress)


def run_all(*, feature_extractor=None, progress=True) -> pd.DataFrame:
    """Run/resume categories and write category-first aggregates under the evaluation root."""
    frames = [run_evaluation(category, feature_extractor=feature_extractor, progress=progress)
              for category in CATEGORIES]
    combined = pd.concat(frames, ignore_index=True)
    aggregate = (combined.groupby(["category", "variant", "method"], as_index=False)
                 .mean(numeric_only=True))
    aggregate["aggregation"] = "equal-weight mean over conditions within category"
    all_path = EVALUATION_ROOT / "all_categories_aggregate.csv"
    _atomic_csv(all_path, aggregate)
    return combined


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--category", choices=CATEGORIES)
    group.add_argument("--all", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    if args.all:
        run_all(progress=not args.quiet)
    else:
        run_evaluation(args.category, progress=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
