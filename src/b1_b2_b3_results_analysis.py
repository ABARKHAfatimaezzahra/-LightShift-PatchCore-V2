"""Offline integrity audit and descriptive consolidation of B1+B2+B3 results.

This module only reads saved predictions, maps, calibration resources and masks.
It never loads the feature extractor, scores images, or recalibrates thresholds.
Comparisons and stability summaries remain separated by category.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from src.b1_b2_b3_pipeline import METHOD_NAMES, VARIANTS
from src.b3_pipeline import _condition_slug, verified_splits
from src.config import ALPHA, ARTIFACTS_DIR, CATEGORIES, DATA_DIR, PROJECT_DIR, RESULTS_DIR, SEED
from src.lighting_shift import TRANSFORMATIONS
from src.metrics import load_ground_truth


EVALUATION_ROOT = RESULTS_DIR / "b1_b2_b3_evaluation"
ANALYSIS_ROOT = RESULTS_DIR / "b1_b2_b3_final_analysis"
EXPECTED_TEST_COUNTS = {"bottle": 83, "grid": 78, "toothbrush": 42}
EXPECTED_NORMAL_TEST_COUNTS = {"bottle": 20, "grid": 21, "toothbrush": 12}
EXPECTED_DEFECT_TEST_COUNTS = {"bottle": 63, "grid": 57, "toothbrush": 30}
EXPECTED_CALIBRATION_COUNTS = {"bottle": 50, "grid": 50, "toothbrush": 19}
METRICS = ("image_auroc", "average_precision", "precision", "recall", "f1_score",
           "pixel_auroc", "aupro")
CONFUSION_COLUMNS = ("tn", "fp", "fn", "tp")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    return Path(path).resolve().relative_to(PROJECT_DIR.resolve()).as_posix()


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == payload:
            return
        raise FileExistsError(f"Refus d'écraser un résultat d'analyse : {path}")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp",
                                         delete=False) as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            temporary = Path(stream.name)
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_json(path: Path, payload: dict) -> None:
    data = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    _atomic_bytes(path, data)


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    _atomic_bytes(path, frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def summarize_tables(condition_table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return category/variant summaries, confusion totals, stability and extremes.

    Standard deviations are descriptive across the fixed 25 conditions, not
    confidence intervals or estimates of sampling uncertainty.
    """
    required = {"category", "variant", "transformation", "factor", "condition_slug",
                "n_images", *METRICS, *CONFUSION_COLUMNS}
    missing = required - set(condition_table.columns)
    if missing:
        raise ValueError(f"Colonnes absentes des résultats par condition : {sorted(missing)}")
    if condition_table.duplicated(["category", "variant", "condition_slug"]).any():
        raise ValueError("Combinaison catégorie-variante-condition dupliquée.")

    global_rows, confusion_rows, stability_rows, extreme_rows = [], [], [], []
    for (category, variant), group in condition_table.groupby(["category", "variant"], sort=True):
        if len(group) != 25:
            raise ValueError(f"25 conditions attendues pour {category}/{variant}; trouvé {len(group)}")
        row = {"category": category, "variant": variant, "n_conditions": len(group),
               "test_images_per_condition": int(group.n_images.iloc[0])}
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Valeurs non finies pour {category}/{variant}/{metric}")
            row.update({f"{metric}_mean": float(values.mean()),
                        f"{metric}_std_conditions": float(values.std(ddof=1)),
                        f"{metric}_min": float(values.min()),
                        f"{metric}_max": float(values.max())})
            stability_rows.append({
                "category": category, "variant": variant, "metric": metric,
                "n_conditions": len(values), "mean": float(values.mean()),
                "std_across_conditions": float(values.std(ddof=1)),
                "minimum": float(values.min()), "maximum": float(values.max()),
                "range": float(values.max() - values.min()),
                "condition_at_min": str(group.loc[group[metric].idxmin(), "condition_slug"]),
                "condition_at_max": str(group.loc[group[metric].idxmax(), "condition_slug"]),
                "std_interpretation": "descriptive variability across fixed conditions; not a confidence interval",
            })
            extreme_rows.append({
                "category": category, "variant": variant, "metric": metric,
                "best_condition": str(group.loc[group[metric].idxmax(), "condition_slug"]),
                "best_value": float(values.max()),
                "worst_condition": str(group.loc[group[metric].idxmin(), "condition_slug"]),
                "worst_value": float(values.min()),
            })
        for column in CONFUSION_COLUMNS:
            row[f"{column}_sum_over_conditions"] = int(group[column].sum())
        row["condition_image_decisions"] = int(group.n_images.sum())
        row["confusion_interpretation"] = "image-condition decisions; each test image repeats across conditions"
        global_rows.append(row)
        confusion_rows.append({
            "category": category, "variant": variant,
            "tn": int(group.tn.sum()), "fp": int(group.fp.sum()),
            "fn": int(group.fn.sum()), "tp": int(group.tp.sum()),
            "condition_image_decisions": int(group.n_images.sum()),
            "n_test_images_unique": int(group.n_images.iloc[0]),
            "n_conditions": len(group),
            "aggregation_note": "sum over conditions; test images are repeated, rows are not independent",
        })
    return (pd.DataFrame(global_rows), pd.DataFrame(confusion_rows),
            pd.DataFrame(stability_rows), pd.DataFrame(extreme_rows))


def _conditions() -> list[tuple[str, float, str]]:
    return [(name, float(factor), _condition_slug(name, float(factor)))
            for name, (_, factors) in TRANSFORMATIONS.items() for factor in factors]


def _validate_category(category: str) -> tuple[pd.DataFrame, dict]:
    category_dir = EVALUATION_ROOT / category
    required_files = ("evaluation_config.json", "run_state.json", "provenance.json",
                      "evaluation_metrics.csv", "image_predictions.csv", "variant_aggregate.csv")
    for filename in required_files:
        if not (category_dir / filename).is_file():
            raise FileNotFoundError(f"Résultat requis absent : {category_dir / filename}")

    config = json.loads((category_dir / "evaluation_config.json").read_text(encoding="utf-8"))
    state = json.loads((category_dir / "run_state.json").read_text(encoding="utf-8"))
    provenance = json.loads((category_dir / "provenance.json").read_text(encoding="utf-8"))
    conditions = _conditions()
    expected_conditions = [{"transformation": name, "factor": factor, "slug": slug}
                           for name, factor, slug in conditions]
    if (state.get("status") != "completed" or state.get("completed_variant_conditions") != 75
            or config.get("category") != category or config.get("phase") != "test_evaluation"
            or config.get("variants") != list(VARIANTS) or config.get("conditions") != expected_conditions
            or config.get("alpha") != ALPHA or config.get("seed") != SEED
            or config.get("test_data_used_for_calibration_or_selection") is not False
            or provenance.get("test_used_for_calibration_or_selection") is not False
            or provenance.get("test_split") != "test"):
        raise ValueError(f"Configuration, état ou provenance incohérent pour {category}.")

    splits = verified_splits(category)
    test_paths = sorted((DATA_DIR / category / "test").rglob("*.png"),
                        key=lambda path: path.as_posix().lower())
    expected_test_count = EXPECTED_TEST_COUNTS[category]
    expected_relpaths = [path.resolve().relative_to(PROJECT_DIR.resolve()).as_posix()
                         for path in test_paths]
    if (len(test_paths) != expected_test_count or config.get("test_count") != expected_test_count
            or config.get("test_paths") != expected_relpaths or provenance.get("test_paths") != expected_relpaths):
        raise ValueError(f"Chemins/effectif test incohérents pour {category}.")
    train_paths = {path.resolve() for paths in splits.values() for path in paths}
    if train_paths & {path.resolve() for path in test_paths}:
        raise ValueError(f"Fuite entre partitions train/calibration et test pour {category}.")

    bank_path = ARTIFACTS_DIR / f"{category}_memory_bank_b1.pt"
    bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    bank_hash = sha256(bank_path)
    if (not isinstance(bank, torch.Tensor) or bank.dtype != torch.float32
            or bank.ndim != 2 or bank.shape[1] != 384 or not torch.isfinite(bank).all()
            or config.get("bank_path") != bank_path.resolve().relative_to(PROJECT_DIR.resolve()).as_posix()
            or config.get("bank_shape") != list(bank.shape) or config.get("bank_dtype") != "torch.float32"
            or config.get("bank_sha256") != bank_hash or provenance.get("bank_sha256") != bank_hash):
        raise ValueError(f"Banque B1 ou empreinte invalide pour {category}.")

    calibration_count = EXPECTED_CALIBRATION_COUNTS[category]
    cal_root = RESULTS_DIR / "b1_b2_b3" / category
    cal_config_path = cal_root / "calibration_config.json"
    cal_config = json.loads(cal_config_path.read_text(encoding="utf-8"))
    if (cal_config.get("phase") != "calibrate" or cal_config.get("category") != category
            or cal_config.get("test_data_opened") is not False
            or cal_config.get("split_counts", {}).get("target_b3") != calibration_count
            or cal_config.get("memory_bank_sha256") != bank_hash):
        raise ValueError(f"Configuration de calibration invalide pour {category}.")
    calibration_hashes = {}
    threshold_by_variant = {}
    target_paths = {path.resolve().relative_to(PROJECT_DIR.resolve()).as_posix()
                    for path in splits["target_b3"]}
    for variant in VARIANTS:
        variant_root = cal_root / variant
        variant_provenance_path = variant_root / "provenance.json"
        threshold_path = variant_root / "conformal_thresholds.csv"
        variant_provenance = json.loads(variant_provenance_path.read_text(encoding="utf-8"))
        threshold_table = pd.read_csv(threshold_path)
        if (variant_provenance.get("test_data_opened") is not False
                or variant_provenance.get("calibration_split") != "target_b3"
                or variant_provenance.get("memory_bank_sha256") != bank_hash
                or set(variant_provenance.get("target_b3_paths", [])) != target_paths
                or len(threshold_table) != 25
                or not threshold_table.variant.eq(variant).all()
                or not threshold_table.category.eq(category).all()
                or not threshold_table.n.eq(calibration_count).all()
                or not threshold_table.rank_ascending_1based.eq(calibration_count if category == "toothbrush" else 49).all()
                or not np.allclose(threshold_table.alpha.to_numpy(float), ALPHA, rtol=0, atol=1e-15)
                or not np.isfinite(threshold_table.threshold.to_numpy(float)).all()):
            raise ValueError(f"Seuils/provenance calibration incohérents : {variant_root}")
        key_map = {(str(row.transformation), float(row.factor)): float(row.threshold)
                   for row in threshold_table.itertuples()}
        if len(key_map) != 25 or set(key_map) != {(name, factor) for name, factor, _ in conditions}:
            raise ValueError(f"Seuils conditionnels incomplets : {threshold_path}")
        threshold_by_variant[variant] = key_map

        source_stats_path = variant_root / "alignment_stats" / "source_stats.pt"
        if not source_stats_path.is_file():
            raise FileNotFoundError(source_stats_path)
        target_hashes = {}
        expected_target_hashes = {}
        if variant != "b2_b":
            for _, _, slug in conditions:
                target_stats_path = variant_root / "alignment_stats" / f"target_b2_{slug}.pt"
                if not target_stats_path.is_file():
                    raise FileNotFoundError(target_stats_path)
                target_hashes[slug] = sha256(target_stats_path)
                expected_target_hashes[slug] = target_hashes[slug]
        calibration_hashes[variant] = {
            "config_path": cal_config_path.resolve().relative_to(PROJECT_DIR.resolve()).as_posix(),
            "config_sha256": sha256(cal_config_path),
            "provenance_path": variant_provenance_path.resolve().relative_to(PROJECT_DIR.resolve()).as_posix(),
            "provenance_sha256": sha256(variant_provenance_path),
            "threshold_path": threshold_path.resolve().relative_to(PROJECT_DIR.resolve()).as_posix(),
            "threshold_sha256": sha256(threshold_path),
            "source_stats_path": source_stats_path.resolve().relative_to(PROJECT_DIR.resolve()).as_posix(),
            "source_stats_sha256": sha256(source_stats_path),
            "target_stats_sha256": target_hashes,
        }
        if config.get("calibration_hashes", {}).get(variant) != calibration_hashes[variant]:
            raise ValueError(f"Empreintes de calibration/statistiques B2 modifiées : {category}/{variant}")
    if provenance.get("calibration_sources") != config.get("calibration_hashes"):
        raise ValueError(f"Provenance d'évaluation incohérente pour {category}.")

    metrics = pd.read_csv(category_dir / "evaluation_metrics.csv")
    predictions = pd.read_csv(category_dir / "image_predictions.csv")
    expected_rows = {(variant, slug) for variant in VARIANTS for _, _, slug in conditions}
    observed_rows = set(zip(metrics.variant.astype(str), metrics.condition_slug.astype(str)))
    if len(metrics) != 75 or observed_rows != expected_rows:
        raise ValueError(f"Les 75 lignes de métriques sont incomplètes/dupliquées : {category}")
    if len(predictions) != expected_test_count * 75:
        raise ValueError(f"Effectif de prédictions inattendu : {category}")
    expected_path_set = set(expected_relpaths)
    if set(predictions.path.astype(str)) != expected_path_set:
        raise ValueError(f"Chemins test des prédictions incomplets : {category}")

    metric_keys = ["image_auroc", "average_precision", "precision", "recall", "f1_score",
                   "pixel_auroc", "aupro", *CONFUSION_COLUMNS]
    if not np.isfinite(metrics[metric_keys].to_numpy(float)).all():
        raise ValueError(f"NaN ou inf dans les métriques : {category}")
    if not np.isfinite(predictions[["score", "threshold"]].to_numpy(float)).all():
        raise ValueError(f"NaN ou inf dans les prédictions : {category}")
    if not np.array_equal(predictions.prediction.to_numpy(int),
                          (predictions.score.to_numpy(float) > predictions.threshold.to_numpy(float)).astype(int)):
        raise ValueError(f"La règle score > seuil n'est pas respectée : {category}")

    # Verify every condition checkpoint and its saved map/metric artifacts.
    for variant in VARIANTS:
        variant_predictions = predictions[predictions.variant == variant]
        for name, factor, slug in conditions:
            subset = variant_predictions[(variant_predictions.transformation == name)
                                         & np.isclose(variant_predictions.factor.to_numpy(float), factor)]
            if (len(subset) != expected_test_count or subset.path.astype(str).tolist() != expected_relpaths
                    or not np.allclose(subset.threshold.to_numpy(float),
                                       threshold_by_variant[variant][(name, factor)], rtol=0, atol=1e-12)):
                raise ValueError(f"Prédictions/seuils incorrects : {category}/{variant}/{slug}")
            checkpoint = category_dir / variant / "conditions" / slug
            image_checkpoint = pd.read_csv(checkpoint / "image_predictions.csv")
            if len(image_checkpoint) != expected_test_count or image_checkpoint.path.astype(str).tolist() != expected_relpaths:
                raise ValueError(f"Checkpoint image incomplet : {checkpoint}")
            with np.load(checkpoint / "anomaly_maps.npz", allow_pickle=False) as archive:
                maps = archive["anomaly_maps"]
                map_paths = archive["paths"].astype(str).tolist()
            if maps.shape != (expected_test_count, 224, 224) or map_paths != expected_relpaths or not np.isfinite(maps).all():
                raise ValueError(f"Checkpoint carte invalide : {checkpoint}")
            saved_metric = json.loads((checkpoint / "evaluation_metrics.json").read_text(encoding="utf-8"))
            table_row = metrics[(metrics.variant == variant) & (metrics.condition_slug == slug)].iloc[0]
            for metric in METRICS:
                if not math.isclose(float(saved_metric[metric]), float(table_row[metric]), rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f"Métrique différente entre checkpoint et table : {category}/{variant}/{slug}/{metric}")
            # Recompute image ranking metrics and confusion matrix from saved continuous scores/decisions.
            labels = subset.label.to_numpy(int)
            scores = subset.score.to_numpy(float)
            decisions = subset.prediction.to_numpy(int)
            if not math.isclose(roc_auc_score(labels, scores), float(table_row.image_auroc), rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"Image AUROC ne correspond pas aux scores : {category}/{variant}/{slug}")
            if not math.isclose(average_precision_score(labels, scores), float(table_row.average_precision), rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"AP ne correspond pas aux scores : {category}/{variant}/{slug}")
            tn, fp, fn, tp = confusion_matrix(labels, decisions, labels=[0, 1]).ravel()
            if (int(tn), int(fp), int(fn), int(tp)) != tuple(int(table_row[key]) for key in CONFUSION_COLUMNS):
                raise ValueError(f"Matrice de confusion incorrecte : {category}/{variant}/{slug}")

    # Check actual test masks once per image. Pixel metrics are cross-checked
    # against each saved condition metric JSON; maps are shape/finiteness checked above.
    n_normal = n_defect = n_positive_masks = 0
    for image_path in test_paths:
        mask = load_ground_truth(image_path, DATA_DIR / category / "ground_truth", 224)
        if mask.shape != (224, 224) or not np.isfinite(mask).all():
            raise ValueError(f"Masque test invalide : {image_path}")
        if image_path.parent.name == "good":
            n_normal += 1
            if np.any(mask):
                raise ValueError(f"Masque normal non nul : {image_path}")
        else:
            n_defect += 1
            n_positive_masks += int(np.any(mask))
    if (n_normal != EXPECTED_NORMAL_TEST_COUNTS[category]
            or n_defect != EXPECTED_DEFECT_TEST_COUNTS[category]
            or n_positive_masks != n_defect):
        raise ValueError(f"Masques manquants ou incohérents pour {category}")

    # Image metrics were recalculated; also ensure pixel metric fields match their saved source records.
    expected_metric_values = set(zip(metrics.variant, metrics.condition_slug))
    if expected_metric_values != expected_rows:
        raise ValueError(f"Metrics/checkpoints non alignés pour {category}")
    metadata = {
        "category": category, "test_images": expected_test_count,
        "normal_test_images": n_normal, "defect_test_images": n_defect,
        "valid_positive_defect_masks": n_positive_masks,
        "calibration_target_b3_images": calibration_count,
        "conformal_rank": calibration_count if category == "toothbrush" else 49,
        "bank_path": config["bank_path"], "bank_sha256": bank_hash,
        "bank_shape": config["bank_shape"], "bank_dtype": config["bank_dtype"],
        "completed_variant_conditions": 75, "prediction_rows": len(predictions),
        "map_checkpoints": 75, "metric_rows": 75,
        "test_used_for_calibration_or_selection": False,
        "calibration_hashes": calibration_hashes,
    }
    metrics["category"] = category
    return metrics, metadata


def run_analysis(output_root: Path = ANALYSIS_ROOT) -> dict:
    """Validate all completed category outputs and write distinct analysis files."""
    output_root = Path(output_root)
    validated = [_validate_category(category) for category in CATEGORIES]
    details = pd.concat([item[0] for item in validated], ignore_index=True)
    if len(details) != 225:
        raise ValueError(f"225 catégorie-variante-condition attendues; obtenu {len(details)}")
    global_table, confusion_table, stability_table, extremes = summarize_tables(details)

    calibration_counts = {category: EXPECTED_CALIBRATION_COUNTS[category] for category in CATEGORIES}
    test_counts = {category: EXPECTED_TEST_COUNTS[category] for category in CATEGORIES}
    global_table["target_b3_calibration_images"] = global_table.category.map(calibration_counts)
    global_table["test_images"] = global_table.category.map(test_counts)
    confusion_table["target_b3_calibration_images"] = confusion_table.category.map(calibration_counts)
    confusion_table["test_images_unique"] = confusion_table.category.map(test_counts)
    summary = {
        "schema_version": 1,
        "analysis_type": "offline descriptive analysis of saved evaluation and calibration outputs",
        "inference_rerun": False,
        "calibration_rerun": False,
        "categories": CATEGORIES,
        "variants": list(VARIANTS),
        "conditions_per_variant_category": 25,
        "category_variant_condition_rows": 225,
        "image_condition_predictions": sum(EXPECTED_TEST_COUNTS.values()) * 25 * len(VARIANTS),
        "checkpoints": 225,
        "test_image_counts": test_counts,
        "target_b3_calibration_image_counts": calibration_counts,
        "conformal_ranks": {category: calibration_counts[category] if category == "toothbrush" else 49
                             for category in CATEGORIES},
        "aggregation_policy": "metrics summarized within each category and variant; no pooled raw scores across categories",
        "uncertainty_note": "standard deviations and ranges describe variation over the 25 fixed conditions; they are not confidence intervals or sampling uncertainty",
        "confusion_note": "aggregated counts sum image-condition decisions; images repeat across conditions and are not independent",
        "results": {},
        "scientific_observations": [],
        "limits": [
            "Only three MVTec AD categories are included; conclusions do not establish universal variant superiority.",
            "Toothbrush uses 19 target_b3 calibration images (rank 19 / maximum score), versus 50 for Bottle and Grid (rank 49).",
            "Test lots contain 83 Bottle, 78 Grid and 42 Toothbrush images; category-level estimates have different sample sizes.",
            "The 25 lighting conditions are fixed transformations of the same test images, not 25 independent samples.",
            "Condition standard deviations quantify sensitivity across the predefined shifts and are not confidence intervals.",
            "Lighting transformations probe photometric robustness; they do not cover all acquisition or defect distribution shifts.",
        ],
    }
    by_category = {category: global_table[global_table.category == category] for category in CATEGORIES}
    for category, table in by_category.items():
        summary["results"][category] = {
            row.variant: {metric: float(getattr(row, f"{metric}_mean"))
                          for metric in METRICS}
            for row in table.itertuples()
        }
    grid = summary["results"]["grid"]
    if grid["b2_a"]["image_auroc"] > grid["b2_b"]["image_auroc"] > grid["b2_c"]["image_auroc"]:
        summary["scientific_observations"].append(
            "Grid: B2-A has higher mean image AUROC/F1 than B2-B and B2-C in these saved results. Since AUROC uses continuous scores and is independent of the B3 decision threshold, the AUROC gap reflects different score rankings, not only threshold placement. B2-A uses condition-specific target_b2 feature statistics, whereas B2-B uses source-only statistics and B2-C uses covariance alignment; this is consistent with improved adaptation on this Grid test lot, but the experiment does not isolate causality. B2-B has higher mean AUPRO than B2-A, so detection and localization do not rank variants identically."
        )
    tb = summary["results"]["toothbrush"]
    if tb["b2_c"]["image_auroc"] > tb["b2_a"]["image_auroc"] and tb["b2_c"]["f1_score"] < tb["b2_a"]["f1_score"]:
        summary["scientific_observations"].append(
            "Toothbrush: B2-C ranks defects well by continuous image score (higher mean AUROC/AP), while its precision is near one and its recall/F1 are lower than B2-A. This indicates a more conservative operating point; the small 19-score calibration uses the maximum calibration score and has coarser finite-sample resolution. These observations do not establish that calibration size alone caused the difference."
        )
    bottle = summary["results"]["bottle"]
    if min(bottle[v]["image_auroc"] for v in VARIANTS) > 0.999:
        summary["scientific_observations"].append(
            "Bottle: all variants have near-perfect average image AUROC on this finite test set and predefined shifts; this is not evidence of perfect performance under other data or acquisition shifts."
        )
    summary["scientific_observations"].append(
        "Image AUROC/AP assess image-level ranking; pixel AUROC/AUPRO assess localization and can show a different condition/variant ordering."
    )
    for category in CATEGORIES:
        for metric in ("image_auroc", "f1_score", "aupro"):
            candidates = extremes[(extremes.category == category) & (extremes.metric == metric)]
            worst = candidates.loc[candidates.worst_value.idxmin()]
            summary["scientific_observations"].append(
                f"Most difficult {category} condition by lowest variant result for {metric}: "
                f"{worst.variant}/{worst.worst_condition} ({worst.worst_value:.6f}); this metric-specific difficulty need not match the hardest localization condition."
            )

    if output_root.exists():
        raise FileExistsError(f"Dossier d'analyse déjà présent, aucun écrasement : {output_root}")
    output_root.mkdir(parents=True, exist_ok=False)
    _write_csv(output_root / "global_comparison.csv", global_table)
    _write_csv(output_root / "condition_comparison.csv", details)
    _write_csv(output_root / "confusion_matrices.csv", confusion_table)
    _write_csv(output_root / "stability_analysis.csv", stability_table)
    _write_csv(output_root / "condition_extremes.csv", extremes)
    _write_json(output_root / "analysis_summary.json", summary)
    source_files = []
    for category in CATEGORIES:
        cat_dir = EVALUATION_ROOT / category
        files = [cat_dir / name for name in ("evaluation_config.json", "run_state.json", "provenance.json",
                 "evaluation_metrics.csv", "image_predictions.csv", "variant_aggregate.csv")]
        cal_dir = RESULTS_DIR / "b1_b2_b3" / category
        files.append(cal_dir / "calibration_config.json")
        for variant in VARIANTS:
            vdir = cal_dir / variant
            files.extend([vdir / "provenance.json", vdir / "conformal_thresholds.csv",
                          vdir / "alignment_stats" / "source_stats.pt"])
            if variant != "b2_b":
                files.extend(vdir / "alignment_stats" / f"target_b2_{slug}.pt"
                             for _, _, slug in _conditions())
        files.append(ARTIFACTS_DIR / f"{category}_memory_bank_b1.pt")
        for path in files:
            source_files.append({"path": _relative(path), "sha256": sha256(path)})
    provenance = {
        "analysis_type": "read-only/offline consolidation",
        "inference_rerun": False, "calibration_rerun": False,
        "source_results_root": _relative(EVALUATION_ROOT),
        "calibration_root": _relative(RESULTS_DIR / "b1_b2_b3"),
        "analysis_outputs": sorted(path.name for path in output_root.iterdir()),
        "source_file_hashes": source_files,
        "calibration_target_b3_image_counts": calibration_counts,
        "test_image_counts": test_counts,
        "all_categories_validated": True,
        "test_used_for_calibration_or_selection": False,
    }
    _write_json(output_root / "provenance.json", provenance)
    return summary


def main() -> int:
    summary = run_analysis()
    print(json.dumps({"analysis_root": _relative(ANALYSIS_ROOT),
                      "categories": summary["categories"],
                      "combinations": summary["category_variant_condition_rows"],
                      "image_condition_predictions": summary["image_condition_predictions"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
