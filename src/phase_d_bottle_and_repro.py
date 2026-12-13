"""Phase D — Complete Bottle Historical Export Reconstruction (isolated directory)
and Historical Stabilization / Reproducibility Inventory (Sections 13 & 15).

Zero historical files are modified. All reconstructed Bottle exports are saved
under ``results/phase_d/bottle_reconstructed_exports/`` with explicit per-file
provenance (original vs reconstructed without inference vs targeted recomputation
vs new benchmark clearly distinguished from historical timings).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src.b1_partition_guard import sha256_file, verify_calibration_splits, verify_test_splits
from src.b1_source_calibration import all_conditions, atomic_write_csv, atomic_write_json
from src.config import ARTIFACTS_DIR, DATA_DIR, PROJECT_DIR, RESULTS_DIR
from src.lighting_shift import TRANSFORMATIONS
from src.metrics import compute_classification_metrics, compute_drift, compute_image_metrics, extract_statistics
from src.patchcore import BATCH_SIZE, extract_features, fit_knn, load_feature_extractor, score_patches, features_to_patches
from src.preprocessing import load_image, preprocess_image

BOTTLE_RECON_DIR = RESULTS_DIR / "phase_d" / "bottle_reconstructed_exports"
REPRO_DIR = RESULTS_DIR / "phase_d" / "reproducibility"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_bottle_lighting_shift_predictions() -> pd.DataFrame:
    ls_dir = RESULTS_DIR / "lighting_shift" / "bottle"
    frames = []
    known = {"image", "category", "true_label", "label", "score", "prediction", "pred", "inference_time_ms", "transformation", "factor"}
    for trans_name, (_, _) in TRANSFORMATIONS.items():
        slug_name = trans_name.lower().replace(" ", "_")
        p = ls_dir / f"{slug_name}_predictions.csv"
        df = pd.read_csv(p)
        if "factor" not in df.columns:
            extra = [c for c in df.columns if c not in known]
            if len(extra) == 1:
                df = df.rename(columns={extra[0]: "factor"})
            else:
                raise KeyError(f"Could not identify factor column in {p}: {list(df.columns)}")
        if "transformation" not in df.columns:
            df["transformation"] = trans_name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


@torch.inference_mode()
def reconstruct_bottle_exports(feature_extractor=None) -> dict:
    """Reconstruct missing Bottle historical exports into an isolated directory."""
    BOTTLE_RECON_DIR.mkdir(parents=True, exist_ok=True)
    provenance_entries: list[dict] = []

    def _record(rel_out: Path, status: str, sources: list[str], method: str, limitations: str) -> None:
        provenance_entries.append({
            "file": rel_out.relative_to(PROJECT_DIR).as_posix(),
            "status": status,
            "sources": sources,
            "reconstruction_method": method,
            "limitations": limitations,
            "size_bytes": int(rel_out.stat().st_size),
            "sha256": sha256_file(rel_out),
        })

    # ------------------------------------------------------------------
    # 1. results/lighting_shift/bottle/ missing files
    # ------------------------------------------------------------------
    ls_out = BOTTLE_RECON_DIR / "lighting_shift"
    ls_out.mkdir(parents=True, exist_ok=True)

    ls_pred = _load_bottle_lighting_shift_predictions()
    # Identify column names defensively
    label_col = "true_label" if "true_label" in ls_pred.columns else "label"
    pred_col = "prediction" if "prediction" in ls_pred.columns else "pred"
    score_col = "score"
    time_col = "inference_time_ms" if "inference_time_ms" in ls_pred.columns else None

    # 1a. global_metrics.csv (reconstructed WITHOUT inference from the 5 *_predictions.csv)
    gm_rows = []
    lat_rows = []
    for (trans, factor), grp in ls_pred.groupby(["transformation", "factor"], sort=False):
        y_t = grp[label_col].to_numpy(dtype=int)
        y_p = grp[pred_col].to_numpy(dtype=int)
        sc = grp[score_col].to_numpy(dtype=float)
        cm = compute_classification_metrics(y_t, y_p)
        im = compute_image_metrics(y_t, sc)
        if time_col is not None and grp[time_col].notna().all():
            times = grp[time_col].to_numpy(dtype=float)
            med_ms = float(np.median(times))
            p95_ms = float(np.percentile(times, 95))
            lat_rows.append({
                "transformation": trans,
                "factor": float(factor),
                "latency_min_ms": float(times.min()),
                "latency_mean_ms": float(times.mean()),
                "latency_median_ms": med_ms,
                "latency_p95_ms": p95_ms,
                "latency_max_ms": float(times.max()),
                "timing_source": "historical_lighting_shift_predictions_csv",
            })
        else:
            med_ms = float("nan")
            p95_ms = float("nan")
        gm_rows.append({
            "factor": float(factor),
            "TN": int(cm["TN"]),
            "FP": int(cm["FP"]),
            "FN": int(cm["FN"]),
            "TP": int(cm["TP"]),
            "accuracy": float(cm["accuracy"]),
            "precision": float(cm["precision"]),
            "recall": float(cm["recall"]),
            "f1_score": float(cm["f1_score"]),
            "fpr": float(cm["fpr"]),
            "image_auroc": float(im["image_auroc"]),
            "average_precision": float(im["average_precision"]),
            "latency_median_ms": med_ms,
            "latency_p95_ms": p95_ms,
            "transformation": trans,
        })
    df_gm = pd.DataFrame(gm_rows)
    p_gm = ls_out / "global_metrics.csv"
    atomic_write_csv(p_gm, df_gm)
    _record(
        p_gm,
        "reconstructed_without_inference",
        ["results/lighting_shift/bottle/*_predictions.csv"],
        "Exact recomputation of confusion matrix, classification & ranking metrics per (transformation, factor) from historical prediction CSVs.",
        "None for accuracy/FPR/Recall/F1/AUROC/AP; latency columns taken from prediction CSV if present, else NaN (never fabricated).",
    )

    # 1b. global_summary.csv (reconstructed WITHOUT inference)
    gs_rows = []
    for trans, grp in df_gm.groupby("transformation", sort=False):
        gs_rows.append({
            "transformation": trans,
            "min_auroc": float(grp["image_auroc"].min()),
            "min_ap": float(grp["average_precision"].min()),
            "min_f1": float(grp["f1_score"].min()),
            "max_fpr": float(grp["fpr"].max()),
            "max_fp": int(grp["FP"].max()),
            "max_fn": int(grp["FN"].max()),
        })
    p_gs = ls_out / "global_summary.csv"
    atomic_write_csv(p_gs, pd.DataFrame(gs_rows))
    _record(
        p_gs,
        "reconstructed_without_inference",
        ["results/lighting_shift/bottle/*_predictions.csv"],
        "Worst-case aggregation across the 5 factors per photometric family matching grid/toothbrush global_summary.csv schema.",
        "Exact match with historical schema; isolated in phase_d/bottle_reconstructed_exports/.",
    )

    # 1c. latency_metrics.csv — use raw inference_time_ms if present; otherwise run clearly labeled NEW CPU benchmark!
    p_lat = ls_out / "latency_metrics.csv"
    if len(lat_rows) == 25:
        atomic_write_csv(p_lat, pd.DataFrame(lat_rows))
        _record(
            p_lat,
            "reconstructed_from_historical_raw_timings",
            ["results/lighting_shift/bottle/*_predictions.csv"],
            "Aggregated directly from historical per-image inference_time_ms recorded in lighting_shift/bottle/*_predictions.csv.",
            "Exact historical timings preserved.",
        )
    else:
        # Clearly labeled NEW benchmark (never fabricating historical timestamps!)
        if feature_extractor is None:
            feature_extractor = load_feature_extractor()
        bank_v = torch.load(ARTIFACTS_DIR / "bottle_memory_bank.pt", map_location="cpu", weights_only=True)
        knn_v = fit_knn(bank_v)
        sp_b = verify_calibration_splits("bottle")
        test_paths_b, _, _, _ = verify_test_splits("bottle", sp_b, verify_masks=False)
        sample_imgs = [load_image(p) for p in test_paths_b[:20]]
        new_lat_rows = []
        for trans, factor, fn, slug, _ in all_conditions():
            times_ms = []
            for img in sample_imgs:
                sh = fn(img, factor)
                t0 = perf_counter()
                feats = extract_features(preprocess_image(sh), feature_extractor)
                score_patches(features_to_patches(feats), knn_v)
                times_ms.append((perf_counter() - t0) * 1000.0)
            arr = np.asarray(times_ms)
            new_lat_rows.append({
                "transformation": trans,
                "factor": float(factor),
                "latency_min_ms": float(arr.min()),
                "latency_mean_ms": float(arr.mean()),
                "latency_median_ms": float(np.median(arr)),
                "latency_p95_ms": float(np.percentile(arr, 95)),
                "latency_max_ms": float(arr.max()),
                "timing_source": "NEW_CPU_BENCHMARK_PHASE_D_n20_NOT_HISTORICAL",
            })
        atomic_write_csv(p_lat, pd.DataFrame(new_lat_rows))
        _record(
            p_lat,
            "new_benchmark_clearly_labeled",
            ["artifacts/bottle_memory_bank.pt", "data/mvtec_ad/bottle/test (first 20 images)"],
            "New CPU benchmark measured during Phase D because raw historical per-image timings were absent from lighting_shift/bottle.",
            "NOT historical timings; reflects current CPU hardware (12 logical cores) on n=20 Bottle images per condition.",
        )

    # 1d. Targeted recomputation of feature_drift.csv, feature_drift_summary.csv, drift_correlations.csv
    p_drift = ls_out / "feature_drift.csv"
    if p_drift.is_file():
        df_drift = pd.read_csv(p_drift)
        drift_elapsed = 0.0
    else:
        if feature_extractor is None:
            feature_extractor = load_feature_extractor()
        t_drift0 = perf_counter()
        sp_b = verify_calibration_splits("bottle")
        test_paths_b, y_b, _, _ = verify_test_splits("bottle", sp_b, verify_masks=False)
        normal_paths_b = [p for p, y in zip(test_paths_b, y_b) if int(y) == 0]
        orig_normals = [(p.name, load_image(p)) for p in normal_paths_b]

        orig_stats_by_img = {}
        for img_name, img in orig_normals:
            feats = extract_features(preprocess_image(img), feature_extractor)
            orig_stats_by_img[img_name] = extract_statistics(feats)

        drift_rows = []
        for trans, factor, fn, slug, _ in all_conditions():
            for img_name, img in orig_normals:
                sh = fn(img, factor)
                mod_feats = extract_features(preprocess_image(sh), feature_extractor)
                mod_stats = extract_statistics(mod_feats)
                d = compute_drift(orig_stats_by_img[img_name], mod_stats)
                for layer in ("layer2", "layer3"):
                    drift_rows.append({
                        "image": img_name,
                        "transformation": trans,
                        "factor": float(factor),
                        "layer": layer,
                        "mean_drift": float(d[layer]["mean_drift"]),
                        "std_drift": float(d[layer]["std_drift"]),
                    })
        drift_elapsed = perf_counter() - t_drift0
        df_drift = pd.DataFrame(drift_rows)
        atomic_write_csv(p_drift, df_drift)
    _record(
        p_drift,
        "targeted_recomputation_historical_formula",
        ["data/mvtec_ad/bottle/test/good (20 normal images)", "src/metrics.py::extract_statistics,compute_drift"],
        f"Exact historical formula over 20 normal Bottle test images x 25 conditions x 2 layers = {len(df_drift)} rows ({drift_elapsed:.1f}s CPU).",
        "Deterministic ResNet18 features; reproduces historical Vanilla feature drift without modifying historical directory.",
    )

    df_drift_sum = (
        df_drift.groupby(["transformation", "factor", "layer"], sort=False)[["mean_drift", "std_drift"]]
        .mean()
        .reset_index()
    )
    p_drift_sum = ls_out / "feature_drift_summary.csv"
    atomic_write_csv(p_drift_sum, df_drift_sum)
    _record(
        p_drift_sum,
        "targeted_recomputation_historical_formula",
        [p_drift.relative_to(PROJECT_DIR).as_posix()],
        "Mean feature drift across the 20 normal Bottle test images per (transformation, factor, layer) = 50 rows.",
        "Matches exact schema of lighting_shift/{grid,toothbrush}/feature_drift_summary.csv.",
    )

    # drift_correlations.csv (Spearman correlations matching grid schema: 12 rows = 2 layers x 6 metrics)
    pix_b = pd.read_csv(RESULTS_DIR / "lighting_shift" / "bottle" / "pixel_metrics.csv")
    merged_corr = df_drift_sum.merge(df_gm[["transformation", "factor", "image_auroc", "f1_score", "fpr"]], on=["transformation", "factor"], how="inner")
    if "aupro" in pix_b.columns:
        merged_corr = merged_corr.merge(pix_b[["transformation", "factor", "aupro"]], on=["transformation", "factor"], how="left")
    else:
        merged_corr["aupro"] = float("nan")

    corr_cols = ["mean_drift", "std_drift", "image_auroc", "f1_score", "fpr", "aupro"]
    corr_rows = []
    for layer in ("layer2", "layer3"):
        sub_l = merged_corr[merged_corr["layer"] == layer][corr_cols]
        cmat = sub_l.corr(method="spearman")
        for m in corr_cols:
            row = {"layer": layer, "metric": m}
            for c in corr_cols:
                v = cmat.loc[m, c]
                row[c] = None if pd.isna(v) else float(v)
            corr_rows.append(row)
    p_corr = ls_out / "drift_correlations.csv"
    atomic_write_csv(p_corr, pd.DataFrame(corr_rows))
    _record(
        p_corr,
        "targeted_recomputation_historical_formula",
        [p_drift_sum.relative_to(PROJECT_DIR).as_posix(), p_gm.relative_to(PROJECT_DIR).as_posix(), "results/lighting_shift/bottle/pixel_metrics.csv"],
        "Spearman correlation matrix across the 25 conditions per layer (layer2, layer3) matching grid/toothbrush drift_correlations.csv.",
        "Constant metric columns (if any) yield NaN Spearman correlation rather than fabricated zeros.",
    )
    print(f"[BottleRecon] Reconstructed lighting_shift/bottle (incl. feature drift in {drift_elapsed:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # 2. results/b2/bottle/ missing files (100% WITHOUT inference)
    # ------------------------------------------------------------------
    b2_out = BOTTLE_RECON_DIR / "b2"
    b2_out.mkdir(parents=True, exist_ok=True)

    b2_metrics = pd.read_csv(RESULTS_DIR / "b2" / "bottle" / "b2_metrics.csv")
    b2_b3_pred = pd.read_csv(RESULTS_DIR / "b2_b3" / "bottle" / "test_evaluation" / "method_predictions_long.csv")

    # 2a. b2_predictions.csv from results/b2_b3/bottle/test_evaluation/method_predictions_long.csv (Vanilla+B2-A)
    b2a_pred = b2_b3_pred[b2_b3_pred["method"] == "Vanilla+B2-A"].copy()
    b2a_clean = pd.DataFrame({
        "transformation": b2a_pred["transformation"],
        "factor": b2a_pred["factor"],
        "image": b2a_pred["image"] if "image" in b2a_pred.columns else b2a_pred["path"].apply(lambda x: Path(x).name),
        "category": b2a_pred["defect_type"] if "defect_type" in b2a_pred.columns else b2a_pred["path"].apply(lambda x: Path(x).parent.name),
        "true_label": b2a_pred["label"],
        "score": b2a_pred["score"],
        "prediction": b2a_pred["prediction"],
        "inference_time_ms": np.nan,
    })
    p_b2p = b2_out / "b2_predictions.csv"
    atomic_write_csv(p_b2p, b2a_clean)
    _record(
        p_b2p,
        "reconstructed_without_inference",
        ["results/b2_b3/bottle/test_evaluation/method_predictions_long.csv"],
        "Filtered Vanilla+B2-A (25 conditions x 83 Bottle test images = 2,075 rows) to match b2/{grid,toothbrush}/b2_predictions.csv.",
        "inference_time_ms left as NaN (not fabricated; per-condition latency is in historical results/b2/bottle/b2_latency.csv).",
    )

    # 2b. b2_summary.csv
    b2_sum_rows = []
    for trans, grp in b2_metrics.groupby("transformation", sort=False):
        b2_sum_rows.append({
            "transformation": trans,
            "min_auroc": float(grp["image_auroc"].min()),
            "min_ap": float(grp["average_precision"].min()),
            "min_f1": float(grp["f1_score"].min()),
            "max_fpr": float(grp["fpr"].max()),
            "max_fp": int(grp["FP"].max()),
            "max_fn": int(grp["FN"].max()),
        })
    p_b2s = b2_out / "b2_summary.csv"
    atomic_write_csv(p_b2s, pd.DataFrame(b2_sum_rows))
    _record(
        p_b2s,
        "reconstructed_without_inference",
        ["results/b2/bottle/b2_metrics.csv"],
        "Worst-case family summary matching grid/toothbrush b2_summary.csv.",
        "Exact match with historical b2_metrics.csv.",
    )

    # 2c. b2_memory.csv
    bank_b = torch.load(ARTIFACTS_DIR / "bottle_memory_bank.pt", map_location="cpu", weights_only=True)
    bank_mib = float(bank_b.element_size() * bank_b.nelement() / (1024 * 1024))
    b2_stats_mib = float((ARTIFACTS_DIR / "bottle_b2_stats.pt").stat().st_size / (1024 * 1024))
    p_b2m = b2_out / "b2_memory.csv"
    atomic_write_csv(p_b2m, pd.DataFrame([
        {"method": "Sans B2", "num_patches": int(bank_b.shape[0]), "memory_bank_mib": bank_mib, "alignment_stats_mib": 0.0},
        {"method": "B2-A", "num_patches": int(bank_b.shape[0]), "memory_bank_mib": bank_mib, "alignment_stats_mib": b2_stats_mib},
    ]))
    _record(
        p_b2m,
        "reconstructed_without_inference",
        ["artifacts/bottle_memory_bank.pt", "artifacts/bottle_b2_stats.pt"],
        "Exact tensor memory calculation + on-disk size of historical bottle_b2_stats.pt.",
        "Exact structural measurement.",
    )

    # 2d. b2/classification_comparison.csv
    comp_b2 = df_gm[["transformation", "factor", "TN", "FP", "FN", "TP", "accuracy", "precision", "recall", "f1_score", "fpr", "image_auroc", "average_precision"]].merge(
        b2_metrics[["transformation", "factor", "TN", "FP", "FN", "TP", "accuracy", "precision", "recall", "f1_score", "fpr", "image_auroc", "average_precision"]],
        on=["transformation", "factor"],
        suffixes=("_baseline", "_b2"),
    )
    comp_b2["delta_FP"] = comp_b2["FP_b2"] - comp_b2["FP_baseline"]
    comp_b2["delta_FN"] = comp_b2["FN_b2"] - comp_b2["FN_baseline"]
    p_b2cc = b2_out / "classification_comparison.csv"
    atomic_write_csv(p_b2cc, comp_b2)
    _record(
        p_b2cc,
        "reconstructed_without_inference",
        [p_gm.relative_to(PROJECT_DIR).as_posix(), "results/b2/bottle/b2_metrics.csv"],
        "Exact join of Vanilla vs B2-A classification metrics across the 25 conditions.",
        "Exact match with grid/toothbrush schema.",
    )

    # ------------------------------------------------------------------
    # 3. results/b2c/bottle/ missing files (100% WITHOUT inference)
    # ------------------------------------------------------------------
    b2c_out = BOTTLE_RECON_DIR / "b2c"
    b2c_out.mkdir(parents=True, exist_ok=True)

    b2c_metrics = pd.read_csv(RESULTS_DIR / "b2c" / "bottle" / "b2c_metrics.csv")
    b2c_oracle = pd.read_csv(RESULTS_DIR / "b2c" / "bottle" / "b2c_oracle_metrics.csv")
    b2c_drift = pd.read_csv(RESULTS_DIR / "b2c" / "bottle" / "b2c_feature_drift_summary.csv")

    # 3a. b2c_memory.csv
    b2c_stats_mib = float((ARTIFACTS_DIR / "bottle_b2c_stats.pt").stat().st_size / (1024 * 1024))
    p_b2cm = b2c_out / "b2c_memory.csv"
    atomic_write_csv(p_b2cm, pd.DataFrame([
        {"method": "B2-C", "num_patches": int(bank_b.shape[0]), "memory_bank_mib": bank_mib, "alignment_mib": b2c_stats_mib}
    ]))
    _record(p_b2cm, "reconstructed_without_inference", ["artifacts/bottle_memory_bank.pt", "artifacts/bottle_b2c_stats.pt"], "Exact tensor memory + bottle_b2c_stats.pt size.", "Exact structural measurement.")

    # 3b. b2c_oracle_summary.csv
    or_cols = list(b2c_oracle.columns)
    init_col = "initial_f1" if "initial_f1" in or_cols else ("f1_initial" if "f1_initial" in or_cols else "f1_score")
    or_col = "oracle_f1" if "oracle_f1" in or_cols else "f1_oracle"
    b2c_or_sum = b2c_oracle.groupby("transformation", sort=False)[[init_col, or_col]].mean().reset_index()
    b2c_or_sum.columns = ["transformation", "initial_f1", "oracle_f1"]
    b2c_or_sum["f1_gain"] = b2c_or_sum["oracle_f1"] - b2c_or_sum["initial_f1"]
    p_b2co = b2c_out / "b2c_oracle_summary.csv"
    atomic_write_csv(p_b2co, b2c_or_sum)
    _record(p_b2co, "reconstructed_without_inference", ["results/b2c/bottle/b2c_oracle_metrics.csv"], "Family mean aggregation of initial_f1, oracle_f1, and f1_gain.", "Exact match with grid/toothbrush schema.")

    # 3c. b2c_drift_comparison.csv
    if {"mean_drift_before", "mean_drift_after"}.issubset(b2c_drift.columns):
        dcomp = b2c_drift.copy()
    else:
        dcomp = df_drift_sum.rename(columns={"mean_drift": "mean_drift_before", "std_drift": "std_drift_before"}).merge(
            b2c_drift.rename(columns={"mean_drift": "mean_drift_after", "std_drift": "std_drift_after"}),
            on=["transformation", "factor", "layer"],
            how="inner",
        )
    dcomp["mean_drift_reduction_pct"] = 100.0 * (dcomp["mean_drift_before"] - dcomp["mean_drift_after"]) / dcomp["mean_drift_before"].replace(0, np.nan)
    dcomp["std_drift_reduction_pct"] = 100.0 * (dcomp["std_drift_before"] - dcomp["std_drift_after"]) / dcomp["std_drift_before"].replace(0, np.nan)
    p_b2cd = b2c_out / "b2c_drift_comparison.csv"
    atomic_write_csv(p_b2cd, dcomp)
    _record(p_b2cd, "reconstructed_without_inference", ["results/b2c/bottle/b2c_feature_drift_summary.csv", p_drift_sum.relative_to(PROJECT_DIR).as_posix()], "Joined baseline vs CORAL feature drift summaries and computed relative reduction (%).", "Zero division handled as NaN.")

    # 3d. b2c/classification_comparison.csv (4 methods x 25 conds = 100 rows)
    b2b_metrics = pd.read_csv(RESULTS_DIR / "b2b" / "bottle" / "b2b_metrics.csv")
    c_cols = ["transformation", "factor", "fpr", "f1_score", "image_auroc", "TN", "FP", "FN", "TP", "accuracy", "precision", "recall", "average_precision"]
    cc_frames = [
        df_gm[c_cols].assign(method="Baseline"),
        b2_metrics[c_cols].assign(method="B2-A"),
        b2b_metrics[c_cols].assign(method="B2-B"),
        b2c_metrics[c_cols].assign(method="B2-C"),
    ]
    p_b2ccc = b2c_out / "classification_comparison.csv"
    atomic_write_csv(p_b2ccc, pd.concat(cc_frames, ignore_index=True))
    _record(p_b2ccc, "reconstructed_without_inference", [p_gm.relative_to(PROJECT_DIR).as_posix(), "results/b2/bottle/b2_metrics.csv", "results/b2b/bottle/b2b_metrics.csv", "results/b2c/bottle/b2c_metrics.csv"], "Stacked 4 pre-B3 methods x 25 conditions = 100 rows matching b2c/{grid,toothbrush}/classification_comparison.csv.", "Exact historical metrics.")

    # ------------------------------------------------------------------
    # 4. results/b2_comparison/bottle/ harmonized schema (100% WITHOUT inference)
    # ------------------------------------------------------------------
    b2comp_out = BOTTLE_RECON_DIR / "b2_comparison"
    b2comp_out.mkdir(parents=True, exist_ok=True)
    b2b3_cond = pd.read_csv(RESULTS_DIR / "b2_b3" / "bottle" / "test_evaluation" / "metrics_by_condition.csv")
    # Build harmonized global_comparison.csv (4 pre-B3 methods)
    gcomp_rows = []
    neutral_slugs = {s for _, _, _, s, is_n in all_conditions() if is_n}
    for m_hist, m_label, al_mib in (
        ("Vanilla", "Baseline", 0.0),
        ("Vanilla+B2-A", "B2-A", b2_stats_mib),
        ("Vanilla+B2-B", "B2-B", b2_stats_mib),
        ("Vanilla+B2-C", "B2-C", b2c_stats_mib),
    ):
        sub = b2b3_cond[b2b3_cond["method"] == m_hist]
        clean = sub[sub["neutral"] == True]
        shifted = sub[sub["neutral"] == False]
        row = {"method": m_label}
        for col in ("accuracy", "precision", "recall", "f1_score", "fpr", "image_auroc", "average_precision", "pixel_auroc", "aupro", "TN", "FP", "FN", "TP"):
            row[f"clean_{col}"] = float(clean[col].mean())
            row[f"{col}_mean"] = float(shifted[col].mean())
        row["num_patches"] = int(bank_b.shape[0])
        row["memory_bank_mib"] = bank_mib
        row["alignment_mib"] = al_mib
        row["total_mib"] = bank_mib + al_mib
        gcomp_rows.append(row)
    p_b2g = b2comp_out / "global_comparison.csv"
    atomic_write_csv(p_b2g, pd.DataFrame(gcomp_rows))
    _record(p_b2g, "reconstructed_without_inference", ["results/b2_b3/bottle/test_evaluation/metrics_by_condition.csv"], "Harmonized Bottle pre-B3 global_comparison.csv separating clean (5 neutral) vs shifted (20 perturbed) scopes.", "Matches grid/toothbrush b2_comparison/global_comparison.csv layout.")

    # Save complete provenance manifest
    manifest = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "historical_files_modified": 0,
        "output_directory": BOTTLE_RECON_DIR.relative_to(PROJECT_DIR).as_posix(),
        "reconstructed_file_count": len(provenance_entries),
        "files": provenance_entries,
    }
    atomic_write_json(BOTTLE_RECON_DIR / "bottle_reconstruction_manifest.json", manifest)
    print(f"[BottleRecon] Reconstructed {len(provenance_entries)} Bottle export files cleanly.", flush=True)
    return manifest


def build_historical_stabilization_inventory() -> dict:
    """Section 15: Exhaustive SHA-256 inventory of untracked historical resources + fresh-clone guide."""
    REPRO_DIR.mkdir(parents=True, exist_ok=True)
    targets = [
        ("results_b3", RESULTS_DIR / "b3"),
        ("results_b2_b3", RESULTS_DIR / "b2_b3"),
        ("results_b3_extended_sample_size_detailed", RESULTS_DIR / "b3_extended" / "sample_size" / "sample_size_detailed.csv"),
    ]

    entries = []
    summary_by_group = {}
    for group_name, root in targets:
        if root.is_file():
            files = [root]
        elif root.is_dir():
            files = sorted(p for p in root.rglob("*") if p.is_file())
        else:
            files = []

        grp_essential_cnt = 0
        grp_essential_bytes = 0
        grp_reconstructible_cnt = 0
        grp_reconstructible_bytes = 0

        for p in files:
            rel = p.relative_to(PROJECT_DIR).as_posix()
            sz = int(p.stat().st_size)
            ext = p.suffix.lower()
            is_npz = ext in (".npz", ".npy")
            is_ckpt = "/checkpoints/" in rel or "/test_checkpoints/" in rel
            is_fig = "/figures/" in rel and ext == ".png"
            if is_npz:
                tier = "non_essential_reconstructible_heavy"
                reason = "Dense per-pixel heatmap archive (.npz); ignored by .gitignore and reconstructible via src/b2_b3_pipeline.py."
                grp_reconstructible_cnt += 1
                grp_reconstructible_bytes += sz
            elif is_ckpt:
                tier = "optional_resume_checkpoint"
                reason = "Intermediate per-condition resume checkpoint; already consolidated in final CSVs and reconstructible."
                grp_reconstructible_cnt += 1
                grp_reconstructible_bytes += sz
            else:
                tier = "essential_scientific_reproducibility"
                if "alignment_stats" in rel:
                    reason = "Historical B2 alignment statistics (.pt) reused read-only by B1+B2 and Phase D multiseed."
                elif is_fig:
                    reason = "Historical scientific figure referenced by reports/notebooks."
                else:
                    reason = "Historical scores, thresholds, predictions, configs, or provenance required for exact reproducibility and platform serving."
                grp_essential_cnt += 1
                grp_essential_bytes += sz

            entries.append({
                "group": group_name,
                "path": rel,
                "extension": ext,
                "size_bytes": sz,
                "size_mib": round(sz / (1024 * 1024), 4),
                "reproducibility_tier": tier,
                "rationale": reason,
                "sha256": sha256_file(p),
            })

        summary_by_group[group_name] = {
            "total_files": len(files),
            "essential_files": grp_essential_cnt,
            "essential_mib": round(grp_essential_bytes / (1024 * 1024), 3),
            "reconstructible_or_checkpoint_files": grp_reconstructible_cnt,
            "reconstructible_or_checkpoint_mib": round(grp_reconstructible_bytes / (1024 * 1024), 3),
        }

    df_inv = pd.DataFrame(entries)
    atomic_write_csv(REPRO_DIR / "untracked_historical_inventory.csv", df_inv)
    payload = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "total_untracked_historical_files": len(entries),
        "total_size_mib": round(float(df_inv["size_bytes"].sum()) / (1024 * 1024), 3) if len(df_inv) else 0.0,
        "essential_files_total": int((df_inv["reproducibility_tier"] == "essential_scientific_reproducibility").sum()),
        "essential_mib_total": round(float(df_inv[df_inv["reproducibility_tier"] == "essential_scientific_reproducibility"]["size_bytes"].sum()) / (1024 * 1024), 3),
        "summary_by_group": summary_by_group,
        "recommended_stabilization_strategy": (
            "Commit essential CSV/JSON/alignment_stats (.pt) from results/b3/, results/b2_b3/, and "
            "results/b3_extended/sample_size/sample_size_detailed.csv in a dedicated stabilization commit "
            "(all individual files < 10 MiB, excluding *.npz test_maps which stay ignored by .gitignore), "
            "or distribute as a SHA-256-verified release archive paired with fresh-clone reconstruction commands."
        ),
    }
    atomic_write_json(REPRO_DIR / "untracked_historical_inventory_summary.json", payload)

    # Write fresh-clone reproduction guide
    guide_md = f"""# Guide de Reproduction Complète depuis un Nouveau Clone — LightShift-PatchCore V2

Généré le `{payload['generated_at_utc']}`.

## 1. Prérequis externes (non versionnés dans Git)
1. **Dataset MVTec AD** (licence CC BY-NC-SA 4.0, non redistribué dans le dépôt) :
   - Télécharger `bottle`, `grid`, `toothbrush` depuis le site officiel MVTec AD et extraire sous :
     - `data/mvtec_ad/bottle/`
     - `data/mvtec_ad/grid/`
     - `data/mvtec_ad/toothbrush/`
2. **Environnement Python et poids ResNet18 ImageNet :**
   ```powershell
   python -m venv .venv
   .venv\\Scripts\\pip install -r requirements.txt
   # Pré-télécharger le poids ResNet18 torchvision dans le cache torch local
   .venv\\Scripts\\python -c "from torchvision import models; models.resnet18(weights=models.ResNet18_Weights.DEFAULT)"
   ```

## 2. Ressources historiques actuellement locales uniquement (inventaire SHA-256)
| Groupe | Fichiers totaux | Fichiers essentiels (CSV/JSON/stats `.pt`) | Taille essentielle | Checkpoints / `.npz` reconstructibles |
|---|---:|---:|---:|---:|
| `results/b3/` | {summary_by_group['results_b3']['total_files']} | {summary_by_group['results_b3']['essential_files']} | {summary_by_group['results_b3']['essential_mib']:.2f} MiB | {summary_by_group['results_b3']['reconstructible_or_checkpoint_files']} ({summary_by_group['results_b3']['reconstructible_or_checkpoint_mib']:.2f} MiB) |
| `results/b2_b3/` | {summary_by_group['results_b2_b3']['total_files']} | {summary_by_group['results_b2_b3']['essential_files']} | {summary_by_group['results_b2_b3']['essential_mib']:.2f} MiB | {summary_by_group['results_b2_b3']['reconstructible_or_checkpoint_files']} ({summary_by_group['results_b2_b3']['reconstructible_or_checkpoint_mib']:.2f} MiB) |
| `results/b3_extended/sample_size/sample_size_detailed.csv` | 1 | 1 | {summary_by_group['results_b3_extended_sample_size_detailed']['essential_mib']:.2f} MiB | 0 (0.00 MiB) |

Total essentiel à stabiliser (hors `.npz` et checkpoints) : **{payload['essential_files_total']} fichiers ({payload['essential_mib_total']:.2f} MiB)**.
Inventaire SHA-256 complet : `results/phase_d/reproducibility/untracked_historical_inventory.csv`.

## 3. Reconstruction depuis zéro si les dossiers locaux historiques sont absents
```powershell
# Étape 1 : Reconstruire Vanilla+B3 (results/b3/)
python -m src.b3_pipeline
python -m src.b3_evaluation

# Étape 2 : Reconstruire B2+B3 et les 159 statistiques alignment_stats/*.pt (results/b2_b3/)
python -m src.b2_b3_pipeline
python -m src.eight_method_evaluation

# Étape 3 : Reconstruire Phase C (B1 + 16 configurations, seed 42)
python -m src.b1_finalisation_runner --source-stats-mode original_reference --b2-source-threshold-mode shared_b1_source --bootstrap-reps 5000

# Étape 4 : Reconstruire Phase D (3 graines 42/123/456, diagnostic Grid, Bottle, tableaux)
python -m src.phase_d_multiseed
python -m src.phase_d_grid_diagnostic
python -m src.phase_d_bottle_and_repro
python -m src.phase_d_stats_and_ablations
python scripts/generate_scientific_tables.py --phase-d

# Étape 5 : Vérifier l'intégrité et exécuter la suite de tests
python -m pytest tests/ -v
```
"""
    (REPRO_DIR / "FRESH_CLONE_REPRODUCTION_GUIDE.md").write_text(guide_md, encoding="utf-8")
    print(f"[Repro] Inventoried {len(entries)} untracked historical files (essential: {payload['essential_files_total']} files, {payload['essential_mib_total']:.2f} MiB)", flush=True)
    return payload


def run_all() -> dict:
    t0 = perf_counter()
    fe = load_feature_extractor()
    bottle = reconstruct_bottle_exports(feature_extractor=fe)
    repro = build_historical_stabilization_inventory()
    return {
        "elapsed_seconds": round(perf_counter() - t0, 3),
        "bottle_reconstructed_files": bottle["reconstructed_file_count"],
        "untracked_historical_files": repro["total_untracked_historical_files"],
    }


if __name__ == "__main__":
    run_all()
