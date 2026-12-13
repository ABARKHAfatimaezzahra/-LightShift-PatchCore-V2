"""Phase D — Deep Grid Failure Diagnostic, CORAL Mathematical/Spectral Analysis,
Exploratory CORAL Ablations, and 12 Documented Visual Grid Cases (300 dpi).

Reads strictly from frozen Phase C & historical artifacts (never mutates any
historical or Phase C file). All CORAL diagnostic ablations are explicitly
marked exploratory and never replace the historical CORAL baseline.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu
from sklearn.neighbors import NearestNeighbors

from src.b1_partition_guard import verify_calibration_splits, verify_test_splits
from src.b1_source_calibration import (
    all_conditions,
    atomic_write_csv,
    atomic_write_json,
    load_b2_alignment_bundle,
)
from src.b2_alignment import align_coral, align_features, align_features_b2b, matrix_power
from src.b3_calibration import conformal_threshold
from src.config import ALPHA, ARTIFACTS_DIR, CATEGORIES, DATA_DIR, PROJECT_DIR, RESULTS_DIR
from src.lighting_shift import TRANSFORMATIONS
from src.metrics import (
    compute_classification_metrics,
    compute_image_metrics,
    compute_pixel_metrics,
    load_ground_truth,
)
from src.patchcore import (
    BATCH_SIZE,
    PATCH_GRID,
    create_anomaly_map,
    extract_features,
    features_to_patches,
    load_feature_extractor,
)
from src.preprocessing import load_image, preprocess_image

PHASE_C_DIR = RESULTS_DIR / "b1_finalisation"
GRID_DIAG_DIR = RESULTS_DIR / "phase_d" / "grid_diagnostics"
GRID_VIS_DIR = RESULTS_DIR / "phase_d" / "grid_visual_cases"

KEY_METHODS = [
    "Vanilla", "Vanilla+B2-A", "Vanilla+B2-B", "Vanilla+B2-C",
    "Vanilla+B3", "Vanilla+B2-A+B3", "Vanilla+B2-B+B3", "Vanilla+B2-C+B3",
    "B1", "B1+B2-A", "B1+B2-B", "B1+B2-C",
    "B1+B3", "B1+B2-A+B3", "B1+B2-B+B3", "B1+B2-C+B3",
]

DIAG_CONDITIONS = (
    ("Brightness", 1.0, "brightness_1"),
    ("Brightness", 0.5, "brightness_0p5"),
    ("Directional Shading", 0.8, "directional_shading_0p8"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_grid_fn_and_score_analysis() -> dict:
    """Sections 11.1 & 11.2: Complete FN analysis & score/threshold/margin distributions."""
    GRID_DIAG_DIR.mkdir(parents=True, exist_ok=True)
    pred_all = pd.read_csv(PHASE_C_DIR / "sixteen_methods" / "predictions_long_16_methods.csv")
    g = pred_all[pred_all["category"] == "grid"].copy()
    g_pert = g[g["neutral"] == False].copy()
    g_anom = g_pert[g_pert["label"] == 1].copy()
    g_norm = g_pert[g_pert["label"] == 0].copy()

    # 1. FN by defect type (photometric_shifts & all_conditions)
    rows_def = []
    for scope, df_s in (("photometric_shifts", g_anom), ("all_conditions", g[g["label"] == 1])):
        for (method, defect), grp in df_s.groupby(["method", "defect_type"], sort=False):
            tp = int((grp["prediction"] == 1).sum())
            fn = int((grp["prediction"] == 0).sum())
            n = tp + fn
            rows_def.append({
                "scope": scope,
                "method": method,
                "defect_type": defect,
                "n_observations": n,
                "TP": tp,
                "FN": fn,
                "recall": tp / n if n else float("nan"),
                "fnr": fn / n if n else float("nan"),
                "mean_score": float(grp["score"].mean()),
                "median_margin_score_minus_thr": float((grp["score"] - grp["threshold"]).median()),
            })
    df_def = pd.DataFrame(rows_def)
    atomic_write_csv(GRID_DIAG_DIR / "grid_fn_by_defect_type.csv", df_def)

    # 2. FN by family & severity
    rows_fs = []
    for (method, trans), grp in g_anom.groupby(["method", "transformation"], sort=False):
        tp = int((grp["prediction"] == 1).sum())
        fn = int((grp["prediction"] == 0).sum())
        rows_fs.append({
            "grouping": "family_photometric_shifts",
            "group_value": trans,
            "method": method,
            "n_observations": tp + fn,
            "TP": tp,
            "FN": fn,
            "recall": tp / (tp + fn),
        })
    for (method, sev), grp in g[g["label"] == 1].groupby(["method", "severity_order"], sort=False):
        tp = int((grp["prediction"] == 1).sum())
        fn = int((grp["prediction"] == 0).sum())
        rows_fs.append({
            "grouping": "severity_all_conditions",
            "group_value": f"severity_{int(sev)}",
            "method": method,
            "n_observations": tp + fn,
            "TP": tp,
            "FN": fn,
            "recall": tp / (tp + fn),
        })
    atomic_write_csv(GRID_DIAG_DIR / "grid_fn_by_family_and_severity.csv", pd.DataFrame(rows_fs))

    # 3. Per-image detection matrix (57 unique Grid anomaly images x 16 methods on 20 perturbed conds)
    det_mat = g_anom.pivot_table(
        index=["path", "image", "defect_type"], columns="method", values="prediction", aggfunc="mean"
    )[KEY_METHODS].reset_index()
    det_mat["n_b3_methods_detecting_any"] = (det_mat[[m for m in KEY_METHODS if "+B3" in m]] > 0).sum(axis=1)
    atomic_write_csv(GRID_DIAG_DIR / "grid_detection_matrix_by_image.csv", det_mat)

    # 4. Exact transition counts across 1,140 perturbed anomaly image-conditions
    piv_p = g_anom.pivot_table(index=["path", "defect_type", "condition_slug"], columns="method", values="prediction")
    b3_cols = [m for m in KEY_METHODS if "+B3" in m]
    transitions = {
        "n_perturbed_anomaly_image_conditions": int(len(piv_p)),
        "n_unique_anomaly_images": int(g_anom["path"].nunique()),
        "n_unique_normal_images": int(g_norm["path"].nunique()),
        "missed_by_all_8_b3_methods": int((piv_p[b3_cols].sum(axis=1) == 0).sum()),
        "detected_vanilla_b2c_missed_after_b3": int(((piv_p["Vanilla+B2-C"] == 1) & (piv_p["Vanilla+B2-C+B3"] == 0)).sum()),
        "detected_b1_b2c_missed_after_b3": int(((piv_p["B1+B2-C"] == 1) & (piv_p["B1+B2-C+B3"] == 0)).sum()),
        "detected_b1_b2a_missed_after_b3": int(((piv_p["B1+B2-A"] == 1) & (piv_p["B1+B2-A+B3"] == 0)).sum()),
        "detected_vanilla_b2a_missed_after_b3": int(((piv_p["Vanilla+B2-A"] == 1) & (piv_p["Vanilla+B2-A+B3"] == 0)).sum()),
        "recovered_by_b1_under_adabn_b3": int(((piv_p["Vanilla+B2-A+B3"] == 0) & (piv_p["B1+B2-A+B3"] == 1)).sum()),
        "lost_by_b1_under_adabn_b3": int(((piv_p["Vanilla+B2-A+B3"] == 1) & (piv_p["B1+B2-A+B3"] == 0)).sum()),
        "coral_b3_fail_adabn_b3_pass_vanilla": int(((piv_p["Vanilla+B2-C+B3"] == 0) & (piv_p["Vanilla+B2-A+B3"] == 1)).sum()),
        "coral_b3_fail_adabn_b3_pass_b1": int(((piv_p["B1+B2-C+B3"] == 0) & (piv_p["B1+B2-A+B3"] == 1)).sum()),
        "coral_b3_fail_adabn_b3_pass_both": int((
            (piv_p["Vanilla+B2-C+B3"] == 0) & (piv_p["B1+B2-C+B3"] == 0)
            & (piv_p["Vanilla+B2-A+B3"] == 1) & (piv_p["B1+B2-A+B3"] == 1)
        ).sum()),
        "unique_images_zero_det_vanilla_coral_b3": int((det_mat["Vanilla+B2-C+B3"] == 0).sum()),
        "unique_images_zero_det_b1_coral_b3": int((det_mat["B1+B2-C+B3"] == 0).sum()),
        "unique_images_zero_det_vanilla_adabn_b3": int((det_mat["Vanilla+B2-A+B3"] == 0).sum()),
        "unique_images_zero_det_b1_adabn_b3": int((det_mat["B1+B2-A+B3"] == 0).sum()),
    }
    atomic_write_json(GRID_DIAG_DIR / "grid_transitions_summary.json", transitions)

    # 5. Load calibration scores for Grid (target_b3, perturbed 20 conditions) for Vanilla & B1
    cal_map: dict[str, np.ndarray] = {}
    van_cal_files = {
        "None": RESULTS_DIR / "b3" / "grid" / "calibration_scores.csv",
        "B2-A": RESULTS_DIR / "b2_b3" / "grid" / "b2_a" / "calibration_scores.csv",
        "B2-B": RESULTS_DIR / "b2_b3" / "grid" / "b2_b" / "calibration_scores.csv",
        "B2-C": RESULTS_DIR / "b2_b3" / "grid" / "b2_c" / "calibration_scores.csv",
    }
    neutral_slugs = {s for _, _, _, s, is_n in all_conditions() if is_n}
    for align, p in van_cal_files.items():
        if p.is_file():
            cdf = pd.read_csv(p)
            slug_col = "condition_slug" if "condition_slug" in cdf.columns else "slug"
            sc_col = "score" if "score" in cdf.columns else [c for c in cdf.columns if "score" in c.lower()][0]
            if slug_col in cdf.columns:
                cdf = cdf[~cdf[slug_col].isin(neutral_slugs)]
            cal_map[f"Vanilla|{align}"] = cdf[sc_col].to_numpy(dtype=np.float64)

    b1_cal = pd.read_csv(PHASE_C_DIR / "calibration" / "original_reference" / "grid" / "calibration_scores.csv")
    b1_cal_pert = b1_cal[~b1_cal["condition_slug"].isin(neutral_slugs)]
    b1_variant_to_align = {"b1": "None", "b1_b2_a": "B2-A", "b1_b2_b": "B2-B", "b1_b2_c": "B2-C"}
    for vcol, align in b1_variant_to_align.items():
        if "variant" in b1_cal_pert.columns:
            sub_c = b1_cal_pert[b1_cal_pert["variant"] == vcol]
            if len(sub_c):
                cal_map[f"B1|{align}"] = sub_c["score"].to_numpy(dtype=np.float64)
        elif f"score_{vcol}" in b1_cal_pert.columns:
            cal_map[f"B1|{align}"] = b1_cal_pert[f"score_{vcol}"].to_numpy(dtype=np.float64)

    # 6. Comprehensive score/threshold/margin summary for all 16 methods on Grid photometric_shifts
    score_rows = []
    for m in KEY_METHODS:
        sub = g_pert[g_pert["method"] == m]
        sn = sub[sub["label"] == 0]["score"].to_numpy(dtype=np.float64)
        sa = sub[sub["label"] == 1]["score"].to_numpy(dtype=np.float64)
        thr = sub[sub["label"] == 1]["threshold"].to_numpy(dtype=np.float64)
        margin_a = sa - thr
        margin_n = sn - sub[sub["label"] == 0]["threshold"].to_numpy(dtype=np.float64)
        fam = sub["memory_bank"].iloc[0]
        align = sub["alignment"].iloc[0]
        cal_arr = cal_map.get(f"{fam}|{align}")
        mw = mannwhitneyu(sa, sn, alternative="two-sided")
        score_rows.append({
            "method": m,
            "memory_bank": fam,
            "alignment": align,
            "uses_b3": bool(sub["uses_b3"].iloc[0]),
            "cal_median": float(np.median(cal_arr)) if cal_arr is not None and len(cal_arr) else float("nan"),
            "cal_p95": float(np.quantile(cal_arr, 0.95)) if cal_arr is not None and len(cal_arr) else float("nan"),
            "cal_p98": float(np.quantile(cal_arr, 0.98)) if cal_arr is not None and len(cal_arr) else float("nan"),
            "cal_max": float(np.max(cal_arr)) if cal_arr is not None and len(cal_arr) else float("nan"),
            "norm_median": float(np.median(sn)),
            "norm_p95": float(np.quantile(sn, 0.95)),
            "norm_max": float(np.max(sn)),
            "anom_median": float(np.median(sa)),
            "anom_p95": float(np.quantile(sa, 0.95)),
            "anom_max": float(np.max(sa)),
            "thr_median": float(np.median(thr)),
            "thr_min": float(np.min(thr)),
            "thr_max": float(np.max(thr)),
            "margin_anom_median": float(np.median(margin_a)),
            "margin_anom_p25": float(np.quantile(margin_a, 0.25)),
            "margin_anom_p75": float(np.quantile(margin_a, 0.75)),
            "margin_norm_median": float(np.median(margin_n)),
            "overlap_anom_le_norm_p95": float((sa <= np.quantile(sn, 0.95)).mean()),
            "overlap_norm_ge_anom_median": float((sn >= np.median(sa)).mean()),
            "fpr_micro": float((sub[sub["label"] == 0]["prediction"] == 1).mean()),
            "recall_micro": float((sub[sub["label"] == 1]["prediction"] == 1).mean()),
            "mann_whitney_p": float(mw.pvalue),
        })
    df_sc = pd.DataFrame(score_rows)
    atomic_write_csv(GRID_DIAG_DIR / "grid_score_distributions_summary.csv", df_sc)

    # 7. Figures 1 & 2 (300 dpi)
    _plot_grid_score_distributions(g_pert, cal_map, GRID_DIAG_DIR / "fig_grid01_score_distributions_hist_box_ecdf.png")
    _plot_grid_fn_and_margins(df_def, g_anom, GRID_DIAG_DIR / "fig_grid02_fn_by_defect_type_and_margins.png")

    return {"transitions": transitions, "score_summary_rows": len(df_sc)}


def _plot_grid_score_distributions(g_pert: pd.DataFrame, cal_map: dict[str, np.ndarray], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), dpi=300)
    combos = [
        ("Vanilla", "None"), ("Vanilla", "B2-A"), ("Vanilla", "B2-B"), ("Vanilla", "B2-C"),
        ("B1", "None"), ("B1", "B2-A"), ("B1", "B2-B"), ("B1", "B2-C"),
    ]
    for ax, (fam, align) in zip(axes.flat, combos):
        m_src = fam if align == "None" else f"{fam}+{align}"
        m_b3 = f"{m_src}+B3"
        sub_s = g_pert[g_pert["method"] == m_src]
        sub_b = g_pert[g_pert["method"] == m_b3]
        sn = sub_s[sub_s["label"] == 0]["score"].to_numpy()
        sa = sub_s[sub_s["label"] == 1]["score"].to_numpy()
        cal = cal_map.get(f"{fam}|{align}")
        thr_src = float(sub_s["threshold"].median())
        thr_b3 = float(sub_b["threshold"].median())

        # Empirical CDF
        for arr, lbl, col, ls in [
            (cal, "Cal target_b3", "#1f77b4", "--"),
            (sn, "Test normal", "#2ca02c", "-"),
            (sa, "Test anomalie", "#d62728", "-"),
        ]:
            if arr is not None and len(arr):
                xs = np.sort(arr)
                ys = np.arange(1, len(xs) + 1) / len(xs)
                ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, linewidth=1.6)
        ax.axvline(thr_src, color="#ff7f0e", linestyle=":", linewidth=1.6, label=f"Src thr ({thr_src:.2f})")
        ax.axvline(thr_b3, color="#000000", linestyle="-.", linewidth=1.6, label=f"B3 med ({thr_b3:.2f})")
        rec_b3 = (sub_b[sub_b["label"] == 1]["prediction"] == 1).mean() * 100
        ax.set_title(f"{m_b3}\nRecall={rec_b3:.1f}%", fontsize=10, fontweight="bold")
        ax.set_xlabel("Score 1-NN euclidien", fontsize=8.5)
        ax.set_ylabel("ECDF", fontsize=8.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6.8, loc="lower right")
    fig.suptitle("Grid (photometric_shifts, 20 conditions) — Distributions ECDF des scores (Cal / Test Normal / Test Anomalie) et seuils", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_grid_fn_and_margins(df_def: pd.DataFrame, g_anom: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2), dpi=300)

    # Panel A: Recall by defect type for the 8 B3 methods
    sub_d = df_def[(df_def["scope"] == "photometric_shifts") & (df_def["method"].str.contains(r"\+B3"))].copy()
    b3_order = [m for m in KEY_METHODS if "+B3" in m]
    piv = sub_d.pivot(index="method", columns="defect_type", values="recall").reindex(b3_order) * 100.0
    im = ax1.imshow(piv.to_numpy(), cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax1.set_xticks(range(len(piv.columns)))
    ax1.set_xticklabels(piv.columns, rotation=25, ha="right", fontsize=9)
    ax1.set_yticks(range(len(piv.index)))
    ax1.set_yticklabels(piv.index, fontsize=9)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iloc[i, j]
            ax1.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=ax1, label="Recall (%)")
    ax1.set_title("Recall (%) sur Grid par type de défaut (8 méthodes B3, photometric_shifts)", fontsize=10.5, fontweight="bold")

    # Panel B: Boxplots of (score - threshold) margin on Grid anomalies
    margins = [
        (g_anom[g_anom["method"] == m]["score"] - g_anom[g_anom["method"] == m]["threshold"]).to_numpy()
        for m in b3_order
    ]
    bp = ax2.boxplot(margins, vert=False, tick_labels=b3_order, showfliers=False, patch_artist=True)
    for patch, m in zip(bp["boxes"], b3_order):
        patch.set_facecolor("#d62728" if "B2-C" in m else ("#2ca02c" if "B2-A" in m else "#4c72b0"))
        patch.set_alpha(0.65)
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.4, label="Seuil de décision (marge = 0)")
    ax2.set_xlabel("Marge décisionnelle anomalie (score − seuil B3)", fontsize=9.5)
    ax2.set_title("Marges anomalie (score − seuil) sur Grid — séparation vs seuil B3", fontsize=10.5, fontweight="bold")
    ax2.grid(alpha=0.25, axis="x")
    ax2.legend(fontsize=8.5, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_coral_spectral_analysis() -> pd.DataFrame:
    """Section 11.3: Mathematical & spectral CORAL audit across Grid, Bottle, Toothbrush."""
    GRID_DIAG_DIR.mkdir(parents=True, exist_ok=True)
    conditions = all_conditions()
    rows = []
    for cat in CATEGORIES:
        d = RESULTS_DIR / "b2_b3" / cat / "b2_c" / "alignment_stats"
        src = torch.load(d / "source_stats.pt", map_location="cpu", weights_only=False)
        for trans, factor, _, slug, is_neutral in conditions:
            tgt = torch.load(d / f"target_b2_{slug}.pt", map_location="cpu", weights_only=False)
            for layer in ("layer2", "layer3"):
                ms, cs = src[layer]
                mt, ct = tgt[layer]
                cs_np = cs.numpy().astype(np.float64)
                ct_np = ct.numpy().astype(np.float64)
                es = np.linalg.eigvalsh(cs_np)
                et = np.linalg.eigvalsh(ct_np)
                ridge = max(1e-8, 1e-3 * float(cs.diag().mean().item()))
                A = (matrix_power(ct, ridge, -0.5) @ matrix_power(cs, ridge, 0.5)).numpy().astype(np.float64)
                svA = np.linalg.svd(A, compute_uv=False)
                cov_rel = float(np.linalg.norm(ct_np - cs_np, ord="fro") / max(np.linalg.norm(cs_np, ord="fro"), 1e-12))
                mean_shift = float(np.linalg.norm(mt.numpy() - ms.numpy()))
                diff_I = float(np.linalg.norm(A - np.eye(A.shape[0]), ord="fro") / math.sqrt(A.shape[0]))
                rows.append({
                    "category": cat,
                    "transformation": trans,
                    "factor": float(factor),
                    "condition_slug": slug,
                    "neutral": bool(is_neutral),
                    "layer": layer,
                    "dim": int(cs_np.shape[0]),
                    "ridge": ridge,
                    "src_eig_min": float(es.min()),
                    "src_eig_p10": float(np.percentile(es, 10)),
                    "src_eig_median": float(np.median(es)),
                    "src_eig_max": float(es.max()),
                    "src_n_eig_lt_1e4": int((es < 1e-4).sum()),
                    "tgt_eig_min": float(et.min()),
                    "tgt_eig_p10": float(np.percentile(et, 10)),
                    "tgt_eig_median": float(np.median(et)),
                    "tgt_eig_max": float(et.max()),
                    "tgt_n_eig_lt_1e4": int((et < 1e-4).sum()),
                    "src_reg_cond": float((es.max() + ridge) / max(max(es.min(), 0.0) + ridge, 1e-12)),
                    "tgt_reg_cond": float((et.max() + ridge) / max(max(et.min(), 0.0) + ridge, 1e-12)),
                    "cov_rel_fro_diff": cov_rel,
                    "mean_l2_shift": mean_shift,
                    "A_sv_min": float(svA.min()),
                    "A_sv_median": float(np.median(svA)),
                    "A_sv_max": float(svA.max()),
                    "A_cond": float(svA.max() / max(svA.min(), 1e-12)),
                    "A_minus_I_rms": diff_I,
                })
    df_spec = pd.DataFrame(rows)
    atomic_write_csv(GRID_DIAG_DIR / "coral_spectral_conditioning_all_categories.csv", df_spec)

    # Plot 300-dpi spectral comparison
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)
    # 1. Neutral layer3 eigenvalue spectrum
    ax = axes[0]
    for cat, col in (("grid", "#d62728"), ("bottle", "#1f77b4"), ("toothbrush", "#2ca02c")):
        src = torch.load(RESULTS_DIR / "b2_b3" / cat / "b2_c" / "alignment_stats" / "source_stats.pt", map_location="cpu", weights_only=False)
        es = np.sort(np.linalg.eigvalsh(src["layer3"][1].numpy()))[::-1]
        ax.semilogy(np.maximum(es, 1e-10), label=f"{cat} (n_lt_1e-4={(es<1e-4).sum()})", color=col, linewidth=1.8)
    ax.axhline(1.7e-5, color="black", linestyle=":", label="Grid ridge (1.7e-5)")
    ax.set_title("Spectre des valeurs propres layer3 (256D)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Indice propre trié")
    ax.set_ylabel("Valeur propre (log)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # 2. Neutral covariance relative discrepancy ||C_t - C_s|| / ||C_s||
    ax = axes[1]
    neut = df_spec[df_spec["condition_slug"] == "brightness_1"]
    x = np.arange(3)
    w = 0.35
    l2_vals = [neut[(neut["category"] == c) & (neut["layer"] == "layer2")]["cov_rel_fro_diff"].iloc[0] for c in CATEGORIES]
    l3_vals = [neut[(neut["category"] == c) & (neut["layer"] == "layer3")]["cov_rel_fro_diff"].iloc[0] for c in CATEGORIES]
    ax.bar(x - w/2, l2_vals, w, label="layer2 (128D)", color="#4c72b0")
    ax.bar(x + w/2, l3_vals, w, label="layer3 (256D)", color="#dd8452")
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in CATEGORIES])
    ax.set_ylabel("||C_target − C_source||_F / ||C_source||_F")
    ax.set_title("Écart de covariance en condition NEUTRE (brightness_1)", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8.5)

    # 3. Max singular value of CORAL matrix A across all 25 conditions (layer3)
    ax = axes[2]
    l3_all = df_spec[df_spec["layer"] == "layer3"]
    data_box = [l3_all[l3_all["category"] == c]["A_sv_max"].to_numpy() for c in CATEGORIES]
    ax.boxplot(data_box, tick_labels=[c.capitalize() for c in CATEGORIES], patch_artist=True)
    ax.set_ylabel("Plus grande valeur singulière σ_max(A)")
    ax.set_title("Amplification maximale CORAL σ_max(A) sur layer3 (25 conds)", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(GRID_DIAG_DIR / "fig_grid03_coral_spectral_comparison.png", dpi=300)
    plt.close(fig)
    return df_spec


def _custom_coral_params(source_c: dict, target_c: dict, ridge_scale: float, active_layers: tuple[str, ...]) -> dict:
    params = {}
    for layer in ("layer2", "layer3"):
        ms, cs = source_c[layer]
        mt, ct = target_c[layer]
        if layer in active_layers:
            ridge = max(1e-8, ridge_scale * float(cs.diag().mean().item()))
            mat = matrix_power(ct, ridge, -0.5) @ matrix_power(cs, ridge, 0.5)
            params[layer] = (mt.float(), ms.float(), mat.float())
        else:
            eye = torch.eye(cs.shape[0], dtype=torch.float32)
            zeros = torch.zeros_like(ms, dtype=torch.float32)
            params[layer] = (zeros, zeros, eye)
    return params


@torch.inference_mode()
def run_coral_diagnostic_ablations(feature_extractor=None) -> pd.DataFrame:
    """Section 11.4: Pre-registered EXPLORATORY diagnostic CORAL ablations on Grid (3 conditions)."""
    GRID_DIAG_DIR.mkdir(parents=True, exist_ok=True)
    ablation_specs = [
        {"variant_id": "none_baseline", "family": "None", "ridge_scale": None, "active_layers": "none"},
        {"variant_id": "adabn_b2_a", "family": "B2-A", "ridge_scale": None, "active_layers": "layer2+layer3"},
        {"variant_id": "instancenorm_b2_b", "family": "B2-B", "ridge_scale": None, "active_layers": "layer2+layer3"},
        {"variant_id": "coral_ridge_1e-4_l2l3", "family": "CORAL_diag", "ridge_scale": 1e-4, "active_layers": "layer2+layer3"},
        {"variant_id": "coral_ridge_1e-3_l2l3_historical", "family": "CORAL_hist", "ridge_scale": 1e-3, "active_layers": "layer2+layer3"},
        {"variant_id": "coral_ridge_1e-2_l2l3", "family": "CORAL_diag", "ridge_scale": 1e-2, "active_layers": "layer2+layer3"},
        {"variant_id": "coral_ridge_1e-1_l2l3", "family": "CORAL_diag", "ridge_scale": 1e-1, "active_layers": "layer2+layer3"},
        {"variant_id": "coral_ridge_1p0_l2l3", "family": "CORAL_diag", "ridge_scale": 1.0, "active_layers": "layer2+layer3"},
        {"variant_id": "coral_ridge_1e-3_layer2_only", "family": "CORAL_diag", "ridge_scale": 1e-3, "active_layers": "layer2"},
        {"variant_id": "coral_ridge_1e-3_layer3_only", "family": "CORAL_diag", "ridge_scale": 1e-3, "active_layers": "layer3"},
        {"variant_id": "coral_ridge_1e-1_layer2_only", "family": "CORAL_diag", "ridge_scale": 1e-1, "active_layers": "layer2"},
        {"variant_id": "coral_ridge_1e-1_layer3_only", "family": "CORAL_diag", "ridge_scale": 1e-1, "active_layers": "layer3"},
    ]
    # Freeze diagnostic configuration BEFORE execution
    atomic_write_json(GRID_DIAG_DIR / "coral_diagnostic_ablation_config.json", {
        "schema_version": 1,
        "frozen_at_utc": _utc_now(),
        "status": "exploratory_diagnostic_only",
        "replaces_historical_coral": False,
        "warning": "Exploratory diagnostic on Grid only; never select best test parameters as an independent validation.",
        "category": "grid",
        "conditions": [slug for _, _, slug in DIAG_CONDITIONS],
        "banks_tested": ["Vanilla (seed 42)", "B1 (seed 42)"],
        "ablation_variants": ablation_specs,
    })

    if feature_extractor is None:
        feature_extractor = load_feature_extractor()

    t0 = perf_counter()
    splits = verify_calibration_splits("grid")
    cal_imgs = [load_image(p) for p in splits["target_b3"]]
    test_paths, y_true_u8, _, gt_masks = verify_test_splits("grid", splits, verify_masks=True)
    assert gt_masks is not None
    test_imgs = [load_image(p) for p in test_paths]
    y_true = y_true_u8.astype(np.int64)

    knns = {}
    for fam, p in (("Vanilla", ARTIFACTS_DIR / "grid_memory_bank.pt"), ("B1", ARTIFACTS_DIR / "grid_memory_bank_b1.pt")):
        bank = torch.load(p, map_location="cpu", weights_only=True)
        knns[fam] = NearestNeighbors(n_neighbors=1, metric="euclidean", algorithm="brute", n_jobs=-1).fit(bank.numpy())

    c_dir = RESULTS_DIR / "b2_b3" / "grid" / "b2_c" / "alignment_stats"
    src_c = torch.load(c_dir / "source_stats.pt", map_location="cpu", weights_only=False)

    def _extract_raw(imgs):
        l2, l3 = [], []
        for s in range(0, len(imgs), BATCH_SIZE):
            b = torch.stack([preprocess_image(im)[0] for im in imgs[s:s + BATCH_SIZE]])
            f = extract_features(b, feature_extractor)
            l2.append(f["layer2"].cpu())
            l3.append(f["layer3"].cpu())
        return {"layer2": torch.cat(l2, dim=0), "layer3": torch.cat(l3, dim=0)}

    rows = []
    for trans, factor, slug in DIAG_CONDITIONS:
        fn, _ = TRANSFORMATIONS[trans]
        cal_raw = _extract_raw([fn(im, factor) for im in cal_imgs])
        test_raw = _extract_raw([fn(im, factor) for im in test_imgs])
        bundle = load_b2_alignment_bundle("grid", slug, source_stats_mode="original_reference")
        tgt_c = torch.load(c_dir / f"target_b2_{slug}.pt", map_location="cpu", weights_only=False)

        for spec in ablation_specs:
            vid = spec["variant_id"]
            if spec["family"] == "None":
                cal_al, test_al = cal_raw, test_raw
                a_sv_max = 1.0
            elif spec["family"] == "B2-A":
                cal_al = align_features(cal_raw, bundle["source_ab"], bundle["target_a"])
                test_al = align_features(test_raw, bundle["source_ab"], bundle["target_a"])
                a_sv_max = float("nan")
            elif spec["family"] == "B2-B":
                cal_al = align_features_b2b(cal_raw, bundle["source_ab"])
                test_al = align_features_b2b(test_raw, bundle["source_ab"])
                a_sv_max = float("nan")
            else:
                layers = ("layer2", "layer3") if spec["active_layers"] == "layer2+layer3" else (spec["active_layers"],)
                params = _custom_coral_params(src_c, tgt_c, float(spec["ridge_scale"]), layers)
                cal_al = align_coral(cal_raw, params)
                test_al = align_coral(test_raw, params)
                svs = [float(np.linalg.svd(params[l][2].numpy(), compute_uv=False).max()) for l in layers]
                a_sv_max = max(svs)

            cal_patches = features_to_patches(cal_al).numpy()
            test_patches = features_to_patches(test_al).numpy()
            n_patches = PATCH_GRID[0] * PATCH_GRID[1]

            for fam, knn in knns.items():
                c_dists = knn.kneighbors(cal_patches)[0].reshape(len(cal_imgs), n_patches)
                c_scores = c_dists.max(axis=1).astype(np.float64)
                thr_b3 = float(conformal_threshold(c_scores, ALPHA))

                t_dists = knn.kneighbors(test_patches)[0].reshape(len(test_imgs), n_patches)
                t_scores = t_dists.max(axis=1).astype(np.float64)
                y_pred = (t_scores > thr_b3).astype(np.int64)
                cls_m = compute_classification_metrics(y_true, y_pred)
                img_m = compute_image_metrics(y_true, t_scores)
                amaps = np.stack([create_anomaly_map(t_dists[i]) for i in range(len(test_imgs))], axis=0)
                pix_m = compute_pixel_metrics(gt_masks, amaps)

                sn = t_scores[y_true == 0]
                sa = t_scores[y_true == 1]
                rows.append({
                    "condition_slug": slug,
                    "memory_bank": fam,
                    "variant_id": vid,
                    "family": spec["family"],
                    "ridge_scale": spec["ridge_scale"],
                    "active_layers": spec["active_layers"],
                    "A_sv_max": a_sv_max,
                    "cal_p95": float(np.quantile(c_scores, 0.95)),
                    "cal_max": float(np.max(c_scores)),
                    "b3_threshold": thr_b3,
                    "test_norm_median": float(np.median(sn)),
                    "test_norm_p95": float(np.quantile(sn, 0.95)),
                    "test_anom_median": float(np.median(sa)),
                    "test_anom_p95": float(np.quantile(sa, 0.95)),
                    "fpr_b3": float(cls_m["fpr"]),
                    "recall_b3": float(cls_m["recall"]),
                    "f1_b3": float(cls_m["f1_score"]),
                    "image_auroc": float(img_m["image_auroc"]),
                    "pixel_auroc": float(pix_m["pixel_auroc"]),
                    "aupro": float(pix_m["aupro"]),
                })

    df_ab = pd.DataFrame(rows)
    atomic_write_csv(GRID_DIAG_DIR / "coral_diagnostic_ablation_results.csv", df_ab)
    print(f"[GridDiag] Exploratory CORAL ablations finished ({len(df_ab)} rows) in {perf_counter()-t0:.1f}s", flush=True)

    # Plot 300-dpi figure
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=300)
    sub_b1 = df_ab[df_ab["memory_bank"] == "B1"].groupby("variant_id", sort=False).mean(numeric_only=True)
    order = [s["variant_id"] for s in ablation_specs]
    sub_b1 = sub_b1.reindex(order)
    y_pos = np.arange(len(order))
    short_lbl = [
        "None", "B2-A (AdaBN)", "B2-B (InstNorm)",
        "CORAL r=1e-4", "CORAL r=1e-3 (hist)", "CORAL r=1e-2", "CORAL r=1e-1", "CORAL r=1.0",
        "CORAL L2 only (1e-3)", "CORAL L3 only (1e-3)", "CORAL L2 only (1e-1)", "CORAL L3 only (1e-1)",
    ]
    for ax, col, title, xlim in (
        (axes[0], "image_auroc", "Image AUROC (moy. 3 conds Grid, B1)", (0.65, 1.0)),
        (axes[1], "recall_b3", "Recall sous B3 (moy. 3 conds Grid, B1)", (0.0, 0.85)),
        (axes[2], "b3_threshold", "Seuil conforme B3 moyen (Grid, B1)", (1.5, 4.0)),
    ):
        cols = ["#d62728" if "hist" in k else ("#2ca02c" if k == "adabn_b2_a" else "#4c72b0") for k in order]
        ax.barh(y_pos, sub_b1[col].to_numpy(), color=cols, alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(short_lbl if ax is axes[0] else [""] * len(order), fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(*xlim)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.25, axis="x")
        for i, v in enumerate(sub_b1[col].to_numpy()):
            ax.text(v + 0.01 * (xlim[1] - xlim[0]), i, f"{v:.3f}", va="center", fontsize=7.5)
    fig.suptitle("Ablations diagnostiques exploratoires CORAL sur Grid (brightness_1, brightness_0p5, directional_shading_0p8)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(GRID_DIAG_DIR / "fig_grid04_coral_diagnostic_ablations.png", dpi=300)
    plt.close(fig)
    return df_ab


@torch.inference_mode()
def run_grid_12_visual_cases(feature_extractor=None) -> list[dict]:
    """Section 12: 12 explicitly selected Grid visual cases with targeted heatmap inference (~8s CPU)."""
    GRID_VIS_DIR.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(PHASE_C_DIR / "sixteen_methods" / "predictions_long_16_methods.csv")
    g = pred[(pred["category"] == "grid") & (pred["neutral"] == False) & (pred["label"] == 1)].copy()
    piv_p = g.pivot_table(index=["path", "defect_type", "condition_slug", "transformation", "factor"], columns="method", values="prediction")
    piv_s = g.pivot_table(index=["path", "defect_type", "condition_slug", "transformation", "factor"], columns="method", values="score")
    piv_t = g.pivot_table(index=["path", "defect_type", "condition_slug", "transformation", "factor"], columns="method", values="threshold")

    b3_cols = [m for m in KEY_METHODS if "+B3" in m]

    def _pick_two_diverse(mask: pd.Series, case_group: str, criterion: str) -> list[dict]:
        sub = piv_p[mask]
        if sub.empty:
            return []
        chosen = []
        used_imgs = set()
        used_defects = set()
        # First pass: maximize defect diversity deterministically (sorted index)
        for idx in sorted(sub.index):
            if idx[0] in used_imgs:
                continue
            if idx[1] not in used_defects or len(chosen) == 0:
                chosen.append(idx)
                used_imgs.add(idx[0])
                used_defects.add(idx[1])
                if len(chosen) == 2:
                    break
        # Fallback if all candidates share one defect type
        if len(chosen) < 2:
            for idx in sorted(sub.index):
                if idx[0] not in used_imgs:
                    chosen.append(idx)
                    used_imgs.add(idx[0])
                    if len(chosen) == 2:
                        break
        return [
            {
                "case_group": case_group,
                "selection_criterion": criterion,
                "pool_size": int(len(sub)),
                "path": idx[0],
                "defect_type": idx[1],
                "condition_slug": idx[2],
                "transformation": idx[3],
                "factor": float(idx[4]),
            }
            for idx in chosen
        ]

    selected = []
    selected.extend(_pick_two_diverse(
        (piv_p["Vanilla+B2-A+B3"] == 1) & (piv_p["B1+B2-A+B3"] == 1) & (piv_p["B1+B2-C+B3"] == 1),
        "01_tp_universal",
        "TP under Vanilla+B2-A+B3, B1+B2-A+B3, and B1+B2-C+B3",
    ))
    selected.extend(_pick_two_diverse(
        piv_p[b3_cols].sum(axis=1) == 0,
        "02_fn_universal",
        "FN under all 8 conformal (+B3) configurations",
    ))
    selected.extend(_pick_two_diverse(
        (piv_p["Vanilla+B2-A+B3"] == 0) & (piv_p["B1+B2-A+B3"] == 1),
        "03_recovered_by_b1",
        "FN under Vanilla+B2-A+B3 recovered as TP under B1+B2-A+B3",
    ))
    selected.extend(_pick_two_diverse(
        (piv_p["B1+B2-A"] == 1) & (piv_p["B1+B2-A+B3"] == 0),
        "04_lost_after_b3",
        "TP under B1+B2-A (source threshold) lost as FN under B1+B2-A+B3",
    ))
    selected.extend(_pick_two_diverse(
        (piv_p["Vanilla+B2-C+B3"] == 0) & (piv_p["B1+B2-C+B3"] == 0)
        & (piv_p["Vanilla+B2-A+B3"] == 1) & (piv_p["B1+B2-A+B3"] == 1),
        "05_coral_fail_adabn_pass",
        "FN under both CORAL+B3 variants while TP under both AdaBN+B3 variants",
    ))
    selected.extend(_pick_two_diverse(
        (piv_p["Vanilla+B2-A+B3"] == 1) & (piv_p["B1+B2-A+B3"] == 0),
        "06_unfavorable_to_b1",
        "Unfavorable to B1: TP under Vanilla+B2-A+B3 lost as FN under B1+B2-A+B3",
    ))

    if feature_extractor is None:
        feature_extractor = load_feature_extractor()

    knns = {
        "Vanilla": NearestNeighbors(n_neighbors=1, metric="euclidean", algorithm="brute", n_jobs=-1).fit(
            torch.load(ARTIFACTS_DIR / "grid_memory_bank.pt", map_location="cpu", weights_only=True).numpy()
        ),
        "B1": NearestNeighbors(n_neighbors=1, metric="euclidean", algorithm="brute", n_jobs=-1).fit(
            torch.load(ARTIFACTS_DIR / "grid_memory_bank_b1.pt", map_location="cpu", weights_only=True).numpy()
        ),
    }

    t0 = perf_counter()
    gt_dir = DATA_DIR / "grid" / "ground_truth"
    rendered_cases = []
    methods_6 = ["Vanilla+B3", "Vanilla+B2-A+B3", "Vanilla+B2-C+B3", "B1+B3", "B1+B2-A+B3", "B1+B2-C+B3"]

    for case in selected:
        full_path = PROJECT_DIR / case["path"]
        orig_img = load_image(full_path)
        fn, _ = TRANSFORMATIONS[case["transformation"]]
        shifted_img = fn(orig_img, case["factor"])
        mask = load_ground_truth(full_path, gt_dir)

        raw = extract_features(preprocess_image(shifted_img), feature_extractor)
        bundle = load_b2_alignment_bundle("grid", case["condition_slug"], source_stats_mode="original_reference")
        aligned = {
            "None": raw,
            "B2-A": align_features(raw, bundle["source_ab"], bundle["target_a"]),
            "B2-C": align_coral(raw, bundle["coral_params"]),
        }
        maps = {}
        idx = (case["path"], case["defect_type"], case["condition_slug"], case["transformation"], case["factor"])
        case_metrics = {}
        for fam in ("Vanilla", "B1"):
            for al in ("None", "B2-A", "B2-C"):
                m_b3 = f"{fam}+B3" if al == "None" else f"{fam}+{al}+B3"
                patches = features_to_patches(aligned[al]).numpy()
                dists = knns[fam].kneighbors(patches)[0].flatten()
                amap = create_anomaly_map(dists)
                maps[m_b3] = amap
                case_metrics[m_b3] = {
                    "score": float(piv_s.loc[idx, m_b3]),
                    "threshold_b3": float(piv_t.loc[idx, m_b3]),
                    "pred_b3": int(piv_p.loc[idx, m_b3]),
                }
        case["metrics_b3"] = case_metrics
        rendered_cases.append((case, orig_img.resize((224, 224)), shifted_img.resize((224, 224)), mask, maps))

    elapsed_s = perf_counter() - t0
    print(f"[GridVis] Targeted heatmap inference for {len(rendered_cases)} Grid cases done in {elapsed_s:.2f}s", flush=True)

    # Render one 300-dpi figure per case group (2 rows x 9 columns)
    by_group: dict[str, list] = {}
    for item in rendered_cases:
        by_group.setdefault(item[0]["case_group"], []).append(item)

    group_titles = {
        "01_tp_universal": "Cas 1–2 : Vrais Positifs universels (détectés même par CORAL+B3)",
        "02_fn_universal": "Cas 3–4 : Faux Négatifs universels (manqués par les 8 méthodes B3)",
        "03_recovered_by_b1": "Cas 5–6 : Défauts récupérés par B1 (Vanilla+B2-A+B3 FN → B1+B2-A+B3 TP)",
        "04_lost_after_b3": "Cas 7–8 : Défauts perdus après B3 (B1+B2-A TP → B1+B2-A+B3 FN)",
        "05_coral_fail_adabn_pass": "Cas 9–10 : Échecs CORAL+B3 / Succès AdaBN+B3 (Vanilla & B1)",
        "06_unfavorable_to_b1": "Cas 11–12 : Cas défavorables à B1 (Vanilla+B2-A+B3 TP → B1+B2-A+B3 FN)",
    }

    for grp_id, items in sorted(by_group.items()):
        nrows = len(items)
        fig, axes = plt.subplots(nrows, 9, figsize=(20, 3.0 * nrows + 0.9), dpi=300)
        if nrows == 1:
            axes = np.expand_dims(axes, axis=0)
        for r, (case, orig_im, sh_im, mask, maps) in enumerate(items):
            # Coherent shared visual scale across all 6 heatmaps in the same row
            all_vals = np.concatenate([m.ravel() for m in maps.values()])
            vmin = float(np.percentile(all_vals, 5))
            vmax = float(np.percentile(all_vals, 99.5))
            if vmax <= vmin:
                vmax = vmin + 1e-3

            axes[r, 0].imshow(orig_im)
            axes[r, 0].set_title(f"Orig ({case['defect_type']})\n{Path(case['path']).name}", fontsize=7.8)
            axes[r, 1].imshow(sh_im)
            axes[r, 1].set_title(f"Perturbée\n{case['condition_slug']}", fontsize=7.8)
            axes[r, 2].imshow(mask, cmap="gray", vmin=0, vmax=1)
            axes[r, 2].set_title("Masque GT", fontsize=7.8)

            for c_idx, m_b3 in enumerate(methods_6, start=3):
                im_h = axes[r, c_idx].imshow(maps[m_b3], cmap="inferno", vmin=vmin, vmax=vmax)
                cm = case["metrics_b3"][m_b3]
                tag = "TP" if cm["pred_b3"] == 1 else "FN"
                color = "#1b7837" if tag == "TP" else "#b2182b"
                axes[r, c_idx].set_title(
                    f"{m_b3}\ns={cm['score']:.2f} | τ={cm['threshold_b3']:.2f} [{tag}]",
                    fontsize=7.2, color=color, fontweight="bold",
                )
                if c_idx == 8:
                    cbar = fig.colorbar(im_h, ax=axes[r, c_idx], fraction=0.046, pad=0.04)
                    cbar.ax.tick_params(labelsize=6.5)
                    cbar.set_label(f"[{vmin:.2f}, {vmax:.2f}]", fontsize=6.5)

            for c_idx in range(9):
                axes[r, c_idx].axis("off")

        fig.suptitle(
            f"{group_titles.get(grp_id, grp_id)} — Échelle partagée [p5, p99.5] par ligne",
            fontsize=11, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(GRID_VIS_DIR / f"panel_{grp_id}.png", dpi=300)
        plt.close(fig)

    # Save manifest CSV & JSON + explanatory markdown
    flat_rows = []
    for i, (case, _, _, _, _) in enumerate(rendered_cases, start=1):
        row = {
            "case_id": i,
            "case_group": case["case_group"],
            "selection_criterion": case["selection_criterion"],
            "pool_size": case["pool_size"],
            "path": case["path"],
            "defect_type": case["defect_type"],
            "condition_slug": case["condition_slug"],
        }
        for m_b3 in methods_6:
            cm = case["metrics_b3"][m_b3]
            row[f"{m_b3}_score"] = cm["score"]
            row[f"{m_b3}_thr"] = cm["threshold_b3"]
            row[f"{m_b3}_pred"] = cm["pred_b3"]
        flat_rows.append(row)
    atomic_write_csv(GRID_VIS_DIR / "grid_visual_cases_manifest.csv", pd.DataFrame(flat_rows))
    atomic_write_json(GRID_VIS_DIR / "grid_visual_cases_manifest.json", {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "targeted_inference_seconds": round(elapsed_s, 3),
        "n_cases": len(flat_rows),
        "heatmap_scale_policy": "Shared per-row [p5, p99.5] across all 6 heatmaps (Vanilla/B1 x None/B2-A/B2-C)",
        "cases": [c for c, _, _, _, _ in rendered_cases],
    })
    return flat_rows


def run_all_grid_diagnostics() -> dict:
    t0 = perf_counter()
    fe = load_feature_extractor()
    fn_res = run_grid_fn_and_score_analysis()
    spec_df = run_coral_spectral_analysis()
    abl_df = run_coral_diagnostic_ablations(feature_extractor=fe)
    vis_cases = run_grid_12_visual_cases(feature_extractor=fe)
    summary = {
        "schema_version": 1,
        "completed_at_utc": _utc_now(),
        "elapsed_seconds": round(perf_counter() - t0, 3),
        "fn_transitions": fn_res["transitions"],
        "spectral_rows": int(len(spec_df)),
        "coral_ablation_rows": int(len(abl_df)),
        "visual_cases_count": len(vis_cases),
    }
    atomic_write_json(GRID_DIAG_DIR / "grid_diagnostic_summary.json", summary)
    print(f"[GridDiag] COMPLETE in {summary['elapsed_seconds']:.1f}s", flush=True)
    return summary


if __name__ == "__main__":
    run_all_grid_diagnostics()
