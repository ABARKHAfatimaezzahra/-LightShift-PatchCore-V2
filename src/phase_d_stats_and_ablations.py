"""Phase D — Multiseed (42, 123, 456) Statistical Validation, Factorial Ablations,
Stability Classification, and 300-dpi Scientific Figures (Sections 9 & 10).

Strictly separates:
1. Inter-seed variability (K = 3, df = 2, Student t_0.975 = 4.302653) capturing
   coreset projection, greedy start, B1 augmentation assignment, and recalibration.
2. Test-set sampling uncertainty via paired original-image clustered stratified
   bootstrap (B = 5,000, preserving exact pairing across seeds, methods, conditions).
3. Calibration uncertainty (explicitly documented as not captured by fixed-threshold
   test bootstrap).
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
from scipy.stats import t as student_t

from src.b1_source_calibration import atomic_write_csv, atomic_write_json
from src.config import CATEGORIES, RESULTS_DIR
from src.phase_d_multiseed import METHOD_ORDER_16, MULTISEED_DIR, PHASE_D_DIR, SEEDS_ALL

STAT_DIR = PHASE_D_DIR / "statistical_validation"
ABL_DIR = PHASE_D_DIR / "ablations"
FIG_DIR = PHASE_D_DIR / "global_summary" / "figures"

K_SEEDS = 3
DF_SEEDS = K_SEEDS - 1
T_CRIT_95 = float(student_t.ppf(0.975, df=DF_SEEDS))  # 4.302652729911275

METRICS_ALL = (
    "fpr", "recall", "precision", "f1_score",
    "image_auroc", "average_precision", "pixel_auroc", "aupro",
)

PRIMARY_CONTRASTS = (
    ("B1 - Vanilla", "Vanilla", "B1", "B1_contribution"),
    ("B1+B3 - Vanilla+B3", "Vanilla+B3", "B1+B3", "B1_contribution"),
    ("B1+B2-A - Vanilla+B2-A", "Vanilla+B2-A", "B1+B2-A", "B1_contribution"),
    ("B1+B2-A+B3 - Vanilla+B2-A+B3", "Vanilla+B2-A+B3", "B1+B2-A+B3", "B1_contribution"),
    ("B1+B2-B+B3 - Vanilla+B2-B+B3", "Vanilla+B2-B+B3", "B1+B2-B+B3", "B1_contribution"),
    ("B1+B2-C+B3 - Vanilla+B2-C+B3", "Vanilla+B2-C+B3", "B1+B2-C+B3", "B1_contribution"),
    ("B1+B3 - B1", "B1", "B1+B3", "B3_contribution"),
    ("B1+B2-A+B3 - B1+B2-A", "B1+B2-A", "B1+B2-A+B3", "B3_contribution"),
    ("B1+B2-A+B3 - B1+B3", "B1+B3", "B1+B2-A+B3", "B2A_contribution"),
    ("B1+B3 - Vanilla+B2-A+B3", "Vanilla+B2-A+B3", "B1+B3", "B1_vs_B2A_tradeoff"),
)

ALL_ABLATION_CONTRASTS = (
    # B1 isolated
    ("B1_contribution", "B1 - Vanilla", "Vanilla", "B1"),
    ("B1_contribution", "B1+B2-A - Vanilla+B2-A", "Vanilla+B2-A", "B1+B2-A"),
    ("B1_contribution", "B1+B2-B - Vanilla+B2-B", "Vanilla+B2-B", "B1+B2-B"),
    ("B1_contribution", "B1+B2-C - Vanilla+B2-C", "Vanilla+B2-C", "B1+B2-C"),
    ("B1_contribution", "B1+B3 - Vanilla+B3", "Vanilla+B3", "B1+B3"),
    ("B1_contribution", "B1+B2-A+B3 - Vanilla+B2-A+B3", "Vanilla+B2-A+B3", "B1+B2-A+B3"),
    ("B1_contribution", "B1+B2-B+B3 - Vanilla+B2-B+B3", "Vanilla+B2-B+B3", "B1+B2-B+B3"),
    ("B1_contribution", "B1+B2-C+B3 - Vanilla+B2-C+B3", "Vanilla+B2-C+B3", "B1+B2-C+B3"),
    # B2-A, B2-B, B2-C
    ("B2A_contribution", "Vanilla+B2-A - Vanilla", "Vanilla", "Vanilla+B2-A"),
    ("B2A_contribution", "B1+B2-A - B1", "B1", "B1+B2-A"),
    ("B2A_contribution", "Vanilla+B2-A+B3 - Vanilla+B3", "Vanilla+B3", "Vanilla+B2-A+B3"),
    ("B2A_contribution", "B1+B2-A+B3 - B1+B3", "B1+B3", "B1+B2-A+B3"),
    ("B2B_contribution", "Vanilla+B2-B - Vanilla", "Vanilla", "Vanilla+B2-B"),
    ("B2B_contribution", "B1+B2-B - B1", "B1", "B1+B2-B"),
    ("B2B_contribution", "Vanilla+B2-B+B3 - Vanilla+B3", "Vanilla+B3", "Vanilla+B2-B+B3"),
    ("B2B_contribution", "B1+B2-B+B3 - B1+B3", "B1+B3", "B1+B2-B+B3"),
    ("B2C_contribution", "Vanilla+B2-C - Vanilla", "Vanilla", "Vanilla+B2-C"),
    ("B2C_contribution", "B1+B2-C - B1", "B1", "B1+B2-C"),
    ("B2C_contribution", "Vanilla+B2-C+B3 - Vanilla+B3", "Vanilla+B3", "Vanilla+B2-C+B3"),
    ("B2C_contribution", "B1+B2-C+B3 - B1+B3", "B1+B3", "B1+B2-C+B3"),
    # B3
    ("B3_contribution", "Vanilla+B3 - Vanilla", "Vanilla", "Vanilla+B3"),
    ("B3_contribution", "Vanilla+B2-A+B3 - Vanilla+B2-A", "Vanilla+B2-A", "Vanilla+B2-A+B3"),
    ("B3_contribution", "Vanilla+B2-B+B3 - Vanilla+B2-B", "Vanilla+B2-B", "Vanilla+B2-B+B3"),
    ("B3_contribution", "Vanilla+B2-C+B3 - Vanilla+B2-C", "Vanilla+B2-C", "Vanilla+B2-C+B3"),
    ("B3_contribution", "B1+B3 - B1", "B1", "B1+B3"),
    ("B3_contribution", "B1+B2-A+B3 - B1+B2-A", "B1+B2-A", "B1+B2-A+B3"),
    ("B3_contribution", "B1+B2-B+B3 - B1+B2-B", "B1+B2-B", "B1+B2-B+B3"),
    ("B3_contribution", "B1+B2-C+B3 - B1+B2-C", "B1+B2-C", "B1+B2-C+B3"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _student_stats(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    se = std / math.sqrt(len(arr))
    half = T_CRIT_95 * se
    return {
        "seed_42": float(arr[0]),
        "seed_123": float(arr[1]),
        "seed_456": float(arr[2]),
        "mean": mean,
        "std": std,
        "se": se,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "range": float(arr.max() - arr.min()),
        "student_ci95_low": mean - half,
        "student_ci95_high": mean + half,
        "k_seeds": K_SEEDS,
        "df": DF_SEEDS,
        "t_crit_95": T_CRIT_95,
    }


def _classify_stability(vals: list[float], tol: float = 0.0025) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    s_all_pos = bool((arr > tol).all())
    s_all_neg = bool((arr < -tol).all())
    has_pos = bool((arr > tol).any())
    has_neg = bool((arr < -tol).any())
    if s_all_pos:
        return "stable_positive"
    if s_all_neg:
        return "stable_negative"
    if has_pos and has_neg:
        return "contradictory_sign_flip"
    if float(np.abs(arr).max()) <= tol:
        return "near_zero_inconclusive"
    return "seed_sensitive_weak"


def _holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def compute_multiseed_summaries_and_ablations() -> dict:
    """Compute inter-seed summaries (mean/std/min/max/Student CI) and full multiseed ablations."""
    STAT_DIR.mkdir(parents=True, exist_ok=True)
    ABL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df_glob = pd.read_csv(MULTISEED_DIR / "summary_by_seed_global.csv")
    df_cat = pd.read_csv(MULTISEED_DIR / "summary_by_seed_category.csv")

    # 1. Method-level inter-seed summaries (global & per-category)
    glob_rows = []
    for scope in ("photometric_shifts", "all_conditions", "neutral_conditions"):
        for method in METHOD_ORDER_16:
            sub = df_glob[(df_glob["scope"] == scope) & (df_glob["method"] == method)].sort_values("seed")
            assert list(sub["seed"]) == list(SEEDS_ALL)
            row = {
                "scope": scope,
                "method": method,
                "memory_bank": sub["memory_bank"].iloc[0],
                "alignment": sub["alignment"].iloc[0],
                "uses_b3": bool(sub["uses_b3"].iloc[0]),
                "k_seeds": K_SEEDS,
                "df": DF_SEEDS,
                "t_crit_95": T_CRIT_95,
            }
            for mcol in METRICS_ALL:
                st = _student_stats(sub[mcol].tolist())
                for k in ("seed_42", "seed_123", "seed_456", "mean", "std", "min", "max", "student_ci95_low", "student_ci95_high"):
                    row[f"{mcol}_{k}"] = st[k]
            glob_rows.append(row)
    df_ms_glob = pd.DataFrame(glob_rows)
    atomic_write_csv(STAT_DIR / "multiseed_method_summary_global.csv", df_ms_glob)

    cat_rows = []
    for scope in ("photometric_shifts", "all_conditions", "neutral_conditions"):
        for cat in CATEGORIES:
            for method in METHOD_ORDER_16:
                sub = df_cat[(df_cat["scope"] == scope) & (df_cat["category"] == cat) & (df_cat["method"] == method)].sort_values("seed")
                assert list(sub["seed"]) == list(SEEDS_ALL)
                row = {
                    "scope": scope,
                    "category": cat,
                    "method": method,
                    "memory_bank": sub["memory_bank"].iloc[0],
                    "alignment": sub["alignment"].iloc[0],
                    "uses_b3": bool(sub["uses_b3"].iloc[0]),
                    "k_seeds": K_SEEDS,
                }
                for mcol in METRICS_ALL:
                    st = _student_stats(sub[mcol].tolist())
                    for k in ("seed_42", "seed_123", "seed_456", "mean", "std", "min", "max", "student_ci95_low", "student_ci95_high"):
                        row[f"{mcol}_{k}"] = st[k]
                cat_rows.append(row)
    df_ms_cat = pd.DataFrame(cat_rows)
    atomic_write_csv(STAT_DIR / "multiseed_method_summary_by_category.csv", df_ms_cat)

    # Helper to look up a (scope, level, seed, method) -> row
    def _lookup_table(scope: str, level: str) -> dict[tuple[int, str], dict]:
        if level == "global_macro":
            sub = df_glob[df_glob["scope"] == scope]
        else:
            sub = df_cat[(df_cat["scope"] == scope) & (df_cat["category"] == level)]
        return {(int(r["seed"]), r["method"]): r for _, r in sub.iterrows()}

    # 2. Full Multiseed Factorial Ablations (paired per seed)
    abl_rows = []
    for scope in ("photometric_shifts", "all_conditions", "neutral_conditions"):
        for level in ("global_macro", *CATEGORIES):
            lut = _lookup_table(scope, level)
            for block, label, m_base, m_cand in ALL_ABLATION_CONTRASTS:
                for mcol in ("fpr", "recall", "precision", "f1_score", "image_auroc", "aupro"):
                    diffs = [float(lut[(s, m_cand)][mcol]) - float(lut[(s, m_base)][mcol]) for s in SEEDS_ALL]
                    st = _student_stats(diffs)
                    abl_rows.append({
                        "scope": scope,
                        "category": level,
                        "ablation_block": block,
                        "contrast_label": label,
                        "baseline_method": m_base,
                        "candidate_method": m_cand,
                        "metric": mcol,
                        "diff_seed_42": st["seed_42"],
                        "diff_seed_123": st["seed_123"],
                        "diff_seed_456": st["seed_456"],
                        "mean_diff": st["mean"],
                        "std_diff": st["std"],
                        "min_diff": st["min"],
                        "max_diff": st["max"],
                        "student_ci95_low": st["student_ci95_low"],
                        "student_ci95_high": st["student_ci95_high"],
                        "student_ci95_excludes_zero": bool(st["student_ci95_low"] > 0 or st["student_ci95_high"] < 0),
                        "stability_class": _classify_stability(diffs),
                    })
    df_abl = pd.DataFrame(abl_rows)
    atomic_write_csv(ABL_DIR / "multiseed_factorial_ablations.csv", df_abl)

    # 3. Multiseed Factorial Interactions (DiD & 3-way DiDiD)
    interaction_defs = [
        ("B1_x_B3_no_B2", lambda lut, s, m: (lut[(s, "B1+B3")][m] - lut[(s, "B1")][m]) - (lut[(s, "Vanilla+B3")][m] - lut[(s, "Vanilla")][m])),
        ("B1_x_B3_with_B2A", lambda lut, s, m: (lut[(s, "B1+B2-A+B3")][m] - lut[(s, "B1+B2-A")][m]) - (lut[(s, "Vanilla+B2-A+B3")][m] - lut[(s, "Vanilla+B2-A")][m])),
        ("B1_x_B2A_no_B3", lambda lut, s, m: (lut[(s, "B1+B2-A")][m] - lut[(s, "B1")][m]) - (lut[(s, "Vanilla+B2-A")][m] - lut[(s, "Vanilla")][m])),
        ("B1_x_B2A_with_B3", lambda lut, s, m: (lut[(s, "B1+B2-A+B3")][m] - lut[(s, "B1+B3")][m]) - (lut[(s, "Vanilla+B2-A+B3")][m] - lut[(s, "Vanilla+B3")][m])),
        ("B1_x_B2B_with_B3", lambda lut, s, m: (lut[(s, "B1+B2-B+B3")][m] - lut[(s, "B1+B3")][m]) - (lut[(s, "Vanilla+B2-B+B3")][m] - lut[(s, "Vanilla+B3")][m])),
        ("B1_x_B2C_with_B3", lambda lut, s, m: (lut[(s, "B1+B2-C+B3")][m] - lut[(s, "B1+B3")][m]) - (lut[(s, "Vanilla+B2-C+B3")][m] - lut[(s, "Vanilla+B3")][m])),
        ("B2A_x_B3_with_B1", lambda lut, s, m: (lut[(s, "B1+B2-A+B3")][m] - lut[(s, "B1+B2-A")][m]) - (lut[(s, "B1+B3")][m] - lut[(s, "B1")][m])),
        ("B1_x_B2A_x_B3_3way", lambda lut, s, m: (
            ((lut[(s, "B1+B2-A+B3")][m] - lut[(s, "B1+B3")][m]) - (lut[(s, "Vanilla+B2-A+B3")][m] - lut[(s, "Vanilla+B3")][m]))
            - ((lut[(s, "B1+B2-A")][m] - lut[(s, "B1")][m]) - (lut[(s, "Vanilla+B2-A")][m] - lut[(s, "Vanilla")][m]))
        )),
    ]
    int_rows = []
    for scope in ("photometric_shifts", "all_conditions"):
        for level in ("global_macro", *CATEGORIES):
            lut = _lookup_table(scope, level)
            for iname, fn in interaction_defs:
                for mcol in ("fpr", "recall", "f1_score", "image_auroc"):
                    vals = [float(fn(lut, s, mcol)) for s in SEEDS_ALL]
                    st = _student_stats(vals)
                    int_rows.append({
                        "scope": scope,
                        "category": level,
                        "interaction": iname,
                        "metric": mcol,
                        "val_seed_42": st["seed_42"],
                        "val_seed_123": st["seed_123"],
                        "val_seed_456": st["seed_456"],
                        "mean": st["mean"],
                        "std": st["std"],
                        "min": st["min"],
                        "max": st["max"],
                        "student_ci95_low": st["student_ci95_low"],
                        "student_ci95_high": st["student_ci95_high"],
                        "stability_class": _classify_stability(vals),
                    })
    df_int = pd.DataFrame(int_rows)
    atomic_write_csv(ABL_DIR / "multiseed_factorial_interactions.csv", df_int)

    # 4. Paired image-clustered stratified bootstrap (B = 5,000) on 3-seed-averaged predictions
    df_boot = run_multiseed_clustered_bootstrap(n_reps=5000, seed=20261215)

    # 5. Figures (300 dpi)
    _plot_multiseed_overview(df_ms_glob, FIG_DIR / "fig_d01_multiseed_16_methods_mean_std.png")
    _plot_multiseed_by_category(df_ms_cat, FIG_DIR / "fig_d02_multiseed_by_category_stability.png")
    _plot_multiseed_ablation_forest(df_abl, df_boot, FIG_DIR / "fig_d03_multiseed_ablation_stability_forest.png")
    _plot_multiseed_interactions(df_int, FIG_DIR / "fig_d04_multiseed_interactions_3seeds.png")

    # Summary JSON
    summary = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "k_seeds": K_SEEDS,
        "df": DF_SEEDS,
        "t_crit_95": T_CRIT_95,
        "bootstrap_reps": 5000,
        "bootstrap_unit": "203 original test images (stratified by category x label, paired across all 3 seeds, 16 methods, and 20 perturbed conditions)",
        "uncertainty_distinction": {
            "inter_seed_student_ci": "Captures bank construction (coreset projection, greedy start, B1 augmentation assignment) and recalibration across K=3 seeds; wide (t=4.303) and must be interpreted cautiously.",
            "clustered_bootstrap_ci": "Captures test-set image sampling uncertainty at fixed thresholds on the 3-seed-averaged performance; does not measure calibration variance.",
            "external_validity_note": "Benchmark MVTec AD (3 categories) already consulted in Phase C; not an independent external validation.",
        },
        "files_written": [
            "statistical_validation/multiseed_method_summary_global.csv",
            "statistical_validation/multiseed_method_summary_by_category.csv",
            "statistical_validation/multiseed_bootstrap_paired_contrasts.csv",
            "ablations/multiseed_factorial_ablations.csv",
            "ablations/multiseed_factorial_interactions.csv",
            "global_summary/figures/fig_d01_multiseed_16_methods_mean_std.png",
            "global_summary/figures/fig_d02_multiseed_by_category_stability.png",
            "global_summary/figures/fig_d03_multiseed_ablation_stability_forest.png",
            "global_summary/figures/fig_d04_multiseed_interactions_3seeds.png",
        ],
    }
    atomic_write_json(STAT_DIR / "multiseed_statistical_summary.json", summary)
    print("[PhaseD-Stats] Completed multiseed summaries, ablations, B=5000 bootstrap & 4 figures.", flush=True)
    return summary


def run_multiseed_clustered_bootstrap(n_reps: int = 5000, seed: int = 20261215) -> pd.DataFrame:
    """Paired original-image clustered stratified bootstrap preserving exact pairing across seeds, methods & conditions."""
    t0 = perf_counter()
    pred = pd.read_csv(MULTISEED_DIR / "predictions_long_3seeds.csv")
    pert = pred[pred["neutral"] == False].copy()

    # Build fast array: per (category, label), index images and conditions
    # For each (category, method), store predictions array of shape (3_seeds, n_conds=20, n_imgs)
    rng = np.random.default_rng(seed)

    cat_data = {}
    for cat in CATEGORIES:
        sub_c = pert[pert["category"] == cat]
        imgs_meta = sub_c[["path", "label"]].drop_duplicates().sort_values("path").reset_index(drop=True)
        paths = imgs_meta["path"].tolist()
        labels = imgs_meta["label"].to_numpy(dtype=np.int64)
        conds = sorted(sub_c["condition_slug"].unique().tolist())
        path_idx = {p: i for i, p in enumerate(paths)}
        cond_idx = {c: i for i, c in enumerate(conds)}
        seed_idx = {s: i for i, s in enumerate(SEEDS_ALL)}

        n_c = len(conds)
        n_i = len(paths)
        norm_idx = np.where(labels == 0)[0]
        anom_idx = np.where(labels == 1)[0]

        method_preds = {}
        for m in METHOD_ORDER_16:
            arr = np.empty((3, n_c, n_i), dtype=np.uint8)
            sub_m = sub_c[sub_c["method"] == m]
            si = sub_m["seed"].map(seed_idx).to_numpy()
            ci = sub_m["condition_slug"].map(cond_idx).to_numpy()
            pi = sub_m["path"].map(path_idx).to_numpy()
            arr[si, ci, pi] = sub_m["prediction"].to_numpy(dtype=np.uint8)
            method_preds[m] = arr

        cat_data[cat] = {
            "norm_idx": norm_idx,
            "anom_idx": anom_idx,
            "n_norm": len(norm_idx),
            "n_anom": len(anom_idx),
            "method_preds": method_preds,
        }

    # Pre-draw stratified image indices for all B=5000 replicates (shared across all methods & seeds!)
    draws = {}
    for cat in CATEGORIES:
        d = cat_data[cat]
        draws[cat] = (
            rng.integers(0, d["n_norm"], size=(n_reps, d["n_norm"])),
            rng.integers(0, d["n_anom"], size=(n_reps, d["n_anom"])),
        )

    def _compute_boot_metrics_for_method(method: str) -> dict[str, dict[str, np.ndarray]]:
        # Returns per-level ('bottle','grid','toothbrush','global_macro') -> {'fpr','recall','f1_score'} arrays of shape (n_reps,)
        # Averaged over 3 seeds and 20 perturbed conditions (exact macro formula!)
        out = {}
        for cat in CATEGORIES:
            d = cat_data[cat]
            arr = d["method_preds"][method]  # (3, 20, n_imgs)
            norm_arr = arr[:, :, d["norm_idx"]]  # (3, 20, n_norm)
            anom_arr = arr[:, :, d["anom_idx"]]  # (3, 20, n_anom)
            dn, da = draws[cat]
            # Vectorized chunked bootstrap to keep RAM small
            fpr_b = np.empty(n_reps, dtype=np.float64)
            rec_b = np.empty(n_reps, dtype=np.float64)
            f1_b = np.empty(n_reps, dtype=np.float64)
            n_norm = float(d["n_norm"])
            n_anom = float(d["n_anom"])
            chunk = 250
            for s in range(0, n_reps, chunk):
                e = min(s + chunk, n_reps)
                # fp shape: (chunk, 3, 20)
                fp = norm_arr[:, :, dn[s:e]].sum(axis=-1).transpose(2, 0, 1).astype(np.float64)
                tp = anom_arr[:, :, da[s:e]].sum(axis=-1).transpose(2, 0, 1).astype(np.float64)
                fn = n_anom - tp
                fpr_c = fp / n_norm
                rec_c = tp / n_anom
                denom = 2.0 * tp + fp + fn
                f1_c = np.where(denom > 0, (2.0 * tp) / denom, 0.0)
                fpr_b[s:e] = fpr_c.mean(axis=(1, 2))
                rec_b[s:e] = rec_c.mean(axis=(1, 2))
                f1_b[s:e] = f1_c.mean(axis=(1, 2))
            out[cat] = {"fpr": fpr_b, "recall": rec_b, "f1_score": f1_b}
        out["global_macro"] = {
            m: (out["bottle"][m] + out["grid"][m] + out["toothbrush"][m]) / 3.0
            for m in ("fpr", "recall", "f1_score")
        }
        return out

    # Observed 3-seed means from summary CSVs
    df_glob = pd.read_csv(MULTISEED_DIR / "summary_by_seed_global.csv")
    df_cat = pd.read_csv(MULTISEED_DIR / "summary_by_seed_category.csv")
    obs_lut: dict[tuple[str, str, str], float] = {}
    for m in METHOD_ORDER_16:
        sg = df_glob[(df_glob["scope"] == "photometric_shifts") & (df_glob["method"] == m)]
        for col in ("fpr", "recall", "f1_score"):
            obs_lut[("global_macro", m, col)] = float(sg[col].mean())
        for cat in CATEGORIES:
            sc = df_cat[(df_cat["scope"] == "photometric_shifts") & (df_cat["category"] == cat) & (df_cat["method"] == m)]
            for col in ("fpr", "recall", "f1_score"):
                obs_lut[(cat, m, col)] = float(sc[col].mean())

    needed_methods = sorted({m for _, a, b, _ in PRIMARY_CONTRASTS for m in (a, b)})
    boot_cache = {m: _compute_boot_metrics_for_method(m) for m in needed_methods}

    rows = []
    for level in ("global_macro", *CATEGORIES):
        for col in ("fpr", "recall", "f1_score"):
            pvals = []
            tmp_rows = []
            for label, m_left, m_right, block in PRIMARY_CONTRASTS:
                obs_diff = obs_lut[(level, m_right, col)] - obs_lut[(level, m_left, col)]
                diffs = boot_cache[m_right][level][col] - boot_cache[m_left][level][col]
                ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
                p_pos = (1.0 + np.sum(diffs >= 0.0)) / (n_reps + 1.0)
                p_neg = (1.0 + np.sum(diffs <= 0.0)) / (n_reps + 1.0)
                pval = float(min(1.0, 2.0 * min(p_pos, p_neg)))
                pvals.append(pval)
                tmp_rows.append({
                    "scope": "photometric_shifts",
                    "category": level,
                    "ablation_block": block,
                    "contrast_label": label,
                    "left_method": m_left,
                    "right_method": m_right,
                    "metric": col,
                    "observed_3seed_mean_diff": obs_diff,
                    "boot_mean_diff": float(diffs.mean()),
                    "boot_se": float(diffs.std(ddof=1)),
                    "boot_ci95_low": float(ci_lo),
                    "boot_ci95_high": float(ci_hi),
                    "boot_ci95_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
                    "two_sided_boot_pvalue": pval,
                    "n_replicates": n_reps,
                })
            adj = _holm_bonferroni(np.asarray(pvals))
            for r, ap in zip(tmp_rows, adj):
                r["holm_adjusted_pvalue"] = float(ap)
                rows.append(r)

    df_boot = pd.DataFrame(rows)
    atomic_write_csv(STAT_DIR / "multiseed_bootstrap_paired_contrasts.csv", df_boot)
    print(f"[PhaseD-Boot] Completed B={n_reps} paired image-clustered 3-seed bootstrap in {perf_counter()-t0:.1f}s", flush=True)
    return df_boot


def _plot_multiseed_overview(df_ms_glob: pd.DataFrame, out_path: Path) -> None:
    sub = df_ms_glob[df_ms_glob["scope"] == "photometric_shifts"].copy()
    order_map = {m: i for i, m in enumerate(METHOD_ORDER_16)}
    sub["_o"] = sub["method"].map(order_map)
    sub = sub.sort_values("_o").reset_index(drop=True)

    fig, axes = plt.subplots(1, 4, figsize=(20, 6.5), dpi=300, sharey=True)
    y = np.arange(len(sub))
    specs = [
        ("fpr", "FPR (↓ mieux)", 0.05),
        ("recall", "Recall (↑ mieux)", None),
        ("f1_score", "F1-score (↑ mieux)", None),
        ("image_auroc", "Image AUROC (↑ mieux)", None),
    ]
    for ax, (mcol, title, vline) in zip(axes, specs):
        means = sub[f"{mcol}_mean"].to_numpy()
        stds = sub[f"{mcol}_std"].to_numpy()
        cols = ["#1b9e77" if b == "B1" else "#7570b3" for b in sub["memory_bank"]]
        ax.barh(y, means, xerr=stds, color=cols, alpha=0.72, capsize=3, ecolor="black")
        # Plot individual seeds 42, 123, 456
        for scol, mk, cdot in (("seed_42", "o", "#000000"), ("seed_123", "^", "#d95f02"), ("seed_456", "s", "#e7298a")):
            ax.scatter(sub[f"{mcol}_{scol}"].to_numpy(), y, s=18, marker=mk, color=cdot, zorder=5, label=scol if ax is axes[0] else None)
        if vline is not None:
            ax.axvline(vline, color="red", linestyle="--", linewidth=1.2, label="α = 0.05" if ax is axes[0] else None)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlim(0.0, 1.05)
        ax.grid(alpha=0.25, axis="x")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(sub["method"].tolist(), fontsize=9)
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Comparaison des 16 configurations sur 3 graines (42, 123, 456) — Moyenne ± Écart-type & points individuels (photometric_shifts, Global Macro)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_multiseed_by_category(df_ms_cat: pd.DataFrame, out_path: Path) -> None:
    key_m = ["Vanilla", "B1", "Vanilla+B3", "B1+B3", "Vanilla+B2-A+B3", "B1+B2-A+B3", "Vanilla+B2-C+B3", "B1+B2-C+B3"]
    sub = df_ms_cat[(df_ms_cat["scope"] == "photometric_shifts") & (df_ms_cat["method"].isin(key_m))].copy()
    fig, axes = plt.subplots(3, 3, figsize=(16.5, 11), dpi=300)
    for r, cat in enumerate(CATEGORIES):
        sc = sub[sub["category"] == cat].set_index("method").reindex(key_m)
        x = np.arange(len(key_m))
        for c, (mcol, lbl) in enumerate((("fpr", "FPR"), ("recall", "Recall"), ("f1_score", "F1-score"))):
            ax = axes[r, c]
            for s, mk, col in ((42, "o", "#1f77b4"), (123, "^", "#ff7f0e"), (456, "s", "#2ca02c")):
                ax.plot(x, sc[f"{mcol}_seed_{s}"].to_numpy(), marker=mk, linestyle="-", linewidth=1.2, alpha=0.85, label=f"seed {s}", color=col)
            if mcol == "fpr":
                ax.axhline(0.05, color="red", linestyle="--", linewidth=1.0)
            ax.set_title(f"{cat.capitalize()} — {lbl}", fontsize=10, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(key_m, rotation=32, ha="right", fontsize=7.5)
            ax.set_ylim(-0.02, 1.05)
            ax.grid(alpha=0.25)
            if r == 0 and c == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Stabilité inter-graines (42, 123, 456) par catégorie et configuration clé (photometric_shifts)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_multiseed_ablation_forest(df_abl: pd.DataFrame, df_boot: pd.DataFrame, out_path: Path) -> None:
    labels = [c[0] for c in PRIMARY_CONTRASTS]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), dpi=300, sharey=True)
    y = np.arange(len(labels))
    for ax, mcol, title in zip(axes, ("fpr", "recall", "f1_score"), ("Δ FPR (pp)", "Δ Recall (pp)", "Δ F1-score (pp)")):
        sa = df_abl[(df_abl["scope"] == "photometric_shifts") & (df_abl["category"] == "global_macro") & (df_abl["metric"] == mcol)].set_index("contrast_label")
        sb = df_boot[(df_boot["category"] == "global_macro") & (df_boot["metric"] == mcol)].set_index("contrast_label").reindex(labels)
        means = sb["observed_3seed_mean_diff"].to_numpy() * 100.0
        b_lo = (sb["observed_3seed_mean_diff"] - sb["boot_ci95_low"]).to_numpy() * 100.0
        b_hi = (sb["boot_ci95_high"] - sb["observed_3seed_mean_diff"]).to_numpy() * 100.0
        ax.errorbar(means, y, xerr=[b_lo, b_hi], fmt="o", color="#1f77b4", ecolor="#1f77b4", capsize=3.5, linewidth=1.8, label="IC 95 % Bootstrap test (B=5000)" if ax is axes[0] else None)
        # Overlay individual 3-seed diffs when present in df_abl
        for i, lbl in enumerate(labels):
            if lbl in sa.index:
                r = sa.loc[lbl]
                for s, mk, cdot in ((42, "o", "#000000"), (123, "^", "#d95f02"), (456, "s", "#e7298a")):
                    ax.scatter(r[f"diff_seed_{s}"] * 100.0, i + 0.18, s=22, marker=mk, color=cdot, zorder=6, label=f"seed {s}" if (ax is axes[0] and i == 0) else None)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.1)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Différence en points de pourcentage (pp)", fontsize=9)
        ax.grid(alpha=0.25, axis="x")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Forest plot multiseed (photometric_shifts, Global Macro) : IC 95 % Bootstrap test (seuils fixés) vs dispersion des 3 graines", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_multiseed_interactions(df_int: pd.DataFrame, out_path: Path) -> None:
    sub = df_int[(df_int["scope"] == "photometric_shifts") & (df_int["category"] == "global_macro")].copy()
    inter_names = sub["interaction"].drop_duplicates().tolist()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=300, sharey=True)
    y = np.arange(len(inter_names))
    for ax, mcol, title in zip(axes, ("fpr", "recall", "f1_score"), ("Interaction Δ FPR (pp)", "Interaction Δ Recall (pp)", "Interaction Δ F1 (pp)")):
        sm = sub[sub["metric"] == mcol].set_index("interaction").reindex(inter_names)
        means = sm["mean"].to_numpy() * 100.0
        stds = sm["std"].to_numpy() * 100.0
        ax.barh(y, means, xerr=stds, color="#4c72b0", alpha=0.75, capsize=3)
        for s, mk, cdot in ((42, "o", "#000000"), (123, "^", "#d95f02"), (456, "s", "#e7298a")):
            ax.scatter(sm[f"val_seed_{s}"].to_numpy() * 100.0, y, s=20, marker=mk, color=cdot, zorder=5, label=f"seed {s}" if ax is axes[0] else None)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.1)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.25, axis="x")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(inter_names, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8)
    fig.suptitle("Interactions factorielles (DiD & 3-way) sur 3 graines (photometric_shifts, Global Macro)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    compute_multiseed_summaries_and_ablations()
