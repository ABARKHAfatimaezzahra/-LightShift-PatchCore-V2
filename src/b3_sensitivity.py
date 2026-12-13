"""QR4 sample-size sensitivity, alpha sensitivity, and Toothbrush deep-dive analysis.

All analyses reuse the already-verified historical calibration scores
(``results/b3/`` and ``results/b2_b3/``) and paired test scores
(``results/b2_b3/<category>/test_evaluation/test_predictions.csv``), without
re-running ResNet18/kNN or modifying any historical thresholds or artifacts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.b3_calibration import conformal_order_rank, conformal_predict, conformal_threshold
from src.b3_statistics import beta_binomial_finite_test_summary, beta_conditional_fpr_summary, minimum_finite_sample_size
from src.config import ALPHA, ARTIFACTS_DIR, CATEGORIES, RESULTS_DIR


DEFAULT_SAMPLE_SIZE_BUDGETS = (0, 1, 5, 10, 19, 20, 25, 30, 40, 50)
CAHIER_QR4_BUDGETS = (0, 1, 5, 20, 50)
DEFAULT_SUBSAMPLE_SEEDS = (42, 101, 202, 303, 404, 505, 606, 707, 808, 909)
DEFAULT_ALPHA_GRID = (0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20)

AVAILABLE_TARGET_B3 = {"bottle": 50, "grid": 50, "toothbrush": 19}
AVAILABLE_TARGET_B2 = {"bottle": 20, "grid": 20, "toothbrush": 5}
EXPECTED_TEST_NORMAL = {"bottle": 20, "grid": 21, "toothbrush": 12}
EXPECTED_TEST_ANOMALY = {"bottle": 63, "grid": 57, "toothbrush": 30}

METHOD_SPECS = {
    "Vanilla+B3": {
        "baseline_method": "Vanilla",
        "variant": "vanilla",
        "score_col": "vanilla_score",
        "baseline_threshold_col": "vanilla_threshold",
        "historical_b3_threshold_col": "vanilla_b3_threshold",
        "uses_target_b2": False,
    },
    "Vanilla+B2-A+B3": {
        "baseline_method": "Vanilla+B2-A",
        "variant": "b2_a",
        "score_col": "b2_a_score",
        "baseline_threshold_col": "b2_a_threshold",
        "historical_b3_threshold_col": "b2_a_b3_threshold",
        "uses_target_b2": True,
    },
    "Vanilla+B2-B+B3": {
        "baseline_method": "Vanilla+B2-B",
        "variant": "b2_b",
        "score_col": "b2_b_score",
        "baseline_threshold_col": "b2_b_threshold",
        "historical_b3_threshold_col": "b2_b_b3_threshold",
        "uses_target_b2": False,
    },
    "Vanilla+B2-C+B3": {
        "baseline_method": "Vanilla+B2-C",
        "variant": "b2_c",
        "score_col": "b2_c_score",
        "baseline_threshold_col": "b2_c_threshold",
        "historical_b3_threshold_col": "b2_c_b3_threshold",
        "uses_target_b2": True,
    },
}

CONFORMAL_METHODS = tuple(METHOD_SPECS.keys())
METHOD_COLORS = {
    "Vanilla+B3": "#1f77b4",
    "Vanilla+B2-A+B3": "#2ca02c",
    "Vanilla+B2-B+B3": "#ff7f0e",
    "Vanilla+B2-C+B3": "#9467bd",
    "Vanilla": "#4d4d4d",
    "Vanilla+B2-A": "#98df8a",
    "Vanilla+B2-B": "#ffbb78",
    "Vanilla+B2-C": "#c5b0d5",
}


def _write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def binary_metrics_from_decisions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Fast, exact binary classification metrics matching src.metrics conventions."""
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(y_pred, dtype=np.int8)
    tp = int(np.sum((y == 1) & (p == 1)))
    tn = int(np.sum((y == 0) & (p == 0)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    neg = tn + fp
    pos = tp + fn
    prec_den = tp + fp
    f1_den = 2 * tp + fp + fn
    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "fpr": fp / neg if neg else np.nan,
        "fnr": fn / pos if pos else np.nan,
        "specificity": tn / neg if neg else np.nan,
        "recall": tp / pos if pos else np.nan,
        "precision": tp / prec_den if prec_den else 0.0,
        "f1_score": (2 * tp / f1_den) if f1_den else 0.0,
        "accuracy": (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) else np.nan,
    }


def load_saved_calibration_scores(category: str, method: str) -> pd.DataFrame:
    """Load individual target_b3 calibration scores for one category and conformal method."""
    category = str(category).lower()
    if category not in CATEGORIES:
        raise ValueError(f"Catégorie inconnue : {category}")
    if method not in METHOD_SPECS:
        raise ValueError(f"Méthode conforme inconnue : {method}")
    variant = METHOD_SPECS[method]["variant"]
    if variant == "vanilla":
        path = RESULTS_DIR / "b3" / category / "calibration_scores.csv"
    else:
        path = RESULTS_DIR / "b2_b3" / category / variant / "calibration_scores.csv"
    df = pd.read_csv(path, dtype={"path": "string", "image": "string"})
    # Verify exact expected volume and target_b3 provenance
    splits = pd.read_csv(ARTIFACTS_DIR / f"{category}_splits.csv")
    expected_paths = set(splits.loc[splits["split"] == "target_b3", "path"].astype(str))
    observed_paths = set(df["path"].astype(str))
    if observed_paths != expected_paths:
        raise ValueError(f"Scores de calibration désalignés avec target_b3 : {category}/{method}")
    if not np.isfinite(df["score"].to_numpy(float)).all():
        raise ValueError(f"Scores de calibration non finis : {category}/{method}")
    return df


def load_saved_calibration_times(category: str, method: str) -> pd.DataFrame:
    """Load historical target_b3 calibration scoring timings."""
    category = str(category).lower()
    variant = METHOD_SPECS[method]["variant"]
    if variant == "vanilla":
        path = RESULTS_DIR / "b3" / category / "calibration_time.csv"
    else:
        path = RESULTS_DIR / "b2_b3" / category / variant / "calibration_time.csv"
    return pd.read_csv(path)


def load_saved_test_predictions(category: str) -> pd.DataFrame:
    """Load historical paired 8-method test scores and labels for one category."""
    category = str(category).lower()
    if category not in CATEGORIES:
        raise ValueError(f"Catégorie inconnue : {category}")
    path = RESULTS_DIR / "b2_b3" / category / "test_evaluation" / "test_predictions.csv"
    df = pd.read_csv(path, dtype={"path": "string", "image": "string", "defect_type": "string"})
    # Verify no leakage with train splits
    splits = pd.read_csv(ARTIFACTS_DIR / f"{category}_splits.csv")
    train_paths = set(splits["path"].astype(str))
    if train_paths & set(df["path"].astype(str)):
        raise ValueError(f"Fuite détectée entre splits train et test_predictions : {category}")
    return df


def draw_paired_image_subsamples(
    image_paths: list[str],
    budgets: tuple[int, ...],
    seeds: tuple[int, ...] = DEFAULT_SUBSAMPLE_SEEDS,
) -> dict[tuple[int, int], list[str]]:
    """Draw deterministic, image-level subsamples preserving correspondence across conditions.

    For each seed, a permutation of sorted ``image_paths`` is drawn once; taking
    the first ``n`` paths ensures exact pairing across all 25 photometric
    conditions and all 4 scoring methods, plus monotonicity within a seed.
    Budgets > len(image_paths) are rejected.
    """
    unique_sorted = sorted(set(str(p) for p in image_paths))
    n_max = len(unique_sorted)
    result: dict[tuple[int, int], list[str]] = {}
    for n in budgets:
        if n < 0 or n > n_max:
            raise ValueError(f"Budget n={n} invalide (disponible : 0..{n_max}).")
        if n == 0:
            result[(0, int(seeds[0]))] = []
        elif n == n_max:
            result[(n_max, int(seeds[0]))] = list(unique_sorted)
        else:
            for seed in seeds:
                rng = np.random.default_rng(int(seed))
                perm = rng.permutation(n_max)
                result[(int(n), int(seed))] = [unique_sorted[i] for i in perm[:n]]
    return result


def evaluate_conformal_budget_explicit(
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
    y_true: np.ndarray,
    alpha: float = ALPHA,
) -> dict:
    """Evaluate split-conformal B3 for any budget n >= 0, handling n = 0 explicitly.

    Does NOT call a non-empty-requiring routine when n == 0; sets rank = 1 and
    threshold = +inf explicitly, consistent with src.b3_calibration.
    """
    scores_cal = np.asarray(cal_scores, dtype=np.float64)
    n = int(len(scores_cal))
    t0 = perf_counter()
    if n == 0:
        rank = conformal_order_rank(0, alpha)
        threshold = math.inf
        regime = "b3_insufficient_budget"
    else:
        rank = conformal_order_rank(n, alpha)
        threshold = conformal_threshold(scores_cal, alpha)
        regime = "b3_insufficient_budget" if math.isinf(threshold) else "b3_finite_conformal"
    threshold_ms = (perf_counter() - t0) * 1000.0

    preds = conformal_predict(test_scores, threshold).astype(np.int8)
    metrics = binary_metrics_from_decisions(y_true, preds)
    metrics.update({
        "n_b3_calibration": n,
        "rank_ascending_1based": int(rank),
        "threshold": float(threshold),
        "threshold_is_infinite": bool(math.isinf(threshold)),
        "regime": regime,
        "threshold_compute_ms": float(threshold_ms),
    })
    return metrics


def _plot_sample_size_figures(
    agg_cat: pd.DataFrame,
    baseline_cat: pd.DataFrame,
    fig_dir: Path,
) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    shifted = agg_cat[agg_cat["scope"] == "photometric_shifts"].copy()
    base_shifted = baseline_cat[baseline_cat["scope"] == "photometric_shifts"].copy()

    # 1-3: FPR, Recall, F1 vs n (3 subplots = 3 categories)
    metric_specs = [
        ("fpr", "FPR (conditions perturbées)", "fpr_vs_sample_size.png", ALPHA),
        ("recall", "Recall (conditions perturbées)", "recall_vs_sample_size.png", None),
        ("f1_score", "F1-score (conditions perturbées)", "f1_score_vs_sample_size.png", None),
    ]
    for col, ylabel, fname, hline in metric_specs:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
        for ax, cat in zip(axes, CATEGORIES):
            sub = shifted[shifted["category"] == cat]
            bsub = base_shifted[base_shifted["category"] == cat]
            for method in CONFORMAL_METHODS:
                m = sub[sub["method"] == method].sort_values("n_b3_calibration")
                c = METHOD_COLORS[method]
                x = m["n_b3_calibration"].to_numpy()
                y = m[f"{col}_mean"].to_numpy()
                s = m[f"{col}_std"].fillna(0.0).to_numpy()
                ax.plot(x, y, marker="o", ms=4.5, lw=1.9, color=c, label=method)
                ax.fill_between(x, np.clip(y - s, 0, 1), np.clip(y + s, 0, 1), color=c, alpha=0.14)
            # Vanilla baseline horizontal reference
            v_val = float(bsub.loc[bsub["method"] == "Vanilla", col].iloc[0])
            ax.axhline(v_val, color="#4d4d4d", ls=":", lw=1.5, label=f"Vanilla sans B3 ({v_val:.3f})")
            b2a_val = float(bsub.loc[bsub["method"] == "Vanilla+B2-A", col].iloc[0])
            ax.axhline(b2a_val, color="#2ca02c", ls=":", lw=1.2, alpha=0.75, label=f"B2-A sans B3 ({b2a_val:.3f})")
            if hline is not None:
                ax.axhline(hline, color="crimson", ls="--", lw=1.4, label="α = 0,05")
            ax.axvline(19, color="black", ls="-.", lw=1.1, alpha=0.75, label="n_min = 19 (seuil fini)")
            ax.axvspan(-0.5, 18.5, color="lightgray", alpha=0.22)
            ax.set_title(f"{cat.title()} (max target_b3 = {AVAILABLE_TARGET_B3[cat]})")
            ax.set_xlabel("Budget calibration B3 (n images normales)")
            ax.grid(alpha=0.25)
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(fontsize=7.3, loc="best", frameon=True)
        fig.suptitle(f"QR4 — {ylabel} selon la taille de calibration B3 (zone grisée : seuil +∞, n < 19)", fontsize=12)
        fig.tight_layout()
        p = fig_dir / fname
        fig.savefig(p, dpi=300)
        plt.close(fig)
        generated.append(p.name)

    # 4: Threshold vs n (finite regime n >= 19, with explicit annotation of n < 19 = +inf)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for ax, cat in zip(axes, CATEGORIES):
        sub = shifted[(shifted["category"] == cat) & (shifted["n_b3_calibration"] >= 19)]
        bsub = base_shifted[base_shifted["category"] == cat]
        for method in CONFORMAL_METHODS:
            m = sub[sub["method"] == method].sort_values("n_b3_calibration")
            c = METHOD_COLORS[method]
            x = m["n_b3_calibration"].to_numpy()
            y = m["threshold_finite_mean"].to_numpy()
            s = m["threshold_finite_std"].fillna(0.0).to_numpy()
            ax.plot(x, y, marker="D", ms=4.5, lw=1.9, color=c, label=method)
            if len(x) > 1:
                ax.fill_between(x, y - s, y + s, color=c, alpha=0.14)
        v_thr = float(bsub.loc[bsub["method"] == "Vanilla", "threshold"].iloc[0])
        ax.axhline(v_thr, color="#4d4d4d", ls=":", lw=1.5, label=f"Seuil source Vanilla ({v_thr:.2f})")
        ax.set_title(f"{cat.title()} (n < 19 : seuil = +∞)")
        ax.set_xlabel("Budget calibration B3 (n ≥ 19)")
        ax.set_ylabel("Seuil conforme moyen (20 perturbations)")
        ax.grid(alpha=0.25)
        if cat == "toothbrush":
            ax.set_xlim(18, 20)
            ax.set_xticks([19])
        ax.legend(fontsize=7.5, loc="best")
    fig.suptitle("QR4 — Évolution du seuil conforme fini selon n (pour n ∈ {0,1,5,10}, seuil = +∞)", fontsize=12)
    fig.tight_layout()
    p = fig_dir / "threshold_vs_sample_size.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # 5: Calibration cost vs n (estimated scoring time per condition & total 25 conditions)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), sharey=True)
    for ax, cat in zip(axes, CATEGORIES):
        sub = agg_cat[(agg_cat["scope"] == "all_conditions") & (agg_cat["category"] == cat)]
        for method in ("Vanilla+B3", "Vanilla+B2-A+B3"):
            m = sub[sub["method"] == method].sort_values("n_b3_calibration")
            lbl = "Vanilla+B3 (scoring seul)" if method == "Vanilla+B3" else "B2-A/B/C+B3 (scoring partagé, hors fit B2)"
            col = METHOD_COLORS[method]
            ax.plot(
                m["n_b3_calibration"], m["est_total_25cond_scoring_s_mean"],
                marker="o", ms=4.5, lw=2.0, color=col, label=lbl
            )
        ax.axvline(19, color="black", ls="-.", lw=1.1, alpha=0.75, label="n_min = 19")
        ax.set_title(f"{cat.title()}")
        ax.set_xlabel("Budget calibration B3 (n images)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Coût estimé de scoring CPU (s, 25 conditions)")
    axes[-1].legend(fontsize=7.8, loc="upper left")
    fig.suptitle("QR4 / QR5 — Coût de calibration (scoring CPU proportionnel à n ; calcul du quantile < 0,1 ms)", fontsize=11.5)
    fig.tight_layout()
    p = fig_dir / "calibration_cost_vs_sample_size.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # 6: Explicit total target budget comparison (B2 budget vs B3 budget vs total budget)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
    for ax, cat in zip(axes, CATEGORIES):
        sub = shifted[(shifted["category"] == cat) & (shifted["n_b3_calibration"] >= 19)]
        for method in CONFORMAL_METHODS:
            m = sub[sub["method"] == method].sort_values("n_total_target")
            b2_n = int(m["n_b2_target"].iloc[0])
            c = METHOD_COLORS[method]
            ax.plot(
                m["n_total_target"], m["f1_score_mean"],
                marker="o", ms=5, lw=2.0, color=c,
                label=f"{method} (B2={b2_n}, total={b2_n}+n)"
            )
            ax.fill_between(
                m["n_total_target"],
                np.clip(m["f1_score_mean"] - m["f1_score_std"].fillna(0), 0, 1),
                np.clip(m["f1_score_mean"] + m["f1_score_std"].fillna(0), 0, 1),
                color=c, alpha=0.14
            )
        ax.set_title(f"{cat.title()}")
        ax.set_xlabel("Budget total d'images normales cibles (n_B2 + n_B3)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.2, loc="best")
    axes[0].set_ylabel("F1-score macro (20 perturbations)")
    fig.suptitle("QR4 — F1-score en fonction du budget cible TOTAL (distinction explicite B2 vs B3 ; comparaisons hors budget égal)", fontsize=11.5)
    fig.tight_layout()
    p = fig_dir / "b2_b3_budget_comparison.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    return generated


def run_sample_size_study(
    output_dir: Path | None = None,
    budgets: tuple[int, ...] = DEFAULT_SAMPLE_SIZE_BUDGETS,
    seeds: tuple[int, ...] = DEFAULT_SUBSAMPLE_SEEDS,
    alpha: float = ALPHA,
) -> dict:
    """Execute QR4 study: influence of B3 calibration sample size n."""
    out = Path(output_dir or (RESULTS_DIR / "b3_extended" / "sample_size"))
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"

    detailed_rows = []
    baseline_rows = []

    for cat in CATEGORIES:
        n_max = AVAILABLE_TARGET_B3[cat]
        cat_budgets = tuple(int(b) for b in budgets if int(b) <= n_max)
        test_df = load_saved_test_predictions(cat)

        # Prepare test lookup per condition for fast vectorized evaluation
        cond_test = {}
        for (trans, factor), grp in test_df.groupby(["transformation", "factor"], sort=True):
            cond_test[(str(trans), float(factor))] = {
                "neutral": bool(grp["neutral"].iloc[0]),
                "severity_order": int(grp["severity_order"].iloc[0]),
                "y": grp["label"].to_numpy(np.int8),
                "scores": {m: grp[spec["score_col"]].to_numpy(np.float64) for m, spec in METHOD_SPECS.items()},
                "baseline_thresholds": {
                    m: float(grp[spec["baseline_threshold_col"]].iloc[0])
                    for m, spec in METHOD_SPECS.items()
                },
            }

        # Baseline (no B3) reference rows
        for (trans, factor), cdata in cond_test.items():
            for method, spec in METHOD_SPECS.items():
                b_method = spec["baseline_method"]
                b_thr = cdata["baseline_thresholds"][method]
                b_pred = conformal_predict(cdata["scores"][method], b_thr).astype(np.int8)
                bm = binary_metrics_from_decisions(cdata["y"], b_pred)
                n_b2 = AVAILABLE_TARGET_B2[cat] if spec["uses_target_b2"] else 0
                baseline_rows.append({
                    "category": cat,
                    "method": b_method,
                    "paired_conformal_method": method,
                    "transformation": trans,
                    "factor": factor,
                    "neutral": cdata["neutral"],
                    "severity_order": cdata["severity_order"],
                    "regime": "baseline_no_b3",
                    "n_b2_target": n_b2,
                    "n_b3_calibration": 0,
                    "n_total_target": n_b2,
                    "threshold": b_thr,
                    "threshold_is_infinite": False,
                    **bm,
                })

        # Load calibration scores & timings for all 4 methods, share exact paired image subsamples!
        cal_by_method = {m: load_saved_calibration_scores(cat, m) for m in CONFORMAL_METHODS}
        time_by_method = {m: load_saved_calibration_times(cat, m) for m in CONFORMAL_METHODS}
        ref_paths = sorted(cal_by_method["Vanilla+B3"]["path"].astype(str).unique().tolist())
        subsamples = draw_paired_image_subsamples(ref_paths, cat_budgets, seeds)

        # Pre-index calibration scores as (method, trans, factor) -> dict(path -> score)
        cal_lookup = {}
        time_lookup = {}
        for m in CONFORMAL_METHODS:
            for (trans, factor), grp in cal_by_method[m].groupby(["transformation", "factor"]):
                cal_lookup[(m, str(trans), float(factor))] = dict(
                    zip(grp["path"].astype(str), grp["score"].to_numpy(np.float64))
                )
            for row in time_by_method[m].itertuples():
                time_lookup[(m, str(row.transformation), float(row.factor))] = float(row.elapsed_seconds)

        for (n_val, seed), selected_paths in subsamples.items():
            is_stochastic = 0 < n_val < n_max
            for method, spec in METHOD_SPECS.items():
                n_b2 = AVAILABLE_TARGET_B2[cat] if spec["uses_target_b2"] else 0
                for (trans, factor), cdata in cond_test.items():
                    score_map = cal_lookup[(method, trans, factor)]
                    cal_arr = np.array([score_map[p] for p in selected_paths], dtype=np.float64)
                    res = evaluate_conformal_budget_explicit(
                        cal_arr, cdata["scores"][method], cdata["y"], alpha=alpha
                    )
                    full_time = time_lookup[(method, trans, factor)]
                    est_scoring_s = (full_time / float(n_max)) * float(n_val)
                    detailed_rows.append({
                        "category": cat,
                        "method": method,
                        "transformation": trans,
                        "factor": factor,
                        "neutral": cdata["neutral"],
                        "severity_order": cdata["severity_order"],
                        "alpha": float(alpha),
                        "n_b2_target": int(n_b2),
                        "n_b3_calibration": int(n_val),
                        "n_total_target": int(n_b2 + n_val),
                        "n_max_available": int(n_max),
                        "seed": int(seed),
                        "is_stochastic_subsample": bool(is_stochastic),
                        "estimated_calibration_scoring_seconds": float(est_scoring_s),
                        "calibration_time_scope": (
                            "proportional_from_measured_vanilla_target_b3_scoring"
                            if method == "Vanilla+B3"
                            else "proportional_from_shared_b2_target_b3_scoring_excludes_b2_fit"
                        ),
                        **res,
                    })

    detailed_df = pd.DataFrame(detailed_rows)
    baseline_df = pd.DataFrame(baseline_rows)
    detailed_df.to_csv(out / "sample_size_detailed.csv", index=False)
    baseline_df.to_csv(out / "baseline_reference_by_condition.csv", index=False)

    # Aggregate: first macro across conditions per (category, method, scope, n, seed),
    # then mean/std/min/max/IQR across seeds!
    seed_level_rows = []
    for scope, mask in [
        ("photometric_shifts", ~detailed_df["neutral"]),
        ("neutral_conditions", detailed_df["neutral"]),
        ("all_conditions", np.ones(len(detailed_df), dtype=bool)),
    ]:
        sub = detailed_df.loc[mask]
        grp_cols = [
            "category", "method", "n_b2_target", "n_b3_calibration",
            "n_total_target", "seed", "regime", "threshold_is_infinite",
            "rank_ascending_1based",
        ]
        for keys, g in sub.groupby(grp_cols, sort=True):
            cat, method, n_b2, n_b3, n_tot, seed, regime, is_inf, rank = keys
            fin_thr = g.loc[~g["threshold_is_infinite"], "threshold"]
            seed_level_rows.append({
                "scope": scope,
                "category": cat,
                "method": method,
                "n_b2_target": int(n_b2),
                "n_b3_calibration": int(n_b3),
                "n_total_target": int(n_tot),
                "seed": int(seed),
                "regime": regime,
                "threshold_is_infinite": bool(is_inf),
                "rank_ascending_1based": int(rank),
                "n_conditions": int(len(g)),
                "fpr": float(g["fpr"].mean()),
                "recall": float(g["recall"].mean()),
                "precision": float(g["precision"].mean()),
                "f1_score": float(g["f1_score"].mean()),
                "threshold_finite": float(fin_thr.mean()) if len(fin_thr) else np.nan,
                "est_scoring_s_sum": float(g["estimated_calibration_scoring_seconds"].sum()),
                "threshold_compute_ms_sum": float(g["threshold_compute_ms"].sum()),
                "total_FP": int(g["FP"].sum()),
                "total_FN": int(g["FN"].sum()),
                "total_TP": int(g["TP"].sum()),
                "total_TN": int(g["TN"].sum()),
            })
    seed_level_df = pd.DataFrame(seed_level_rows)
    seed_level_df.to_csv(out / "sample_size_by_seed.csv", index=False)

    # Category-level aggregated summary across seeds
    agg_rows = []
    agg_keys = [
        "scope", "category", "method", "n_b2_target", "n_b3_calibration",
        "n_total_target", "regime", "threshold_is_infinite", "rank_ascending_1based",
    ]
    for keys, g in seed_level_df.groupby(agg_keys, sort=True):
        scope, cat, method, n_b2, n_b3, n_tot, regime, is_inf, rank = keys
        row = {
            "scope": scope,
            "category": cat,
            "method": method,
            "n_b2_target": int(n_b2),
            "n_b3_calibration": int(n_b3),
            "n_total_target": int(n_tot),
            "regime": regime,
            "threshold_is_infinite": bool(is_inf),
            "rank_ascending_1based": int(rank),
            "n_seeds": int(g["seed"].nunique()),
            "est_total_25cond_scoring_s_mean": float(g["est_scoring_s_sum"].mean()),
            "threshold_compute_ms_sum_mean": float(g["threshold_compute_ms_sum"].mean()),
        }
        for mcol in ("fpr", "recall", "precision", "f1_score", "threshold_finite"):
            vals = g[mcol].dropna().to_numpy(float)
            if len(vals) == 0:
                row[f"{mcol}_mean"] = np.nan
                row[f"{mcol}_std"] = np.nan
                row[f"{mcol}_min"] = np.nan
                row[f"{mcol}_max"] = np.nan
                row[f"{mcol}_q25"] = np.nan
                row[f"{mcol}_q75"] = np.nan
            else:
                row[f"{mcol}_mean"] = float(np.mean(vals))
                row[f"{mcol}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                row[f"{mcol}_min"] = float(np.min(vals))
                row[f"{mcol}_max"] = float(np.max(vals))
                row[f"{mcol}_q25"] = float(np.quantile(vals, 0.25))
                row[f"{mcol}_q75"] = float(np.quantile(vals, 0.75))
        agg_rows.append(row)
    agg_cat_df = pd.DataFrame(agg_rows)
    agg_cat_df.to_csv(out / "sample_size_aggregated_by_category.csv", index=False)

    # Baseline summary per category & scope
    base_agg_rows = []
    for scope, mask in [
        ("photometric_shifts", ~baseline_df["neutral"]),
        ("neutral_conditions", baseline_df["neutral"]),
        ("all_conditions", np.ones(len(baseline_df), dtype=bool)),
    ]:
        sub = baseline_df.loc[mask]
        for (cat, method), g in sub.groupby(["category", "method"], sort=True):
            base_agg_rows.append({
                "scope": scope,
                "category": cat,
                "method": method,
                "n_b2_target": int(g["n_b2_target"].iloc[0]),
                "n_b3_calibration": 0,
                "n_total_target": int(g["n_total_target"].iloc[0]),
                "threshold": float(g["threshold"].mean()),
                "fpr": float(g["fpr"].mean()),
                "recall": float(g["recall"].mean()),
                "precision": float(g["precision"].mean()),
                "f1_score": float(g["f1_score"].mean()),
            })
    baseline_agg_df = pd.DataFrame(base_agg_rows)
    baseline_agg_df.to_csv(out / "baseline_reference_summary.csv", index=False)

    # Global macro summary ONLY over valid category sets (all 3 for n <= 19; Bottle+Grid for n >= 20)
    global_rows = []
    for scope in ("photometric_shifts", "neutral_conditions", "all_conditions"):
        sub = agg_cat_df[agg_cat_df["scope"] == scope]
        for (method, n_b3), g in sub.groupby(["method", "n_b3_calibration"], sort=True):
            cats_present = sorted(g["category"].unique().tolist())
            global_rows.append({
                "scope": scope,
                "method": method,
                "n_b3_calibration": int(n_b3),
                "categories_included": ",".join(cats_present),
                "n_categories": len(cats_present),
                "regime": str(g["regime"].iloc[0]),
                "threshold_is_infinite": bool(g["threshold_is_infinite"].iloc[0]),
                "rank_ascending_1based": int(g["rank_ascending_1based"].iloc[0]),
                "fpr_macro_mean": float(g["fpr_mean"].mean()),
                "fpr_seed_std_mean": float(g["fpr_std"].mean()),
                "recall_macro_mean": float(g["recall_mean"].mean()),
                "recall_seed_std_mean": float(g["recall_std"].mean()),
                "precision_macro_mean": float(g["precision_mean"].mean()),
                "f1_macro_mean": float(g["f1_score_mean"].mean()),
                "f1_seed_std_mean": float(g["f1_score_std"].mean()),
            })
    global_df = pd.DataFrame(global_rows)
    global_df.to_csv(out / "sample_size_aggregated_global.csv", index=False)

    figures = _plot_sample_size_figures(agg_cat_df, baseline_agg_df, fig_dir)

    config = {
        "study": "sample_size_qr4",
        "status": "completed",
        "data_provenance": "reused_historical_target_b3_calibration_scores_and_paired_test_scores",
        "exploratory_note": (
            "Évaluation rétrospective de sensibilité à n sur les scores test historiques figés ; "
            "aucun paramètre ni budget n'est sélectionné depuis le test."
        ),
        "alpha": float(alpha),
        "min_n_finite_threshold_at_alpha": minimum_finite_sample_size(alpha),
        "why_19_is_minimum_at_alpha_005": (
            "Pour α = 0,05, k = ceil((n+1)(1-0,05)) = ceil(0,95*(n+1)). "
            "Pour n <= 18, 0,95*(n+1) > n - 0,05 donc k = n + 1 > n, donnant un seuil +∞. "
            "À n = 19, 0,95 * 20 = 19,0 exactement, donc k = 19 <= 19 : c'est la plus petite taille "
            "offrant un seuil fini (le maximum de l'échantillon)."
        ),
        "cahier_qr4_budgets": list(CAHIER_QR4_BUDGETS),
        "proposed_budgets": [int(b) for b in budgets],
        "cahier_qr4_compliance": all(b in budgets for b in CAHIER_QR4_BUDGETS),
        "available_target_b3_by_category": AVAILABLE_TARGET_B3,
        "available_target_b2_by_category": AVAILABLE_TARGET_B2,
        "seeds_for_stochastic_subsamples": [int(s) for s in seeds],
        "n_seeds": len(seeds),
        "subsampling_unit": "original_target_b3_image_paired_across_25_conditions_and_4_methods",
        "regimes_distinguished": ["baseline_no_b3", "b3_insufficient_budget", "b3_finite_conformal"],
        "budget_separation_note": (
            "Pour B2-A+B3 et B2-C+B3, target_b2 (20/20/5) est fixé séparément de target_b3 (n) ; "
            "le budget total vaut n_B2 + n_B3. Les méthodes ne sont pas comparées à budget cible égal."
        ),
        "limitations": [
            "Toothbrush est plafonné à n = 19 (taille maximale disponible dans target_b3) ; l'agrégation globale pour n >= 20 ne couvre que Bottle et Grid.",
            "Le coût de calibration est estimé linéairement à partir des durées de scoring CPU mesurées sur target_b3 complet ; le temps de fit B2 n'est pas isolé dans l'historique.",
            "Les scores B2-A et B2-C conservent des statistiques target_b2 fixes (n_B2 = 20/20/5) pendant que seul n_B3 varie.",
        ],
        "outputs": {
            "detailed_csv": "sample_size_detailed.csv",
            "seed_level_csv": "sample_size_by_seed.csv",
            "aggregated_by_category_csv": "sample_size_aggregated_by_category.csv",
            "aggregated_global_csv": "sample_size_aggregated_global.csv",
            "baseline_reference_csv": "baseline_reference_summary.csv",
            "figures": [f"figures/{f}" for f in figures],
        },
    }
    _write_json(out / "config.json", config)
    return {
        "output_dir": out,
        "detailed": detailed_df,
        "aggregated_by_category": agg_cat_df,
        "aggregated_global": global_df,
        "baseline_summary": baseline_agg_df,
        "config": config,
    }


def _plot_alpha_figures(agg_cat: pd.DataFrame, fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    shifted = agg_cat[agg_cat["scope"] == "photometric_shifts"].copy()

    # 1-3: Alpha vs FPR, Recall, F1
    for col, ylabel, fname, diag in [
        ("fpr", "FPR macro (20 perturbations)", "alpha_vs_fpr.png", True),
        ("recall", "Recall macro (20 perturbations)", "alpha_vs_recall.png", False),
        ("f1_score", "F1-score macro (20 perturbations)", "alpha_vs_f1.png", False),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
        for ax, cat in zip(axes, CATEGORIES):
            sub = shifted[shifted["category"] == cat]
            for method in CONFORMAL_METHODS:
                m = sub[sub["method"] == method].sort_values("alpha")
                ax.plot(
                    m["alpha"], m[col], marker="o", ms=5, lw=1.9,
                    color=METHOD_COLORS[method], label=method
                )
            if diag:
                xs = np.array(DEFAULT_ALPHA_GRID)
                ax.plot(xs, xs, color="black", ls="--", lw=1.3, label="Diagonale FPR = α")
            ax.axvline(ALPHA, color="crimson", ls=":", lw=1.5, label="α = 0,05 (principal)")
            ax.set_title(f"{cat.title()} (n = {AVAILABLE_TARGET_B3[cat]})")
            ax.set_xlabel("Niveau cible α (exploratoire)")
            ax.grid(alpha=0.25)
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(fontsize=7.6, loc="best")
        fig.suptitle(f"Analyse exploratoire de sensibilité à α — {ylabel} (α = 0,05 conservé comme référence)", fontsize=11.8)
        fig.tight_layout()
        p = fig_dir / fname
        fig.savefig(p, dpi=300)
        plt.close(fig)
        generated.append(p.name)

    # 4: Alpha vs Threshold (finite points only, annotated where threshold=+inf)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for ax, cat in zip(axes, CATEGORIES):
        sub = shifted[(shifted["category"] == cat) & (~shifted["threshold_is_infinite"])]
        inf_alphas = sorted(
            shifted.loc[(shifted["category"] == cat) & (shifted["threshold_is_infinite"]), "alpha"].unique()
        )
        for method in CONFORMAL_METHODS:
            m = sub[sub["method"] == method].sort_values("alpha")
            ax.plot(
                m["alpha"], m["threshold_finite"], marker="D", ms=5, lw=1.9,
                color=METHOD_COLORS[method], label=method
            )
        ax.axvline(ALPHA, color="crimson", ls=":", lw=1.5, label="α = 0,05 (principal)")
        inf_txt = ", ".join(f"{a:g}" for a in inf_alphas) if inf_alphas else "aucun"
        ax.set_title(f"{cat.title()} (seuil +∞ pour α ∈ {{{inf_txt}}})")
        ax.set_xlabel("Niveau cible α")
        ax.set_ylabel("Seuil conforme moyen (fini)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.6, loc="best")
    fig.suptitle("Analyse exploratoire — Évolution du seuil conforme selon α (conditions perturbées)", fontsize=12)
    fig.tight_layout()
    p = fig_dir / "alpha_vs_threshold.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # 5: FPR vs Recall Pareto trade-off parameterized by alpha
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), sharey=True)
    for ax, cat in zip(axes, CATEGORIES):
        sub = shifted[shifted["category"] == cat]
        for method in CONFORMAL_METHODS:
            m = sub[sub["method"] == method].sort_values("alpha")
            col = METHOD_COLORS[method]
            ax.plot(m["fpr"], m["recall"], marker="o", ms=5, lw=1.8, color=col, label=method)
            # Highlight alpha = 0.05 with a star
            m05 = m[np.isclose(m["alpha"], ALPHA)]
            if not m05.empty:
                ax.scatter(
                    m05["fpr"], m05["recall"], marker="*", s=160, color=col,
                    edgecolors="black", linewidths=0.8, zorder=6
                )
        ax.axvline(ALPHA, color="crimson", ls="--", lw=1.3, label="FPR = 0,05")
        ax.scatter([], [], marker="*", s=120, color="white", edgecolors="black", label="Configuration principale α = 0,05")
        ax.set_title(f"{cat.title()}")
        ax.set_xlabel("FPR macro (20 perturbations)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Recall macro (20 perturbations)")
    axes[-1].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Compromis FPR vs Recall paramétré par α ∈ [0,01 ; 0,20] (exploratoire)", fontsize=12)
    fig.tight_layout()
    p = fig_dir / "fpr_vs_recall.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    return generated


def run_alpha_sensitivity_study(
    output_dir: Path | None = None,
    alphas: tuple[float, ...] = DEFAULT_ALPHA_GRID,
) -> dict:
    """Run exploratory sensitivity analysis across alpha levels on historical scores."""
    out = Path(output_dir or (RESULTS_DIR / "b3_extended" / "alpha_sensitivity"))
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"

    detailed_rows = []
    for cat in CATEGORIES:
        test_df = load_saved_test_predictions(cat)
        cond_test = {
            (str(trans), float(factor)): {
                "neutral": bool(grp["neutral"].iloc[0]),
                "severity_order": int(grp["severity_order"].iloc[0]),
                "y": grp["label"].to_numpy(np.int8),
                "scores": {m: grp[spec["score_col"]].to_numpy(np.float64) for m, spec in METHOD_SPECS.items()},
            }
            for (trans, factor), grp in test_df.groupby(["transformation", "factor"], sort=True)
        }
        for method in CONFORMAL_METHODS:
            cal_df = load_saved_calibration_scores(cat, method)
            cal_groups = {
                (str(trans), float(factor)): grp["score"].to_numpy(np.float64)
                for (trans, factor), grp in cal_df.groupby(["transformation", "factor"], sort=True)
            }
            for alpha in alphas:
                for (trans, factor), cdata in cond_test.items():
                    res = evaluate_conformal_budget_explicit(
                        cal_groups[(trans, factor)], cdata["scores"][method], cdata["y"], alpha=alpha
                    )
                    detailed_rows.append({
                        "study_type": "exploratory_post_hoc_sensitivity_on_historical_test_scores",
                        "is_primary_config": bool(math.isclose(float(alpha), ALPHA, abs_tol=1e-12)),
                        "category": cat,
                        "method": method,
                        "transformation": trans,
                        "factor": factor,
                        "neutral": cdata["neutral"],
                        "severity_order": cdata["severity_order"],
                        "alpha": float(alpha),
                        **res,
                    })

    detailed_df = pd.DataFrame(detailed_rows)
    detailed_df.to_csv(out / "alpha_sensitivity_detailed.csv", index=False)

    # Category-level aggregation
    agg_cat_rows = []
    for scope, mask in [
        ("photometric_shifts", ~detailed_df["neutral"]),
        ("neutral_conditions", detailed_df["neutral"]),
        ("all_conditions", np.ones(len(detailed_df), dtype=bool)),
    ]:
        sub = detailed_df.loc[mask]
        for (cat, method, alpha), g in sub.groupby(["category", "method", "alpha"], sort=True):
            fin_thr = g.loc[~g["threshold_is_infinite"], "threshold"]
            agg_cat_rows.append({
                "scope": scope,
                "category": cat,
                "method": method,
                "alpha": float(alpha),
                "is_primary_config": bool(math.isclose(float(alpha), ALPHA, abs_tol=1e-12)),
                "n_b3_calibration": int(g["n_b3_calibration"].iloc[0]),
                "rank_ascending_1based": int(g["rank_ascending_1based"].iloc[0]),
                "threshold_is_infinite": bool(g["threshold_is_infinite"].all()),
                "threshold_finite": float(fin_thr.mean()) if len(fin_thr) else np.nan,
                "fpr": float(g["fpr"].mean()),
                "recall": float(g["recall"].mean()),
                "precision": float(g["precision"].mean()),
                "f1_score": float(g["f1_score"].mean()),
                "total_FP": int(g["FP"].sum()),
                "total_FN": int(g["FN"].sum()),
                "total_TP": int(g["TP"].sum()),
                "total_TN": int(g["TN"].sum()),
                "conditions_fpr_gt_alpha": int((g["fpr"] > float(alpha) + 1e-12).sum()),
                "n_conditions": int(len(g)),
            })
    agg_cat_df = pd.DataFrame(agg_cat_rows)
    agg_cat_df.to_csv(out / "alpha_sensitivity_by_category.csv", index=False)

    # Global macro aggregation (equal category weight)
    agg_global_df = (
        agg_cat_df.groupby(["scope", "method", "alpha", "is_primary_config"], as_index=False)
        .agg(
            fpr=("fpr", "mean"),
            recall=("recall", "mean"),
            precision=("precision", "mean"),
            f1_score=("f1_score", "mean"),
            total_FP=("total_FP", "sum"),
            total_FN=("total_FN", "sum"),
            categories_with_infinite_threshold=("threshold_is_infinite", "sum"),
        )
    )
    agg_global_df.to_csv(out / "alpha_sensitivity_global.csv", index=False)

    figures = _plot_alpha_figures(agg_cat_df, fig_dir)

    config = {
        "study": "alpha_sensitivity",
        "status": "completed",
        "study_type": "exploratory_post_hoc_sensitivity_on_historical_test_scores",
        "data_provenance": "reused_historical_target_b3_calibration_scores_and_paired_test_scores",
        "primary_scientific_alpha": ALPHA,
        "alpha_selected_from_test": False,
        "alphas_evaluated": [float(a) for a in alphas],
        "seeds": [],
        "finite_threshold_note": (
            "Pour Toothbrush (n=19), α ∈ {0.01, 0.025} produit k=20 > 19 donc seuil = +∞ (FPR=0, Recall=0). "
            "Pour Bottle et Grid (n=50), α = 0.01 produit k=51 > 50 donc seuil = +∞."
        ),
        "limitations": [
            "Analyse strictement exploratoire menée sur les scores du test historique ; α = 0,05 demeure l'unique configuration principale pré-enregistrée.",
            "Aucune sélection d'hyperparamètre n'est autorisée à partir de ces courbes.",
        ],
        "outputs": {
            "detailed_csv": "alpha_sensitivity_detailed.csv",
            "aggregated_by_category_csv": "alpha_sensitivity_by_category.csv",
            "aggregated_global_csv": "alpha_sensitivity_global.csv",
            "figures": [f"figures/{f}" for f in figures],
        },
    }
    _write_json(out / "config.json", config)
    return {
        "output_dir": out,
        "detailed": detailed_df,
        "aggregated_by_category": agg_cat_df,
        "aggregated_global": agg_global_df,
        "config": config,
    }


def run_toothbrush_analysis(output_dir: Path | None = None) -> dict:
    """Deep diagnostic analysis of Toothbrush FPR exceedances vs Bottle and Grid."""
    out = Path(output_dir or (RESULTS_DIR / "b3_extended" / "toothbrush_analysis"))
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Partition & statistical capacity comparison across the 3 categories
    partition_rows = []
    for cat in CATEGORIES:
        splits = pd.read_csv(ARTIFACTS_DIR / f"{cat}_splits.csv")
        vc = splits["split"].value_counts().to_dict()
        n_b3 = int(vc["target_b3"])
        m_norm = EXPECTED_TEST_NORMAL[cat]
        m_anom = EXPECTED_TEST_ANOMALY[cat]
        beta_info = beta_conditional_fpr_summary(n_b3, ALPHA)
        bb_info = beta_binomial_finite_test_summary(n_b3, m_norm, ALPHA)
        partition_rows.append({
            "category": cat,
            "reference": int(vc["reference"]),
            "validation": int(vc["validation"]),
            "calibration_source": int(vc["calibration_source"]),
            "target_b2": int(vc["target_b2"]),
            "target_b3": n_b3,
            "test_normal": m_norm,
            "test_anomaly": m_anom,
            "test_total": m_norm + m_anom,
            "rank_k_alpha005": int(beta_info["rank_k"]),
            "fpr_resolution_step": 1.0 / m_norm,
            "beta_cond_fpr_mean": beta_info["mean"],
            "beta_cond_fpr_q95": beta_info["q95"],
            "beta_cond_fpr_q975": beta_info["q975"],
            "beta_prob_cond_gt_alpha": beta_info["prob_exceed_alpha"],
            "betabinom_prob_emp_gt_alpha": bb_info["prob_empirical_fpr_gt_alpha"],
            "betabinom_q95_emp_fpr": bb_info["q95_empirical_fpr"],
        })
    partition_df = pd.DataFrame(partition_rows)
    partition_df.to_csv(out / "category_partition_and_theory_comparison.csv", index=False)

    # 2. Distribution comparison (target_b3 vs test_normal vs test_anomaly) per category, method, condition
    dist_rows = []
    cond_diag_rows = []
    cat_summary_rows = []
    per_image_fp_rows = []
    per_image_fn_rows = []

    raw_cache = {}
    for cat in CATEGORIES:
        test_df = load_saved_test_predictions(cat)
        cal_map = {m: load_saved_calibration_scores(cat, m) for m in CONFORMAL_METHODS}
        raw_cache[cat] = (test_df, cal_map)

        for method, spec in METHOD_SPECS.items():
            scol = spec["score_col"]
            b_thr_col = spec["baseline_threshold_col"]
            b3_thr_col = spec["historical_b3_threshold_col"]
            cal_df = cal_map[method]

            # Pooled normal cal vs pooled test_good KS/MWU (descriptive across conditions)
            cal_all = cal_df["score"].to_numpy(float)
            tg_all = test_df.loc[test_df["label"] == 0, scol].to_numpy(float)
            ta_all = test_df.loc[test_df["label"] == 1, scol].to_numpy(float)

            # Per-condition KS & MWU (exact 1-condition independent sample comparison!)
            ks_pvals, mwu_pvals, mean_shifts, fpr_list, recall_list, exceed_list = [], [], [], [], [], []
            for (trans, factor), tgrp in test_df.groupby(["transformation", "factor"], sort=True):
                cgrp = cal_df[(cal_df["transformation"] == trans) & np.isclose(cal_df["factor"], float(factor))]
                cs = cgrp["score"].to_numpy(float)
                tg = tgrp.loc[tgrp["label"] == 0, scol].to_numpy(float)
                ta = tgrp.loc[tgrp["label"] == 1, scol].to_numpy(float)
                v_thr = float(tgrp[b_thr_col].iloc[0])
                b3_thr = float(tgrp[b3_thr_col].iloc[0])
                neutral = bool(tgrp["neutral"].iloc[0])
                sev = int(tgrp["severity_order"].iloc[0])

                ks_stat, ks_p = stats.ks_2samp(cs, tg)
                mwu_stat, mwu_p = stats.mannwhitneyu(tg, cs, alternative="greater")
                bm_v = binary_metrics_from_decisions(tgrp["label"], (tgrp[scol] > v_thr).astype(int))
                bm_b3 = binary_metrics_from_decisions(tgrp["label"], (tgrp[scol] > b3_thr).astype(int))

                # Exact Beta-Binomial upper tail P(FP >= observed_FP) under exchangeability
                n_b3 = len(cs)
                k_rank = conformal_order_rank(n_b3, ALPHA)
                bb_p_ge = float(
                    stats.betabinom.sf(bm_b3["FP"] - 1, len(tg), n_b3 + 1 - k_rank, k_rank)
                    if bm_b3["FP"] > 0 else 1.0
                )

                rec = {
                    "category": cat,
                    "method": method,
                    "transformation": str(trans),
                    "factor": float(factor),
                    "neutral": neutral,
                    "severity_order": sev,
                    "n_cal": n_b3,
                    "n_test_normal": len(tg),
                    "n_test_anomaly": len(ta),
                    "cal_mean": float(np.mean(cs)),
                    "cal_std": float(np.std(cs, ddof=1)),
                    "cal_max": float(np.max(cs)),
                    "test_normal_mean": float(np.mean(tg)),
                    "test_normal_std": float(np.std(tg, ddof=1)),
                    "test_normal_max": float(np.max(tg)),
                    "test_anomaly_mean": float(np.mean(ta)),
                    "test_anomaly_min": float(np.min(ta)),
                    "normal_mean_shift_test_minus_cal": float(np.mean(tg) - np.mean(cs)),
                    "normal_median_shift_test_minus_cal": float(np.median(tg) - np.median(cs)),
                    "ks_stat_cal_vs_test_normal": float(ks_stat),
                    "ks_pvalue": float(ks_p),
                    "mwu_test_gt_cal_pvalue": float(mwu_p),
                    "vanilla_threshold": v_thr,
                    "b3_threshold": b3_thr,
                    "vanilla_fpr": bm_v["fpr"],
                    "b3_fpr": bm_b3["fpr"],
                    "b3_recall": bm_b3["recall"],
                    "b3_f1": bm_b3["f1_score"],
                    "b3_FP": bm_b3["FP"],
                    "b3_FN": bm_b3["FN"],
                    "b3_fpr_exceeds_alpha": bool(bm_b3["fpr"] > ALPHA + 1e-12),
                    "betabinom_tail_prob_ge_obs_fp": bb_p_ge,
                }
                cond_diag_rows.append(rec)
                if not neutral:
                    ks_pvals.append(ks_p)
                    mwu_pvals.append(mwu_p)
                    mean_shifts.append(rec["normal_mean_shift_test_minus_cal"])
                    fpr_list.append(bm_b3["fpr"])
                    recall_list.append(bm_b3["recall"])
                    exceed_list.append(rec["b3_fpr_exceeds_alpha"])

            # Neutral brightness=1.0 single clean test (no condition repetition)
            c_neut = cal_df[(cal_df["transformation"] == "Brightness") & np.isclose(cal_df["factor"], 1.0)]["score"].to_numpy(float)
            t_neut = test_df[(test_df["transformation"] == "Brightness") & np.isclose(test_df["factor"], 1.0) & (test_df["label"] == 0)][scol].to_numpy(float)
            ks_n, ks_np = stats.ks_2samp(c_neut, t_neut)
            mwu_n, mwu_np = stats.mannwhitneyu(t_neut, c_neut, alternative="greater")

            cat_summary_rows.append({
                "category": cat,
                "method": method,
                "cal_pooled_mean": float(np.mean(cal_all)),
                "cal_pooled_std": float(np.std(cal_all, ddof=1)),
                "test_normal_pooled_mean": float(np.mean(tg_all)),
                "test_normal_pooled_std": float(np.std(tg_all, ddof=1)),
                "test_anomaly_pooled_mean": float(np.mean(ta_all)),
                "perturbed_mean_normal_shift": float(np.mean(mean_shifts)),
                "perturbed_conditions_mwu_p_lt_005": int(np.sum(np.array(mwu_pvals) < 0.05)),
                "perturbed_conditions_ks_p_lt_005": int(np.sum(np.array(ks_pvals) < 0.05)),
                "neutral_clean_ks_stat": float(ks_n),
                "neutral_clean_ks_pvalue": float(ks_np),
                "neutral_clean_mwu_test_gt_cal_pvalue": float(mwu_np),
                "perturbed_macro_b3_fpr": float(np.mean(fpr_list)),
                "perturbed_macro_b3_recall": float(np.mean(recall_list)),
                "perturbed_conditions_fpr_gt_alpha": int(np.sum(exceed_list)),
            })

            # Per-image FP & FN persistence across the 25 conditions (especially diagnostic for Toothbrush!)
            pred_b3 = (test_df[scol] > test_df[b3_thr_col]).astype(int)
            margin_b3 = test_df[scol] - test_df[b3_thr_col]
            tmp = test_df[["path", "image", "defect_type", "label", "neutral"]].copy()
            tmp["score"] = test_df[scol]
            tmp["b3_threshold"] = test_df[b3_thr_col]
            tmp["b3_pred"] = pred_b3
            tmp["margin"] = margin_b3

            for (img, defect), ig in tmp[tmp["label"] == 0].groupby(["image", "defect_type"], sort=True):
                per_image_fp_rows.append({
                    "category": cat,
                    "method": method,
                    "image": str(img),
                    "fp_count_all_25": int(ig["b3_pred"].sum()),
                    "fp_count_perturbed_20": int(ig.loc[~ig["neutral"], "b3_pred"].sum()),
                    "fp_count_neutral_5": int(ig.loc[ig["neutral"], "b3_pred"].sum()),
                    "mean_score": float(ig["score"].mean()),
                    "max_score": float(ig["score"].max()),
                    "mean_margin_score_minus_thr": float(ig["margin"].mean()),
                    "max_margin_score_minus_thr": float(ig["margin"].max()),
                })
            for (img, defect), ig in tmp[tmp["label"] == 1].groupby(["image", "defect_type"], sort=True):
                per_image_fn_rows.append({
                    "category": cat,
                    "method": method,
                    "image": str(img),
                    "defect_type": str(defect),
                    "fn_count_all_25": int((ig["b3_pred"] == 0).sum()),
                    "fn_count_perturbed_20": int((ig.loc[~ig["neutral"], "b3_pred"] == 0).sum()),
                    "mean_score": float(ig["score"].mean()),
                    "min_score": float(ig["score"].min()),
                    "mean_margin_score_minus_thr": float(ig["margin"].mean()),
                })

    cond_diag_df = pd.DataFrame(cond_diag_rows)
    cat_summary_df = pd.DataFrame(cat_summary_rows)
    per_image_fp_df = pd.DataFrame(per_image_fp_rows)
    per_image_fn_df = pd.DataFrame(per_image_fn_rows)

    cond_diag_df.to_csv(out / "condition_diagnostics_all_categories.csv", index=False)
    cond_diag_df[cond_diag_df["category"] == "toothbrush"].to_csv(
        out / "toothbrush_condition_diagnostics.csv", index=False
    )
    cat_summary_df.to_csv(out / "category_summary_comparison.csv", index=False)
    per_image_fp_df[per_image_fp_df["category"] == "toothbrush"].sort_values(
        ["method", "fp_count_all_25"], ascending=[True, False]
    ).to_csv(out / "toothbrush_normal_image_fp_profile.csv", index=False)
    per_image_fn_df[per_image_fn_df["category"] == "toothbrush"].sort_values(
        ["method", "fn_count_all_25"], ascending=[True, False]
    ).to_csv(out / "toothbrush_anomaly_image_fn_profile.csv", index=False)

    # Family & severity breakdown for Toothbrush
    tb_cond = cond_diag_df[cond_diag_df["category"] == "toothbrush"].copy()
    tb_family = (
        tb_cond[~tb_cond["neutral"]]
        .groupby(["method", "transformation"], as_index=False)
        .agg(
            vanilla_fpr=("vanilla_fpr", "mean"),
            b3_fpr=("b3_fpr", "mean"),
            b3_recall=("b3_recall", "mean"),
            b3_f1=("b3_f1", "mean"),
            mean_normal_shift=("normal_mean_shift_test_minus_cal", "mean"),
            exceed_count=("b3_fpr_exceeds_alpha", "sum"),
        )
    )
    tb_family.to_csv(out / "toothbrush_by_family.csv", index=False)
    tb_severity = (
        tb_cond.groupby(["method", "severity_order"], as_index=False)
        .agg(
            vanilla_fpr=("vanilla_fpr", "mean"),
            b3_fpr=("b3_fpr", "mean"),
            b3_recall=("b3_recall", "mean"),
            b3_f1=("b3_f1", "mean"),
            mean_b3_threshold=("b3_threshold", "mean"),
        )
    )
    tb_severity.to_csv(out / "toothbrush_by_severity.csv", index=False)

    # Figures (6 rich diagnostic figures)
    generated = []

    # Fig 1: Toothbrush score histograms (cal vs test normal vs test anomaly) across 4 methods
    tb_test, tb_cal = raw_cache["toothbrush"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    for ax, method in zip(axes.ravel(), CONFORMAL_METHODS):
        scol = METHOD_SPECS[method]["score_col"]
        b_thr = float(tb_test[METHOD_SPECS[method]["baseline_threshold_col"]].iloc[0])
        b3_thr_med = float(tb_test[METHOD_SPECS[method]["historical_b3_threshold_col"]].median())
        c_s = tb_cal[method]["score"].to_numpy(float)
        tg_s = tb_test.loc[tb_test["label"] == 0, scol].to_numpy(float)
        ta_s = tb_test.loc[tb_test["label"] == 1, scol].to_numpy(float)
        ax.hist(c_s, bins=30, density=True, alpha=0.55, color="#1f77b4", label=f"Calibration target_b3 (μ={c_s.mean():.2f})")
        ax.hist(tg_s, bins=30, density=True, alpha=0.55, color="#2ca02c", label=f"Test normal (μ={tg_s.mean():.2f})")
        ax.hist(ta_s, bins=30, density=True, alpha=0.40, color="#d62728", label=f"Test anormal (μ={ta_s.mean():.2f})")
        ax.axvline(b_thr, color="black", ls=":", lw=1.4, label=f"Seuil Vanilla ({b_thr:.2f})")
        ax.axvline(b3_thr_med, color="crimson", ls="--", lw=1.6, label=f"Seuil B3 médian ({b3_thr_med:.2f})")
        ax.set_title(f"Toothbrush — {method}")
        ax.set_xlabel("Score d'anomalie")
        ax.set_ylabel("Densité")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.6)
    fig.suptitle("Toothbrush — Distributions des scores : calibration target_b3 vs test normal vs test anormal", fontsize=12)
    fig.tight_layout()
    p = fig_dir / "score_histograms_toothbrush.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # Fig 2: Boxplots comparing Bottle, Grid, Toothbrush (Vanilla & B2-A)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    for ax, method in zip(axes, ("Vanilla+B3", "Vanilla+B2-A+B3")):
        scol = METHOD_SPECS[method]["score_col"]
        data_groups = []
        labels = []
        colors = []
        for cat in CATEGORIES:
            tdf, cmap = raw_cache[cat]
            data_groups.extend([
                cmap[method]["score"].to_numpy(float),
                tdf.loc[tdf["label"] == 0, scol].to_numpy(float),
                tdf.loc[tdf["label"] == 1, scol].to_numpy(float),
            ])
            labels.extend([f"{cat[:4].title()}\ncal", f"{cat[:4].title()}\ntest N", f"{cat[:4].title()}\ntest A"])
            colors.extend(["#4c78a8", "#54a24b", "#e45756"])
        bp = ax.boxplot(data_groups, tick_labels=labels, patch_artist=True, showfliers=True, flierprops=dict(markersize=2.5, alpha=0.45))
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.65)
        ax.set_title(f"{method} — Comparaison Bottle / Grid / Toothbrush")
        ax.set_ylabel("Score d'anomalie")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Comparaison inter-catégories : décalage calibration vs test normal marqué sur Toothbrush", fontsize=11.8)
    fig.tight_layout()
    p = fig_dir / "score_boxplots_comparison.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # Fig 3: Empirical CDFs (ECDFs) under neutral Brightness=1.0 (unrepeated independent images!)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), sharey=True)
    for ax, cat in zip(axes, CATEGORIES):
        tdf, cmap = raw_cache[cat]
        cal_df = cmap["Vanilla+B3"]
        cs = np.sort(cal_df[(cal_df["transformation"] == "Brightness") & np.isclose(cal_df["factor"], 1.0)]["score"].to_numpy(float))
        t_n = tdf[(tdf["transformation"] == "Brightness") & np.isclose(tdf["factor"], 1.0)]
        tg = np.sort(t_n.loc[t_n["label"] == 0, "vanilla_score"].to_numpy(float))
        ta = np.sort(t_n.loc[t_n["label"] == 1, "vanilla_score"].to_numpy(float))
        b3_thr = float(t_n["vanilla_b3_threshold"].iloc[0])
        ks_s, ks_p = stats.ks_2samp(cs, tg)
        ax.step(cs, np.arange(1, len(cs) + 1) / len(cs), where="post", lw=2.0, color="#1f77b4", label=f"Calibration target_b3 (n={len(cs)})")
        ax.step(tg, np.arange(1, len(tg) + 1) / len(tg), where="post", lw=2.0, color="#2ca02c", label=f"Test normal (m={len(tg)})")
        ax.step(ta, np.arange(1, len(ta) + 1) / len(ta), where="post", lw=1.6, ls="--", color="#d62728", label=f"Test anormal (m={len(ta)})")
        ax.axvline(b3_thr, color="crimson", ls=":", lw=1.8, label=f"Seuil B3 ({b3_thr:.2f})")
        ax.axhline(0.95, color="gray", ls="--", lw=1.0, alpha=0.7)
        ax.set_title(f"{cat.title()} (Neutre Brightness=1,0)\nKS(cal vs test N) = {ks_s:.3f} (p = {ks_p:.3f})")
        ax.set_xlabel("Score Vanilla")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.6, loc="lower right")
    axes[0].set_ylabel("Fonction de répartition empirique (ECDF)")
    fig.suptitle("ECDF sans répétition d'images (Brightness=1,0) : dérive calibration vs test normal sur Toothbrush", fontsize=11.8)
    fig.tight_layout()
    p = fig_dir / "score_ecdf_comparison.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # Fig 4: Toothbrush thresholds by condition (Vanilla vs 4 B3 methods)
    fig, ax = plt.subplots(figsize=(14.5, 5.2))
    tb_v = tb_cond[tb_cond["method"] == "Vanilla+B3"].sort_values(["transformation", "factor"])
    labels = [f"{r.transformation[:4]}\n{r.factor:g}" for r in tb_v.itertuples()]
    x = np.arange(len(labels))
    for method in CONFORMAL_METHODS:
        m = tb_cond[tb_cond["method"] == method].sort_values(["transformation", "factor"])
        ax.plot(x, m["b3_threshold"], marker="o", ms=3.5, lw=1.8, color=METHOD_COLORS[method], label=f"Seuil {method}")
    ax.axhline(float(tb_v["vanilla_threshold"].iloc[0]), color="black", ls="--", lw=1.5, label="Seuil source Vanilla")
    ax.set_xticks(x, labels, rotation=90, fontsize=7.5)
    ax.set_ylabel("Seuil de décision")
    ax.set_title("Toothbrush — Seuils conformes B3 (n=19, k=19 = max) vs seuil Vanilla sur les 25 conditions")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, fontsize=8.2)
    fig.tight_layout()
    p = fig_dir / "thresholds_by_condition_toothbrush.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # Fig 5: Toothbrush FPR by severity & by photometric family
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    for method in CONFORMAL_METHODS:
        m = tb_severity[tb_severity["method"] == method].sort_values("severity_order")
        axes[0].plot(m["severity_order"], m["b3_fpr"], marker="o", lw=2.0, color=METHOD_COLORS[method], label=method)
    v_sev = tb_severity[tb_severity["method"] == "Vanilla+B3"].sort_values("severity_order")
    axes[0].plot(v_sev["severity_order"], v_sev["vanilla_fpr"], marker="x", ls=":", lw=1.6, color="#4d4d4d", label="Vanilla (sans B3)")
    axes[0].axhline(ALPHA, color="crimson", ls="--", lw=1.4, label="α = 0,05")
    axes[0].axhline(2.0 / 12.0, color="gray", ls="-.", lw=1.1, label="Plancher 2/12 = 16,7 %")
    axes[0].set_xticks([0, 1, 2, 3, 4], ["0 (Neutre)", "1", "2", "3", "4 (Max)"])
    axes[0].set_xlabel("Ordre de sévérité photométrique")
    axes[0].set_ylabel("FPR moyen")
    axes[0].set_title("Toothbrush — Évolution du FPR selon la sévérité")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.6)

    fams = sorted(tb_family["transformation"].unique())
    xf = np.arange(len(fams))
    w = 0.19
    for idx, method in enumerate(CONFORMAL_METHODS):
        m = tb_family[tb_family["method"] == method].set_index("transformation").reindex(fams)
        axes[1].bar(xf + (idx - 1.5) * w, m["b3_fpr"], width=w, color=METHOD_COLORS[method], label=method)
    axes[1].axhline(ALPHA, color="crimson", ls="--", lw=1.4, label="α = 0,05")
    axes[1].set_xticks(xf, [f.replace(" ", "\n") for f in fams], fontsize=8.5)
    axes[1].set_ylabel("FPR moyen (perturbations)")
    axes[1].set_title("Toothbrush — FPR B3 par famille photométrique")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=7.6)
    fig.tight_layout()
    p = fig_dir / "fpr_by_severity_and_family_toothbrush.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # Fig 6: Category comparison + Toothbrush per-image FP persistence heatmap
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    # Left: observed FPR exceedance fraction vs theoretical Beta-Binomial P(FPR_emp > alpha)
    xc = np.arange(len(CATEGORIES))
    theo_p = [float(partition_df.loc[partition_df["category"] == c, "betabinom_prob_emp_gt_alpha"].iloc[0]) for c in CATEGORIES]
    obs_v = [float(cat_summary_df.loc[(cat_summary_df["category"] == c) & (cat_summary_df["method"] == "Vanilla+B3"), "perturbed_conditions_fpr_gt_alpha"].iloc[0]) / 20.0 for c in CATEGORIES]
    obs_a = [float(cat_summary_df.loc[(cat_summary_df["category"] == c) & (cat_summary_df["method"] == "Vanilla+B2-A+B3"), "perturbed_conditions_fpr_gt_alpha"].iloc[0]) / 20.0 for c in CATEGORIES]
    obs_c = [float(cat_summary_df.loc[(cat_summary_df["category"] == c) & (cat_summary_df["method"] == "Vanilla+B2-C+B3"), "perturbed_conditions_fpr_gt_alpha"].iloc[0]) / 20.0 for c in CATEGORIES]
    bw = 0.20
    axes[0].bar(xc - 1.5 * bw, theo_p, width=bw, color="gray", alpha=0.75, label="Théorie Beta-Binomial P(FPR>α)")
    axes[0].bar(xc - 0.5 * bw, obs_v, width=bw, color=METHOD_COLORS["Vanilla+B3"], label="Observé Vanilla+B3")
    axes[0].bar(xc + 0.5 * bw, obs_a, width=bw, color=METHOD_COLORS["Vanilla+B2-A+B3"], label="Observé B2-A+B3")
    axes[0].bar(xc + 1.5 * bw, obs_c, width=bw, color=METHOD_COLORS["Vanilla+B2-C+B3"], label="Observé B2-C+B3")
    axes[0].set_xticks(xc, [f"{c.title()}\n(n={AVAILABLE_TARGET_B3[c]}, m={EXPECTED_TEST_NORMAL[c]})" for c in CATEGORIES])
    axes[0].set_ylabel("Proportion de conditions avec FPR > 0,05")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Dépassements FPR > α : attendu sous échangeabilité vs observé")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.6)

    # Right: Toothbrush per-normal-image FP counts across 25 conditions
    tb_fp = per_image_fp_df[per_image_fp_df["category"] == "toothbrush"]
    piv = tb_fp.pivot(index="image", columns="method", values="fp_count_all_25")[list(CONFORMAL_METHODS)]
    piv = piv.loc[piv["Vanilla+B3"].sort_values(ascending=False).index]
    im = axes[1].imshow(piv.to_numpy(float), aspect="auto", cmap="YlOrRd", vmin=0, vmax=25)
    axes[1].set_yticks(np.arange(len(piv)), piv.index, fontsize=8.5)
    axes[1].set_xticks(np.arange(len(CONFORMAL_METHODS)), [m.replace("Vanilla+", "") for m in CONFORMAL_METHODS], rotation=20, ha="right", fontsize=8.5)
    for (i, j), val in np.ndenumerate(piv.to_numpy(int)):
        axes[1].text(j, i, str(val), ha="center", va="center", fontsize=8.5, color="white" if val >= 14 else "black")
    axes[1].set_title("Toothbrush — Nombre de FP par image normale test (sur 25 conditions)")
    fig.colorbar(im, ax=axes[1], label="Nb conditions en FP (max 25)")
    fig.tight_layout()
    p = fig_dir / "category_comparison_diagnostic.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # Extract concrete demonstrated facts from Toothbrush data for config/documentation
    tb_v_fp = per_image_fp_df[(per_image_fp_df["category"] == "toothbrush") & (per_image_fp_df["method"] == "Vanilla+B3")].sort_values("fp_count_all_25", ascending=False)
    top2_imgs = tb_v_fp.head(2)[["image", "fp_count_all_25", "mean_margin_score_minus_thr"]].to_dict("records")
    total_tb_v_fp = int(tb_v_fp["fp_count_all_25"].sum())
    top2_share = float(tb_v_fp.head(2)["fp_count_all_25"].sum() / total_tb_v_fp) if total_tb_v_fp else 0.0

    config = {
        "study": "toothbrush_analysis",
        "status": "completed",
        "data_provenance": "reused_historical_calibration_and_test_scores_no_threshold_modified",
        "thresholds_modified": False,
        "seeds": [],
        "demonstrated_causes": [
            f"Concentration extrême des FP sur deux images normales test : {top2_imgs[0]['image']} ({top2_imgs[0]['fp_count_all_25']}/25) et {top2_imgs[1]['image']} ({top2_imgs[1]['fp_count_all_25']}/25) représentent {top2_share:.1%} de tous les FP Vanilla+B3 sur Toothbrush (et persistent dès les conditions neutres, où FPR = 2/12 = 16,67 %).",
            "Décalage systématique vers le haut des scores test normaux par rapport à target_b3 sur Toothbrush (moyenne Vanilla 1,812 vs 1,710, écart +0,102 et écart-type +33 %), contrairement à Bottle (+0,011) et Grid (+0,002).",
            "Effet combiné petit échantillon de calibration (n=19 => k=19 = max, Beta(1,19) donne P(FPR_cond > 0,05) = 37,7 % et q97,5 = 17,6 %) et petit lot test normal (m=12 => pas de discrétisation 1/12 = 8,33 %, un seul FP suffit à dépasser α = 5 %).",
            "Répétition des mêmes 12 images normales sur 25 conditions corrélées : les deux images à score élevé dépassent le seuil presque partout, amplifiant le taux de conditions en dépassement (18/20 perturbées et 5/5 neutres pour Vanilla+B3).",
            "Comportement singulier de B2-C+B3 (1/20 dépassement, FPR=0,42 %, mais Recall=61,5 %) : l'estimation de covariance CORAL sur seulement target_b2=5 images élargit la queue des scores de calibration (seuils jusqu'à 4,11), supprimant les FP au prix d'une chute forte du rappel.",
        ],
        "explanatory_hypotheses_not_directly_proven": [
            "La Memory Bank Toothbrush ne dispose que de 26 images de référence (contre 99 pour Bottle et 154 pour Grid), ce qui peut laisser certains aspects normaux (orientation, géométrie des poils) sous-représentés dans le coreset.",
            "Les images normales 006.png et 007.png du test MVTec AD Toothbrush peuvent présenter des variations visuelles intrinsèques rares dans train/good, brisant partiellement l'échangeabilité stricte train/test.",
        ],
        "limitations": [
            "Analyse diagnostique sur données existantes ; ne modifie aucun seuil et ne prétend pas expliquer de façon causale la capture physique du dataset MVTec AD.",
        ],
        "outputs": {
            "partition_theory_csv": "category_partition_and_theory_comparison.csv",
            "detailed_csv": "condition_diagnostics_all_categories.csv",
            "toothbrush_conditions_csv": "toothbrush_condition_diagnostics.csv",
            "aggregated_csv": "category_summary_comparison.csv",
            "toothbrush_fp_profile_csv": "toothbrush_normal_image_fp_profile.csv",
            "toothbrush_fn_profile_csv": "toothbrush_anomaly_image_fn_profile.csv",
            "toothbrush_by_family_csv": "toothbrush_by_family.csv",
            "toothbrush_by_severity_csv": "toothbrush_by_severity.csv",
            "figures": [f"figures/{f}" for f in generated],
        },
    }
    _write_json(out / "config.json", config)
    return {
        "output_dir": out,
        "partition_theory": partition_df,
        "condition_diagnostics": cond_diag_df,
        "category_summary": cat_summary_df,
        "per_image_fp": per_image_fp_df,
        "per_image_fn": per_image_fn_df,
        "config": config,
    }
