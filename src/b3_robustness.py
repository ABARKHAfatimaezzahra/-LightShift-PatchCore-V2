"""Robustness studies for B3: calibration contamination and post-calibration drift.

1. Calibration contamination (Study 7):
   MVTec AD contains normal images only in ``train/good``; no abnormal split
   independent of the final test set exists. To strictly avoid data leakage or
   diverting final test anomalies into calibration, this module performs a
   clearly labeled, reproducible statistical contamination simulation paired
   with the exact finite-sample breakdown analysis (c >= n + 1 - k).

2. Post-calibration photometric drift (Study 8):
   Reuses the already-verified target_b3 calibration thresholds (25 conditions)
   and historical test scores (25 conditions) to evaluate the full 25 x 25
   (calibration condition x evaluation condition) matrix across all three
   categories and all four conformal methods.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.b3_calibration import conformal_order_rank, conformal_predict, conformal_threshold
from src.b3_sensitivity import (
    CONFORMAL_METHODS,
    METHOD_COLORS,
    METHOD_SPECS,
    binary_metrics_from_decisions,
    load_saved_calibration_scores,
    load_saved_test_predictions,
)
from src.config import ALPHA, CATEGORIES, RESULTS_DIR


DEFAULT_CONTAMINATION_RATES = (0.0, 0.05, 0.10, 0.20)
DEFAULT_CONTAMINATION_NS = (19, 20, 50, 100)
DEFAULT_CONTAMINATION_REPS = 5000
DEFAULT_CONTAMINATION_SEED = 20261214

SEPARATION_REGIMES = {
    "moderate_auroc_0p92": {"mu_anom": 2.0, "sigma_anom": 1.0, "label": "Séparation modérée (μ_anom=2,0 ; AUROC≈0,92)"},
    "strong_auroc_0p98": {"mu_anom": 3.0, "sigma_anom": 1.0, "label": "Séparation forte (μ_anom=3,0 ; AUROC≈0,98)"},
    "very_strong_auroc_0p998": {"mu_anom": 4.0, "sigma_anom": 1.0, "label": "Séparation très forte (μ_anom=4,0 ; AUROC≈0,998)"},
}


def _write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def exact_contamination_count(n: int, rate: float) -> int:
    """Return integer number of contaminating anomalies preserving total budget n."""
    if n <= 0:
        raise ValueError("n doit être strictement positif.")
    if rate < 0.0 or rate >= 1.0:
        raise ValueError("rate doit être dans [0, 1[.")
    if rate == 0.0:
        return 0
    count = int(round(rate * n))
    return max(1, min(n - 1, count))


def simulate_contamination_cell(
    n: int,
    rate: float,
    mu_anom: float,
    sigma_anom: float = 1.0,
    *,
    alpha: float = ALPHA,
    repetitions: int = DEFAULT_CONTAMINATION_REPS,
    seed: int = DEFAULT_CONTAMINATION_SEED,
    test_prevalence_anom: float = 0.50,
) -> dict:
    """Simulate calibration contamination with exact total budget n preserved."""
    k = conformal_order_rank(int(n), alpha)
    if k > int(n):
        raise ValueError(f"Seuil infini pour n={n}, alpha={alpha} : simulation de contamination non applicable.")

    n_contam = exact_contamination_count(int(n), float(rate))
    n_clean = int(n) - n_contam
    actual_rate = n_contam / float(n)
    breakdown_count = int(n) + 1 - int(k)

    rng = np.random.default_rng(int(seed))
    clean_scores = rng.standard_normal(size=(repetitions, n_clean))
    if n_contam > 0:
        anom_scores = rng.normal(loc=mu_anom, scale=sigma_anom, size=(repetitions, n_contam))
        cal_matrix = np.concatenate([clean_scores, anom_scores], axis=1)
    else:
        cal_matrix = clean_scores

    # Exact conformal k-th order statistic in ascending order for every repetition
    thresholds = np.partition(cal_matrix, k - 1, axis=1)[:, k - 1]

    # Exact conditional population FPR & Recall given each realized threshold
    fprs = stats.norm.sf(thresholds)
    recalls = stats.norm.sf((thresholds - mu_anom) / sigma_anom)
    fnrs = 1.0 - recalls

    # Exact population Precision and F1 at specified anomaly prevalence pi
    pi = float(test_prevalence_anom)
    tp_rate = pi * recalls
    fp_rate = (1.0 - pi) * fprs
    fn_rate = pi * fnrs
    prec_den = tp_rate + fp_rate
    precisions = np.where(prec_den > 0, tp_rate / np.where(prec_den > 0, prec_den, 1.0), 0.0)
    f1_den = 2.0 * tp_rate + fp_rate + fn_rate
    f1s = np.where(f1_den > 0, (2.0 * tp_rate) / np.where(f1_den > 0, f1_den, 1.0), 0.0)

    # Also compute whether the k-th order statistic itself fell on a contaminating anomaly
    if n_contam > 0:
        # Count how many clean scores are strictly above threshold vs anomalies >= threshold
        min_anom = np.min(anom_scores, axis=1)
        prob_thr_ge_min_anom = float(np.mean(thresholds >= min_anom))
    else:
        prob_thr_ge_min_anom = 0.0

    return {
        "data_provenance": "statistical_simulation_no_independent_anomaly_split",
        "n_total_budget": int(n),
        "n_clean_normal": int(n_clean),
        "n_contaminating_anomaly": int(n_contam),
        "nominal_rate": float(rate),
        "actual_contamination_rate": float(actual_rate),
        "alpha": float(alpha),
        "rank_k": int(k),
        "breakdown_count_n_plus_1_minus_k": int(breakdown_count),
        "exceeds_or_meets_breakdown": bool(n_contam >= breakdown_count),
        "mu_anom": float(mu_anom),
        "sigma_anom": float(sigma_anom),
        "repetitions": int(repetitions),
        "seed": int(seed),
        "threshold_mean": float(np.mean(thresholds)),
        "threshold_std": float(np.std(thresholds, ddof=1)),
        "threshold_median": float(np.median(thresholds)),
        "fpr_mean": float(np.mean(fprs)),
        "fpr_std": float(np.std(fprs, ddof=1)),
        "recall_mean": float(np.mean(recalls)),
        "recall_std": float(np.std(recalls, ddof=1)),
        "fnr_mean": float(np.mean(fnrs)),
        "precision_mean_bal50": float(np.mean(precisions)),
        "f1_mean_bal50": float(np.mean(f1s)),
        "f1_std_bal50": float(np.std(f1s, ddof=1)),
        "prob_threshold_ge_min_contaminating_anomaly": prob_thr_ge_min_anom,
    }


def run_contamination_study(
    output_dir: Path | None = None,
    sample_sizes: tuple[int, ...] = DEFAULT_CONTAMINATION_NS,
    rates: tuple[float, ...] = DEFAULT_CONTAMINATION_RATES,
    repetitions: int = DEFAULT_CONTAMINATION_REPS,
    base_seed: int = DEFAULT_CONTAMINATION_SEED,
) -> dict:
    """Run statistical calibration contamination study (no MVTec test leakage)."""
    out = Path(output_dir or (RESULTS_DIR / "b3_extended" / "contamination"))
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    seeds_used = []
    idx = 0
    for regime_name, rspec in SEPARATION_REGIMES.items():
        for n in sample_sizes:
            clean_ref = None
            for rate in rates:
                seed = int(base_seed + idx)
                idx += 1
                seeds_used.append(seed)
                rec = simulate_contamination_cell(
                    n, rate, rspec["mu_anom"], rspec["sigma_anom"],
                    alpha=ALPHA, repetitions=repetitions, seed=seed,
                )
                rec["separation_regime"] = regime_name
                if rate == 0.0:
                    clean_ref = rec
                rec["threshold_delta_vs_clean"] = rec["threshold_mean"] - clean_ref["threshold_mean"]
                rec["recall_drop_vs_clean"] = clean_ref["recall_mean"] - rec["recall_mean"]
                rec["fn_rate_introduced_vs_clean"] = rec["fnr_mean"] - clean_ref["fnr_mean"]
                rec["f1_drop_vs_clean"] = clean_ref["f1_mean_bal50"] - rec["f1_mean_bal50"]
                rows.append(rec)

    detailed_df = pd.DataFrame(rows)
    detailed_df.to_csv(out / "contamination_simulation_detailed.csv", index=False)

    agg_df = detailed_df[detailed_df["separation_regime"] == "strong_auroc_0p98"].copy().reset_index(drop=True)
    agg_df.to_csv(out / "contamination_simulation_strong_regime_summary.csv", index=False)

    # Figures
    generated = []
    palette_n = {19: "crimson", 20: "#ff7f0e", 50: "#1f77b4", 100: "#2ca02c"}

    # Fig 1: Threshold inflation & FPR drop under strong separation
    sub_s = detailed_df[detailed_df["separation_regime"] == "strong_auroc_0p98"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    for n in sample_sizes:
        m = sub_s[sub_s["n_total_budget"] == n].sort_values("nominal_rate")
        col = palette_n.get(n, "#333333")
        k = int(m["rank_k"].iloc[0])
        bd = int(m["breakdown_count_n_plus_1_minus_k"].iloc[0])
        lbl = f"n={n} (k={k}, seuil rupture c={bd})"
        axes[0].plot(m["nominal_rate"] * 100, m["threshold_mean"], marker="o", lw=2.0, color=col, label=lbl)
        axes[0].fill_between(
            m["nominal_rate"] * 100,
            m["threshold_mean"] - m["threshold_std"],
            m["threshold_mean"] + m["threshold_std"],
            color=col, alpha=0.14,
        )
        axes[1].plot(m["nominal_rate"] * 100, m["fpr_mean"], marker="o", lw=2.0, color=col, label=lbl)
    axes[1].axhline(ALPHA, color="black", ls="--", lw=1.3, label="α = 0,05")
    axes[0].set_xlabel("Taux nominal de contamination (%)")
    axes[0].set_ylabel("Seuil conforme moyen q̂_k (±1 σ)")
    axes[0].set_title("Inflation du seuil conforme sous contamination")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Taux nominal de contamination (%)")
    axes[1].set_ylabel("FPR moyen sur normales")
    axes[1].set_title("Effet sur le FPR (sur-conservatisme artificiel)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Simulation statistique de contamination (μ_anom=3,0 ; 5 000 rép.) — Données synthétiques", fontsize=11.8)
    fig.tight_layout()
    p = fig_dir / "contamination_threshold_and_fpr.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # Fig 2: Recall & F1 collapse across separation regimes for n=19 and n=50
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), sharey=True)
    reg_colors = {
        "moderate_auroc_0p92": "#ff7f0e",
        "strong_auroc_0p98": "#1f77b4",
        "very_strong_auroc_0p998": "#2ca02c",
    }
    for ax, n_val, title in [
        (axes[0], 19, "n = 19 (type Toothbrush ; c_rupture = 1 anomalie)"),
        (axes[1], 50, "n = 50 (type Bottle/Grid ; c_rupture = 2 anomalies)"),
    ]:
        sub_n = detailed_df[detailed_df["n_total_budget"] == n_val]
        for reg_name, rspec in SEPARATION_REGIMES.items():
            m = sub_n[sub_n["separation_regime"] == reg_name].sort_values("nominal_rate")
            col = reg_colors[reg_name]
            ax.plot(m["nominal_rate"] * 100, m["recall_mean"], marker="o", lw=2.1, color=col, label=f"Recall — {reg_name.split('_')[0]}")
            ax.plot(m["nominal_rate"] * 100, m["f1_mean_bal50"], marker="s", ls="--", lw=1.6, color=col, alpha=0.8, label=f"F1 — {reg_name.split('_')[0]}")
        ax.set_xlabel("Taux nominal de contamination (%)")
        ax.set_title(title)
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Recall / F1-score (simulation synthétique)")
    axes[1].legend(fontsize=7.8, ncol=2, loc="lower left")
    fig.suptitle("Effondrement du Recall et du F1-score lors d'une contamination de calibration (synthétique)", fontsize=11.8)
    fig.tight_layout()
    p = fig_dir / "contamination_recall_and_f1.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # Fig 3: FN rate introduced relative to 0% contamination
    fig, ax = plt.subplots(figsize=(9.5, 4.9))
    for n in sample_sizes:
        m = sub_s[sub_s["n_total_budget"] == n].sort_values("nominal_rate")
        col = palette_n.get(n, "#333333")
        ax.plot(
            m["nominal_rate"] * 100, m["fn_rate_introduced_vs_clean"] * 100,
            marker="D", lw=2.1, color=col, label=f"n={n} (c_rupture={int(m['breakdown_count_n_plus_1_minus_k'].iloc[0])})"
        )
    ax.set_xlabel("Taux nominal de contamination (%)")
    ax.set_ylabel("Faux négatifs supplémentaires introduits (% points de FNR)")
    ax.set_title("Surcroît de faux négatifs introduits par la contamination (simulation synthétique, μ_anom=3,0)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    p = fig_dir / "contamination_fn_introduced.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    config = {
        "study": "contamination_robustness",
        "status": "completed_statistical_simulation",
        "data_provenance": "statistical_simulation_no_independent_anomaly_split",
        "mvtec_test_anomalies_used": False,
        "experimental_limitation_reason": (
            "MVTec AD ne contient aucune partition d'images anormales indépendante du jeu de test final "
            "(train/ ne contient que des images good/). Conformément à la rigueur anti-fuite, aucune "
            "anomalie du test final n'a été détournée vers la calibration ; une simulation statistique "
            "reproductible est réalisée et explicitement identifiée comme telle."
        ),
        "mathematical_breakdown_rule": (
            "Pour une calibration de taille n au rang k = ceil((n+1)(1-α)), le nombre de scores "
            "strictement supérieurs au rang k est n - k. Dès que le nombre d'anomalies contaminantes "
            "c >= n + 1 - k (soit c >= 1 pour n=19 et c >= 2 pour n=50 à α=0,05), si les scores "
            "anormaux dominent les scores normaux, le seuil conforme se place directement sur une "
            "anomalie, ce qui fait chuter brutalement le Recall et introduit massivement des FN."
        ),
        "sample_sizes": [int(n) for n in sample_sizes],
        "nominal_rates": [float(r) for r in rates],
        "repetitions": int(repetitions),
        "base_seed": int(base_seed),
        "seeds": seeds_used,
        "separation_regimes": list(SEPARATION_REGIMES.keys()),
        "limitations": [
            "Simulation gaussienne paramétrique synthétique ; ne remplace pas une validation industrielle réelle avec anomalies de calibration indépendantes.",
            "Pour n=19 et n=50, les taux nominaux de 5 % correspondent aux entiers exacts 1/19 (5,26 %) et 2/50 (4,00 %), documentés explicitement.",
        ],
        "outputs": {
            "detailed_csv": "contamination_simulation_detailed.csv",
            "aggregated_csv": "contamination_simulation_strong_regime_summary.csv",
            "figures": [f"figures/{f}" for f in generated],
        },
    }
    _write_json(out / "config.json", config)
    return {
        "output_dir": out,
        "detailed": detailed_df,
        "summary": agg_df,
        "config": config,
    }


def _ordered_conditions(df: pd.DataFrame) -> list[tuple[str, float]]:
    pairs = sorted(
        {(str(t), float(f)) for t, f in zip(df["transformation"], df["factor"])},
        key=lambda x: (x[0], x[1]),
    )
    return pairs


def _cond_short_label(trans: str, factor: float) -> str:
    abbr = {
        "Brightness": "Bri",
        "Contrast": "Con",
        "Gamma": "Gam",
        "Color Temperature": "Tmp",
        "Directional Shading": "Shd",
    }.get(trans, trans[:3])
    return f"{abbr} {factor:g}"


def run_post_calibration_drift_study(output_dir: Path | None = None) -> dict:
    """Build and analyze 25 x 25 (calibration condition x evaluation condition) matrices."""
    out = Path(output_dir or (RESULTS_DIR / "b3_extended" / "post_calibration_drift"))
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    detailed_rows = []
    cond_order_ref = None

    for cat in CATEGORIES:
        test_df = load_saved_test_predictions(cat)
        conds = _ordered_conditions(test_df)
        cond_order_ref = conds

        # Pre-index test data per condition
        eval_data = {}
        for trans, factor in conds:
            grp = test_df[(test_df["transformation"] == trans) & np.isclose(test_df["factor"], factor)]
            eval_data[(trans, factor)] = {
                "neutral": bool(grp["neutral"].iloc[0]),
                "severity_order": int(grp["severity_order"].iloc[0]),
                "y": grp["label"].to_numpy(np.int8),
                "scores": {m: grp[spec["score_col"]].to_numpy(np.float64) for m, spec in METHOD_SPECS.items()},
            }

        for method in CONFORMAL_METHODS:
            cal_df = load_saved_calibration_scores(cat, method)
            cal_info = {}
            for trans, factor in conds:
                cgrp = cal_df[(cal_df["transformation"] == trans) & np.isclose(cal_df["factor"], factor)]
                cs = cgrp["score"].to_numpy(np.float64)
                thr = conformal_threshold(cs, ALPHA)
                cal_info[(trans, factor)] = {
                    "threshold": float(thr),
                    "mean_score": float(np.mean(cs)),
                    "neutral": eval_data[(trans, factor)]["neutral"],
                }

            # Compute matched diagonal recall/fpr first for drift deltas
            matched_metrics = {}
            for cond in conds:
                ed = eval_data[cond]
                pred = conformal_predict(ed["scores"][method], cal_info[cond]["threshold"]).astype(np.int8)
                matched_metrics[cond] = binary_metrics_from_decisions(ed["y"], pred)

            for cal_cond in conds:
                cal_trans, cal_fac = cal_cond
                c_thr = cal_info[cal_cond]["threshold"]
                c_mean = cal_info[cal_cond]["mean_score"]
                c_neut = cal_info[cal_cond]["neutral"]
                for eval_cond in conds:
                    eval_trans, eval_fac = eval_cond
                    ed = eval_data[eval_cond]
                    e_scores = ed["scores"][method]
                    e_norm_mean = float(np.mean(e_scores[ed["y"] == 0]))
                    pred = conformal_predict(e_scores, c_thr).astype(np.int8)
                    bm = binary_metrics_from_decisions(ed["y"], pred)
                    m_base = matched_metrics[eval_cond]

                    is_matched = cal_cond == eval_cond
                    same_family = cal_trans == eval_trans
                    recall_drop = float(m_base["recall"] - bm["recall"])
                    fpr_increase = float(bm["fpr"] - m_base["fpr"])
                    recal_needed = bool(bm["fpr"] > 0.15 or recall_drop > 0.15)

                    detailed_rows.append({
                        "category": cat,
                        "method": method,
                        "drift_interpretation": (
                            "pure_post_calibration_threshold_drift"
                            if method in ("Vanilla+B3", "Vanilla+B2-B+B3")
                            else "b3_threshold_drift_with_matched_eval_b2_stats"
                        ),
                        "cal_transformation": cal_trans,
                        "cal_factor": cal_fac,
                        "cal_condition": _cond_short_label(cal_trans, cal_fac),
                        "cal_neutral": c_neut,
                        "eval_transformation": eval_trans,
                        "eval_factor": eval_fac,
                        "eval_condition": _cond_short_label(eval_trans, eval_fac),
                        "eval_neutral": ed["neutral"],
                        "eval_severity_order": ed["severity_order"],
                        "is_matched_diagonal": is_matched,
                        "same_photometric_family": same_family,
                        "cal_threshold": c_thr,
                        "eval_matched_threshold": cal_info[eval_cond]["threshold"],
                        "threshold_gap_eval_minus_cal": cal_info[eval_cond]["threshold"] - c_thr,
                        "cal_normal_mean_score": c_mean,
                        "eval_normal_mean_score": e_norm_mean,
                        "normal_score_shift_eval_minus_cal": e_norm_mean - c_mean,
                        "fpr": bm["fpr"],
                        "recall": bm["recall"],
                        "precision": bm["precision"],
                        "f1_score": bm["f1_score"],
                        "FP": bm["FP"],
                        "FN": bm["FN"],
                        "TP": bm["TP"],
                        "TN": bm["TN"],
                        "fpr_increase_vs_matched": fpr_increase,
                        "recall_drop_vs_matched": recall_drop,
                        "fpr_exceeds_alpha": bool(bm["fpr"] > ALPHA + 1e-12),
                        "severe_fpr_gt_020": bool(bm["fpr"] > 0.20),
                        "recalibration_recommended": recal_needed,
                    })

    detailed_df = pd.DataFrame(detailed_rows)
    detailed_df.to_csv(out / "post_calibration_drift_matrix_detailed.csv", index=False)

    # Aggregated summary by regime (matched diagonal, neutral-calibrated -> perturbed, same-family off-diag, cross-family off-diag)
    regime_rows = []
    for (cat, method), g in detailed_df.groupby(["category", "method"], sort=True):
        regimes = {
            "matched_diagonal_perturbed": g[g["is_matched_diagonal"] & (~g["eval_neutral"])],
            "neutral_cal_to_perturbed_eval": g[(g["cal_transformation"] == "Brightness") & np.isclose(g["cal_factor"], 1.0) & (~g["eval_neutral"])],
            "same_family_off_diagonal": g[(~g["is_matched_diagonal"]) & g["same_photometric_family"]],
            "cross_family_off_diagonal": g[(~g["is_matched_diagonal"]) & (~g["same_photometric_family"])],
            "all_off_diagonal": g[~g["is_matched_diagonal"]],
        }
        for reg_name, sub in regimes.items():
            regime_rows.append({
                "category": cat,
                "method": method,
                "drift_regime": reg_name,
                "n_pairs": int(len(sub)),
                "fpr_mean": float(sub["fpr"].mean()),
                "fpr_median": float(sub["fpr"].median()),
                "fpr_max": float(sub["fpr"].max()),
                "recall_mean": float(sub["recall"].mean()),
                "recall_min": float(sub["recall"].min()),
                "f1_mean": float(sub["f1_score"].mean()),
                "frac_fpr_gt_alpha": float(sub["fpr_exceeds_alpha"].mean()),
                "frac_severe_fpr_gt_020": float(sub["severe_fpr_gt_020"].mean()),
                "frac_recalibration_recommended": float(sub["recalibration_recommended"].mean()),
            })
    regime_df = pd.DataFrame(regime_rows)
    regime_df.to_csv(out / "post_calibration_drift_summary_by_category.csv", index=False)

    global_regime_df = (
        regime_df.groupby(["method", "drift_regime"], as_index=False)
        .agg(
            fpr_mean=("fpr_mean", "mean"),
            fpr_max=("fpr_max", "max"),
            recall_mean=("recall_mean", "mean"),
            f1_mean=("f1_mean", "mean"),
            frac_fpr_gt_alpha=("frac_fpr_gt_alpha", "mean"),
            frac_severe_fpr_gt_020=("frac_severe_fpr_gt_020", "mean"),
            frac_recalibration_recommended=("frac_recalibration_recommended", "mean"),
        )
    )
    global_regime_df.to_csv(out / "post_calibration_drift_summary_global.csv", index=False)

    # Worst drift pairs table (top 30 by FPR increase / recall drop)
    worst_df = (
        detailed_df[~detailed_df["is_matched_diagonal"]]
        .sort_values(["fpr", "recall_drop_vs_matched"], ascending=[False, False])
        .head(40)
        .reset_index(drop=True)
    )
    worst_df.to_csv(out / "post_calibration_worst_drift_cases.csv", index=False)

    # Figures
    generated = []
    short_labels = [_cond_short_label(t, f) for t, f in cond_order_ref]

    # Fig 1 & 2: 25 x 25 FPR and Recall matrices for Vanilla+B3 across the 3 categories
    for metric, cmap_name, title, fname in [
        ("fpr", "YlOrRd", "Matrice de dérive post-calibration — FPR (Vanilla+B3)", "drift_matrix_fpr_vanilla_b3.png"),
        ("recall", "viridis", "Matrice de dérive post-calibration — Recall (Vanilla+B3)", "drift_matrix_recall_vanilla_b3.png"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.2))
        for ax, cat in zip(axes, CATEGORIES):
            sub = detailed_df[(detailed_df["category"] == cat) & (detailed_df["method"] == "Vanilla+B3")]
            piv = sub.pivot(index="cal_condition", columns="eval_condition", values=metric)
            piv = piv.reindex(index=short_labels, columns=short_labels)
            im = ax.imshow(piv.to_numpy(float), cmap=cmap_name, vmin=0.0, vmax=1.0, aspect="auto")
            ax.set_xticks(np.arange(len(short_labels)), short_labels, rotation=90, fontsize=6)
            ax.set_yticks(np.arange(len(short_labels)), short_labels, fontsize=6)
            ax.set_xlabel("Condition d'évaluation")
            if ax is axes[0]:
                ax.set_ylabel("Condition de calibration B3")
            ax.set_title(f"{cat.title()}")
            # Highlight diagonal
            ax.plot(np.arange(len(short_labels)), np.arange(len(short_labels)), color="cyan", lw=0.9, ls="--", alpha=0.8)
        fig.suptitle(f"{title} (diagonale cyan = régime apparié / échangeable)", fontsize=12.5)
        fig.subplots_adjust(left=0.05, right=0.915, top=0.89, bottom=0.17, wspace=0.22)
        cbar_ax = fig.add_axes([0.93, 0.17, 0.014, 0.72])
        fig.colorbar(im, cax=cbar_ax, label=metric.upper())
        p = fig_dir / fname
        fig.savefig(p, dpi=300)
        plt.close(fig)
        generated.append(p.name)

    # Fig 3: Global macro FPR 25x25 matrices for all 4 conformal methods
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 12.2))
    for ax, method in zip(axes.ravel(), CONFORMAL_METHODS):
        sub = detailed_df[detailed_df["method"] == method]
        piv = sub.groupby(["cal_condition", "eval_condition"])["fpr"].mean().unstack()
        piv = piv.reindex(index=short_labels, columns=short_labels)
        im = ax.imshow(piv.to_numpy(float), cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(np.arange(len(short_labels)), short_labels, rotation=90, fontsize=6)
        ax.set_yticks(np.arange(len(short_labels)), short_labels, fontsize=6)
        ax.set_xlabel("Condition d'évaluation")
        ax.set_ylabel("Condition de calibration B3")
        tag = "dérive pure" if method in ("Vanilla+B3", "Vanilla+B2-B+B3") else "seuil B3 dérivé (B2 aligné éval)"
        ax.set_title(f"{method} ({tag})")
        ax.plot(np.arange(len(short_labels)), np.arange(len(short_labels)), color="cyan", lw=0.9, ls="--", alpha=0.8)
    fig.suptitle("Matrices 25 × 25 de dérive post-calibration — Comparaison des 4 méthodes conformes (FPR)", fontsize=12.5)
    fig.subplots_adjust(left=0.07, right=0.89, top=0.92, bottom=0.09, hspace=0.34, wspace=0.24)
    cbar_ax = fig.add_axes([0.91, 0.12, 0.018, 0.76])
    fig.colorbar(im, cax=cbar_ax, label="FPR macro (3 catégories)")
    p = fig_dir / "drift_matrix_fpr_comparison_methods.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # Fig 4: Matched vs Neutral-calibrated vs Off-diagonal FPR & Recall summary
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    order_reg = [
        ("matched_diagonal_perturbed", "Apparié\n(diagonale)"),
        ("neutral_cal_to_perturbed_eval", "Calibré neutre\n→ perturbé"),
        ("same_family_off_diagonal", "Hors-diag.\nmême famille"),
        ("cross_family_off_diagonal", "Hors-diag.\nautre famille"),
    ]
    xr = np.arange(len(order_reg))
    w = 0.19
    for ax, col, ylabel, title in [
        (axes[0], "fpr_mean", "FPR moyen global", "Perte de contrôle du FPR sous dérive post-calibration"),
        (axes[1], "recall_mean", "Recall moyen global", "Impact sur le Recall sous dérive post-calibration"),
    ]:
        for idx_m, method in enumerate(CONFORMAL_METHODS):
            sub = global_regime_df[global_regime_df["method"] == method].set_index("drift_regime")
            vals = [float(sub.loc[r, col]) for r, _ in order_reg]
            ax.bar(xr + (idx_m - 1.5) * w, vals, width=w, color=METHOD_COLORS[method], label=method)
        if col == "fpr_mean":
            ax.axhline(ALPHA, color="crimson", ls="--", lw=1.4, label="α = 0,05")
        ax.set_xticks(xr, [lbl for _, lbl in order_reg], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7.6)
    fig.tight_layout()
    p = fig_dir / "drift_matched_vs_mismatched_summary.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # Fig 5: Normal score shift vs FPR (showing breakdown of exchangeability)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), sharey=True)
    for ax, cat in zip(axes, CATEGORIES):
        sub = detailed_df[(detailed_df["category"] == cat) & (detailed_df["method"] == "Vanilla+B3")]
        off = sub[~sub["is_matched_diagonal"]]
        diag = sub[sub["is_matched_diagonal"]]
        ax.scatter(
            off["normal_score_shift_eval_minus_cal"], off["fpr"],
            s=14, alpha=0.45, color="#1f77b4", label="Hors-diagonale (dérive)"
        )
        ax.scatter(
            diag["normal_score_shift_eval_minus_cal"], diag["fpr"],
            s=32, color="crimson", marker="D", zorder=5, label="Diagonale (apparié)"
        )
        ax.axhline(ALPHA, color="black", ls="--", lw=1.2, label="α = 0,05")
        ax.axvline(0.0, color="gray", ls=":", lw=1.1)
        ax.set_title(f"{cat.title()} (Vanilla+B3)")
        ax.set_xlabel("Décalage moyen des scores normaux (μ_éval − μ_cal)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("FPR empirique sur condition d'évaluation")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Rupture de l'échangeabilité : un décalage positif des scores normaux fait exploser le FPR", fontsize=11.8)
    fig.tight_layout()
    p = fig_dir / "drift_score_shift_vs_fpr.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    config = {
        "study": "post_calibration_drift",
        "status": "completed",
        "data_provenance": "reused_historical_target_b3_calibration_thresholds_and_paired_test_scores",
        "matrix_dimensions": "25 calibration conditions x 25 evaluation conditions = 625 pairs per (category, method)",
        "total_matrix_rows": int(len(detailed_df)),
        "seeds": [],
        "exchangeability_statement": (
            "La garantie marginale conforme P(S_new > q_hat_k) <= α repose de manière critique sur "
            "l'échangeabilité entre les images normales de calibration et les futures images normales. "
            "Lorsque l'éclairage dérive après la calibration (C_eval != C_cal), l'échangeabilité est "
            "rompue : un décalage positif des scores fait exploser le FPR (jusqu'à 100 % sur Bottle "
            "sous fort ombrage/luminosité), tandis qu'un décalage négatif rend le seuil excessivement "
            "haut et dégrade le Recall. B3 ne garantit PAS FPR <= α sous une dérive arbitraire et "
            "nécessite une recalibration dès que la condition photométrique change significativement."
        ),
        "b2_scope_distinction": (
            "Pour Vanilla+B3 et Vanilla+B2-B+B3 (sans statistiques de lot cible), la matrice mesure une "
            "dérive post-calibration pure. Pour Vanilla+B2-A+B3 et Vanilla+B2-C+B3, les scores test "
            "sauvegardés sous C_eval utilisent des statistiques target_b2 alignées sur C_eval : la "
            "matrice isole donc la dérive du seul seuil B3 à alignement B2 apparié. Tester des "
            "statistiques B2-A/C obsolètes (fit sur C_cal, appliquées à C_eval) nécessiterait une "
            "nouvelle passe d'inférence CNN/kNN non lancée ici."
        ),
        "recalibration_trigger_rule_diagnostic": "FPR > 0.15 ou chute de Recall > 0.15 par rapport au régime apparié.",
        "limitations": [
            "Les 25 conditions d'évaluation répètent les mêmes images test originales par catégorie.",
            "Pour B2-A+B3 et B2-C+B3, les statistiques B2 restent appariées à C_eval afin de réutiliser les scores existants sans recalcul CNN coûteux.",
        ],
        "outputs": {
            "detailed_csv": "post_calibration_drift_matrix_detailed.csv",
            "aggregated_by_category_csv": "post_calibration_drift_summary_by_category.csv",
            "aggregated_global_csv": "post_calibration_drift_summary_global.csv",
            "worst_cases_csv": "post_calibration_worst_drift_cases.csv",
            "figures": [f"figures/{f}" for f in generated],
        },
    }
    _write_json(out / "config.json", config)
    return {
        "output_dir": out,
        "detailed": detailed_df,
        "summary_by_category": regime_df,
        "summary_global": global_regime_df,
        "worst_cases": worst_df,
        "config": config,
    }
