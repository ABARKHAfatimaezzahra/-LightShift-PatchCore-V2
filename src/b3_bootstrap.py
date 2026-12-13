"""Paired, original-image clustered, stratified bootstrap validation for B3.

Key statistical design:
- Resampling unit: original MVTec AD test images, keeping all 25 (or 20
  perturbed) photometric transformations of a given image together as a single
  cluster. The 5,075 image-condition rows are NEVER treated as independent.
- Stratification: normal (label=0) and abnormal (label=1) test images are
  resampled independently with replacement within each category, guaranteeing
  that FPR, Recall, Precision, and F1-score remain well-defined in every
  replicate.
- Exact pairing: identical resampled image indices are applied simultaneously
  to both methods in each comparison pair.
- Scope of uncertainty: thresholds are fixed at their historical calibration
  values; this bootstrap quantifies finite test-set sampling uncertainty at
  fixed thresholds, NOT calibration-sample uncertainty (covered separately by
  the Beta analysis and QR4 subsampling).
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

from src.b3_sensitivity import METHOD_COLORS, load_saved_test_predictions
from src.config import ALPHA, CATEGORIES, RESULTS_DIR


DEFAULT_BOOTSTRAP_REPS = 5000
DEFAULT_BOOTSTRAP_SEED = 20261213

ALL_EIGHT_METHODS = (
    "Vanilla",
    "Vanilla+B3",
    "Vanilla+B2-A",
    "Vanilla+B2-A+B3",
    "Vanilla+B2-B",
    "Vanilla+B2-B+B3",
    "Vanilla+B2-C",
    "Vanilla+B2-C+B3",
)

METHOD_PRED_COLS = {
    "Vanilla": "vanilla_pred",
    "Vanilla+B3": "vanilla_b3_pred",
    "Vanilla+B2-A": "b2_a_pred",
    "Vanilla+B2-A+B3": "b2_a_b3_pred",
    "Vanilla+B2-B": "b2_b_pred",
    "Vanilla+B2-B+B3": "b2_b_b3_pred",
    "Vanilla+B2-C": "b2_c_pred",
    "Vanilla+B2-C+B3": "b2_c_b3_pred",
}

PRIMARY_PAIRS = (
    ("Vanilla", "Vanilla+B3"),
    ("Vanilla+B2-A", "Vanilla+B2-A+B3"),
    ("Vanilla+B2-B", "Vanilla+B2-B+B3"),
    ("Vanilla+B2-C", "Vanilla+B2-C+B3"),
)

SECONDARY_PAIRS = (
    ("Vanilla+B3", "Vanilla+B2-A+B3"),
)

METRICS_BOOT = ("fpr", "recall", "precision", "f1_score")


def _write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _extract_cluster_matrices(
    df: pd.DataFrame,
    scope: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int, int, int]:
    """Return (normal_pred_matrices, anomaly_pred_matrices, m_norm, m_anom, n_cond).

    Each matrix has shape (n_original_images, n_conditions) with entries in {0, 1}.
    """
    if scope == "photometric_shifts":
        sub = df[~df["neutral"]].copy()
    elif scope == "neutral_conditions":
        sub = df[df["neutral"]].copy()
    elif scope == "all_conditions":
        sub = df.copy()
    else:
        raise ValueError(f"Scope inconnu : {scope}")

    sub["cond_key"] = sub["transformation"].astype(str) + "|" + sub["factor"].astype(float).map(lambda x: f"{x:.8g}")
    conditions = sorted(sub["cond_key"].unique().tolist())
    norm_paths = sorted(sub.loc[sub["label"] == 0, "path"].astype(str).unique().tolist())
    anom_paths = sorted(sub.loc[sub["label"] == 1, "path"].astype(str).unique().tolist())

    norm_mats = {}
    anom_mats = {}
    for method in ALL_EIGHT_METHODS:
        pcol = METHOD_PRED_COLS[method]
        piv = sub.pivot(index="path", columns="cond_key", values=pcol).reindex(columns=conditions)
        norm_mats[method] = piv.loc[norm_paths].to_numpy(dtype=np.int16)
        anom_mats[method] = piv.loc[anom_paths].to_numpy(dtype=np.int16)
    return norm_mats, anom_mats, len(norm_paths), len(anom_paths), len(conditions)


def _macro_metrics_from_counts(
    fp: np.ndarray,
    tp: np.ndarray,
    m_norm: int,
    m_anom: int,
) -> dict[str, np.ndarray]:
    """Vectorized macro-over-conditions metrics from (B, K) FP and TP matrices."""
    fn = m_anom - tp
    fpr = (fp / float(m_norm)).mean(axis=-1)
    recall = (tp / float(m_anom)).mean(axis=-1)
    prec_den = tp + fp
    precision = np.where(prec_den > 0, tp / np.where(prec_den > 0, prec_den, 1), 0.0).mean(axis=-1)
    f1_den = 2 * tp + fp + fn
    f1 = np.where(f1_den > 0, (2 * tp) / np.where(f1_den > 0, f1_den, 1), 0.0).mean(axis=-1)
    return {
        "fpr": fpr,
        "recall": recall,
        "precision": precision,
        "f1_score": f1,
    }


def compute_category_clustered_bootstrap(
    df: pd.DataFrame,
    scope: str = "photometric_shifts",
    n_replicates: int = DEFAULT_BOOTSTRAP_REPS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    chunk_size: int = 1000,
) -> dict:
    """Run stratified original-image clustered paired bootstrap for one category."""
    if n_replicates < 100:
        raise ValueError("n_replicates doit être >= 100.")
    norm_mats, anom_mats, m_norm, m_anom, n_cond = _extract_cluster_matrices(df, scope)
    rng = np.random.default_rng(int(seed))

    # Exact point estimates (no resampling)
    observed = {}
    for method in ALL_EIGHT_METHODS:
        fp_obs = norm_mats[method].sum(axis=0, keepdims=True)
        tp_obs = anom_mats[method].sum(axis=0, keepdims=True)
        obs_m = _macro_metrics_from_counts(fp_obs, tp_obs, m_norm, m_anom)
        observed[method] = {k: float(v[0]) for k, v in obs_m.items()}

    # Bootstrap replicates in memory-safe chunks using identical indices across all 8 methods
    boot = {m: {k: np.empty(n_replicates, dtype=np.float64) for k in METRICS_BOOT} for m in ALL_EIGHT_METHODS}
    done = 0
    while done < n_replicates:
        b = min(chunk_size, n_replicates - done)
        # Multinomial weights per image cluster = exact stratified bootstrap with replacement!
        w_norm = rng.multinomial(m_norm, np.full(m_norm, 1.0 / m_norm), size=b)  # (b, m_norm)
        w_anom = rng.multinomial(m_anom, np.full(m_anom, 1.0 / m_anom), size=b)  # (b, m_anom)
        for method in ALL_EIGHT_METHODS:
            # (b, m_norm) @ (m_norm, n_cond) -> (b, n_cond)
            fp_b = w_norm @ norm_mats[method]
            tp_b = w_anom @ anom_mats[method]
            res = _macro_metrics_from_counts(fp_b, tp_b, m_norm, m_anom)
            for k in METRICS_BOOT:
                boot[method][k][done:done + b] = res[k]
        done += b

    return {
        "observed": observed,
        "replicates": boot,
        "m_norm": m_norm,
        "m_anom": m_anom,
        "n_conditions": n_cond,
        "n_replicates": int(n_replicates),
        "seed": int(seed),
    }


def _summarize_ci(observed: float, draws: np.ndarray) -> dict:
    q025, q50, q975 = [float(x) for x in np.quantile(draws, [0.025, 0.50, 0.975])]
    mean_b = float(np.mean(draws))
    se_b = float(np.std(draws, ddof=1))
    return {
        "observed": float(observed),
        "boot_mean": mean_b,
        "boot_median": q50,
        "boot_se": se_b,
        "boot_bias": mean_b - float(observed),
        "ci95_low": q025,
        "ci95_high": q975,
        "ci95_width": q975 - q025,
    }


def _summarize_paired_diff(obs_left: float, obs_right: float, draws_left: np.ndarray, draws_right: np.ndarray) -> dict:
    obs_diff = float(obs_right - obs_left)
    diffs = draws_right - draws_left
    base = _summarize_ci(obs_diff, diffs)
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    # Plus-one smoothed two-sided bootstrap p-value
    n_b = len(diffs)
    c_le = int(np.sum(diffs <= 0.0))
    c_ge = int(np.sum(diffs >= 0.0))
    two_sided_p = float(min(1.0, (2 * min(c_le, c_ge) + 1) / (n_b + 1)))
    excludes_zero = bool(base["ci95_low"] > 0.0 or base["ci95_high"] < 0.0)
    base.update({
        "observed_left": float(obs_left),
        "observed_right": float(obs_right),
        "prob_diff_gt_0": float(np.mean(diffs > 0.0)),
        "prob_diff_lt_0": float(np.mean(diffs < 0.0)),
        "two_sided_boot_pvalue": two_sided_p,
        "ci95_excludes_zero": excludes_zero,
    })
    return base


def _plot_bootstrap_figures(
    method_ci_df: pd.DataFrame,
    pair_diff_df: pd.DataFrame,
    global_pair_draws: dict,
    fig_dir: Path,
) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    # 1. Global 95% CIs for all 8 methods (FPR, Recall, F1) under photometric_shifts
    g_m = method_ci_df[(method_ci_df["scope"] == "photometric_shifts") & (method_ci_df["category"] == "global_macro")]
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.2), sharey=True)
    y_pos = np.arange(len(ALL_EIGHT_METHODS))
    for ax, metric, title in zip(
        axes,
        ("fpr", "recall", "f1_score"),
        ("FPR macro (IC 95 %)", "Recall macro (IC 95 %)", "F1-score macro (IC 95 %)"),
    ):
        sub = g_m[g_m["metric"] == metric].set_index("method").reindex(ALL_EIGHT_METHODS)
        obs = sub["observed"].to_numpy()
        lo = obs - sub["ci95_low"].to_numpy()
        hi = sub["ci95_high"].to_numpy() - obs
        colors = [METHOD_COLORS[m] for m in ALL_EIGHT_METHODS]
        for i, (m_name, o, l, h, col) in enumerate(zip(ALL_EIGHT_METHODS, obs, lo, hi, colors)):
            ax.errorbar(o, i, xerr=[[max(0.0, l)], [max(0.0, h)]], fmt="o", color=col, ecolor=col, capsize=4, lw=2.0, ms=6)
        if metric == "fpr":
            ax.axvline(ALPHA, color="crimson", ls="--", lw=1.4, label="α = 0,05")
            ax.legend(fontsize=8)
        ax.set_yticks(y_pos, ALL_EIGHT_METHODS, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(title)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Bootstrap apparié par grappes d'images (B = 5 000, seuils fixés) — IC 95 % globaux (20 perturbations)", fontsize=11.8)
    fig.tight_layout()
    p = fig_dir / "bootstrap_ci_metrics_global.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # 2. Global paired differences (Method+B3 minus Method) for the 4 primary pairs
    g_p = pair_diff_df[
        (pair_diff_df["scope"] == "photometric_shifts")
        & (pair_diff_df["category"] == "global_macro")
        & (pair_diff_df["pair_role"] == "primary_b3_pair")
    ]
    pair_labels = [f"{r} − {l}" for l, r in PRIMARY_PAIRS]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), sharey=True)
    yp = np.arange(len(PRIMARY_PAIRS))
    for ax, metric, title in zip(
        axes,
        ("fpr", "recall", "f1_score"),
        ("Δ FPR (avec B3 − sans B3)", "Δ Recall (avec B3 − sans B3)", "Δ F1-score (avec B3 − sans B3)"),
    ):
        sub = g_p[g_p["metric"] == metric].set_index("pair_label").reindex(pair_labels)
        obs = sub["observed"].to_numpy()
        lo = obs - sub["ci95_low"].to_numpy()
        hi = sub["ci95_high"].to_numpy() - obs
        for i, (pl, o, l, h, excl) in enumerate(zip(pair_labels, obs, lo, hi, sub["ci95_excludes_zero"])):
            col = "#1f77b4" if excl else "#7f7f7f"
            ax.errorbar(o, i, xerr=[[max(0.0, l)], [max(0.0, h)]], fmt="s", color=col, ecolor=col, capsize=5, lw=2.2, ms=6.5)
            ax.text(o, i + 0.30, f"{o:+.3f} [{o-l:+.3f}, {o+h:+.3f}]", ha="center", va="top", fontsize=7.6)
        ax.axvline(0.0, color="black", ls="--", lw=1.3)
        ax.set_yticks(yp, pair_labels, fontsize=8.5)
        ax.set_ylim(len(PRIMARY_PAIRS) - 0.35, -0.55)
        ax.margins(x=0.16)
        ax.set_title(title, pad=10)
        ax.set_xlabel("Différence appariée (IC 95 % percentile)")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Effet apparié de B3 — Différences globales avec IC 95 % (bleu : 0 hors IC ; gris : 0 inclus)", fontsize=11.5)
    fig.tight_layout()
    p = fig_dir / "bootstrap_paired_differences_global.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # 3. Paired differences by category (Bottle, Grid, Toothbrush) for ΔFPR and ΔF1
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 7.6), sharey=True)
    for row_idx, (metric, mtitle) in enumerate([("fpr", "Δ FPR"), ("f1_score", "Δ F1-score")]):
        for col_idx, cat in enumerate(CATEGORIES):
            ax = axes[row_idx, col_idx]
            sub = pair_diff_df[
                (pair_diff_df["scope"] == "photometric_shifts")
                & (pair_diff_df["category"] == cat)
                & (pair_diff_df["pair_role"] == "primary_b3_pair")
                & (pair_diff_df["metric"] == metric)
            ].set_index("pair_label").reindex(pair_labels)
            obs = sub["observed"].to_numpy()
            lo = obs - sub["ci95_low"].to_numpy()
            hi = sub["ci95_high"].to_numpy() - obs
            for i, (o, l, h, excl) in enumerate(zip(obs, lo, hi, sub["ci95_excludes_zero"])):
                col = "#2ca02c" if (metric == "f1_score" and o > 0 and excl) or (metric == "fpr" and o < 0 and excl) else ("crimson" if excl else "#7f7f7f")
                ax.errorbar(o, i, xerr=[[max(0.0, l)], [max(0.0, h)]], fmt="o", color=col, ecolor=col, capsize=4, lw=2.0, ms=5.5)
            ax.axvline(0.0, color="black", ls="--", lw=1.2)
            ax.set_yticks(yp, pair_labels, fontsize=8.2)
            ax.invert_yaxis()
            ax.set_title(f"{cat.title()} — {mtitle}")
            ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Différences appariées par catégorie (IC 95 % bootstrap par grappes d'images, B = 5 000)", fontsize=12)
    fig.tight_layout()
    p = fig_dir / "bootstrap_paired_differences_by_category.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # 4. Bootstrap distribution densities for ΔFPR and ΔF1 (global, 4 primary pairs)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    for ax, metric, title in zip(axes, ("fpr", "f1_score"), ("Distribution bootstrap de Δ FPR (global)", "Distribution bootstrap de Δ F1 (global)")):
        for (left, right), col in zip(PRIMARY_PAIRS, ("#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd")):
            draws = global_pair_draws[(left, right, metric)]
            ax.hist(draws, bins=45, density=True, alpha=0.40, color=col, label=f"{right} − {left}")
            ax.axvline(float(np.mean(draws)), color=col, lw=1.6)
        ax.axvline(0.0, color="black", ls="--", lw=1.4, label="Différence nulle (0)")
        ax.set_xlabel(f"Différence appariée ({metric})")
        ax.set_ylabel("Densité bootstrap")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    p = fig_dir / "bootstrap_distributions_density.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    return generated


def run_bootstrap_study(
    output_dir: Path | None = None,
    n_replicates: int = DEFAULT_BOOTSTRAP_REPS,
    base_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict:
    """Execute paired image-clustered stratified bootstrap across all categories and globally."""
    out = Path(output_dir or (RESULTS_DIR / "b3_extended" / "bootstrap"))
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"

    method_rows = []
    pair_rows = []
    global_pair_draws_shifted = {}
    seeds_by_scope_cat = {}

    all_pairs = [(l, r, "primary_b3_pair") for l, r in PRIMARY_PAIRS] + [
        (l, r, "secondary_b2a_contribution") for l, r in SECONDARY_PAIRS
    ]

    for s_idx, scope in enumerate(("photometric_shifts", "all_conditions", "neutral_conditions")):
        cat_results = {}
        for c_idx, cat in enumerate(CATEGORIES):
            seed = int(base_seed + s_idx * 100 + c_idx)
            seeds_by_scope_cat[f"{scope}:{cat}"] = seed
            df = load_saved_test_predictions(cat)
            res = compute_category_clustered_bootstrap(
                df, scope=scope, n_replicates=n_replicates, seed=seed
            )
            cat_results[cat] = res

            # Category method CIs
            for method in ALL_EIGHT_METHODS:
                for metric in METRICS_BOOT:
                    ci = _summarize_ci(res["observed"][method][metric], res["replicates"][method][metric])
                    method_rows.append({
                        "scope": scope,
                        "category": cat,
                        "method": method,
                        "metric": metric,
                        "n_normal_clusters": res["m_norm"],
                        "n_anomaly_clusters": res["m_anom"],
                        "n_conditions": res["n_conditions"],
                        "n_replicates": n_replicates,
                        "ci_type": "percentile_95",
                        "seed": seed,
                        **ci,
                    })

            # Category paired diffs
            for left, right, role in all_pairs:
                for metric in METRICS_BOOT:
                    diff_ci = _summarize_paired_diff(
                        res["observed"][left][metric],
                        res["observed"][right][metric],
                        res["replicates"][left][metric],
                        res["replicates"][right][metric],
                    )
                    pair_rows.append({
                        "scope": scope,
                        "category": cat,
                        "left_method": left,
                        "right_method": right,
                        "pair_label": f"{right} − {left}",
                        "pair_role": role,
                        "metric": metric,
                        "n_normal_clusters": res["m_norm"],
                        "n_anomaly_clusters": res["m_anom"],
                        "n_replicates": n_replicates,
                        "ci_type": "percentile_95",
                        "seed": seed,
                        **diff_ci,
                    })

        # Global equal-weight macro across the 3 independent category pools
        for method in ALL_EIGHT_METHODS:
            for metric in METRICS_BOOT:
                obs_g = float(np.mean([cat_results[c]["observed"][method][metric] for c in CATEGORIES]))
                draws_g = np.mean([cat_results[c]["replicates"][method][metric] for c in CATEGORIES], axis=0)
                ci = _summarize_ci(obs_g, draws_g)
                method_rows.append({
                    "scope": scope,
                    "category": "global_macro",
                    "method": method,
                    "metric": metric,
                    "n_normal_clusters": sum(cat_results[c]["m_norm"] for c in CATEGORIES),
                    "n_anomaly_clusters": sum(cat_results[c]["m_anom"] for c in CATEGORIES),
                    "n_conditions": cat_results[CATEGORIES[0]]["n_conditions"],
                    "n_replicates": n_replicates,
                    "ci_type": "percentile_95",
                    "seed": int(base_seed + s_idx * 100),
                    **ci,
                })

        for left, right, role in all_pairs:
            for metric in METRICS_BOOT:
                obs_l = float(np.mean([cat_results[c]["observed"][left][metric] for c in CATEGORIES]))
                obs_r = float(np.mean([cat_results[c]["observed"][right][metric] for c in CATEGORIES]))
                draws_l = np.mean([cat_results[c]["replicates"][left][metric] for c in CATEGORIES], axis=0)
                draws_r = np.mean([cat_results[c]["replicates"][right][metric] for c in CATEGORIES], axis=0)
                diff_ci = _summarize_paired_diff(obs_l, obs_r, draws_l, draws_r)
                pair_rows.append({
                    "scope": scope,
                    "category": "global_macro",
                    "left_method": left,
                    "right_method": right,
                    "pair_label": f"{right} − {left}",
                    "pair_role": role,
                    "metric": metric,
                    "n_normal_clusters": sum(cat_results[c]["m_norm"] for c in CATEGORIES),
                    "n_anomaly_clusters": sum(cat_results[c]["m_anom"] for c in CATEGORIES),
                    "n_replicates": n_replicates,
                    "ci_type": "percentile_95",
                    "seed": int(base_seed + s_idx * 100),
                    **diff_ci,
                })
                if scope == "photometric_shifts":
                    global_pair_draws_shifted[(left, right, metric)] = draws_r - draws_l

    method_ci_df = pd.DataFrame(method_rows)
    pair_diff_df = pd.DataFrame(pair_rows)
    method_ci_df.to_csv(out / "bootstrap_method_cis.csv", index=False)
    pair_diff_df.to_csv(out / "bootstrap_paired_differences.csv", index=False)

    # Compact primary summary table (photometric shifts, global + categories, primary pairs)
    primary_summary = pair_diff_df[
        (pair_diff_df["scope"] == "photometric_shifts") & (pair_diff_df["pair_role"] == "primary_b3_pair")
    ].copy().reset_index(drop=True)
    primary_summary.to_csv(out / "bootstrap_primary_pairs_perturbed_summary.csv", index=False)

    figures = _plot_bootstrap_figures(method_ci_df, pair_diff_df, global_pair_draws_shifted, fig_dir)

    config = {
        "study": "paired_clustered_bootstrap",
        "status": "completed",
        "data_provenance": "reused_historical_8_method_paired_test_predictions",
        "n_replicates": int(n_replicates),
        "base_seed": int(base_seed),
        "seeds_by_scope_category": seeds_by_scope_cat,
        "interval_type": "percentile_95_confidence_interval_[q2.5, q97.5]",
        "resampling_unit": (
            "Original test images clustered across all photometric conditions (53 normal + 150 anomaly = 203 images total; "
            "the 5,075 image-condition rows are NEVER treated as independent observations)."
        ),
        "stratification": "Stratified by (category, normal vs anomaly label) to preserve defined FPR/Recall/Precision/F1 in every replicate.",
        "pairing": "Exact same multinomial cluster weights applied simultaneously to all eight methods.",
        "primary_pairs": [{"left": l, "right": r} for l, r in PRIMARY_PAIRS],
        "secondary_pairs": [{"left": l, "right": r} for l, r in SECONDARY_PAIRS],
        "uncertainty_distinction": (
            "Ce bootstrap conditionne sur les seuils calibrés historiques fixes : il quantifie uniquement "
            "l'incertitude d'échantillonnage du jeu de test fini, et NON la variance liée au tirage de "
            "l'échantillon de calibration target_b3 (étudiée par la loi Beta et QR4)."
        ),
        "limitations": [
            "Effectifs de grappes normales modestes (Bottle=20, Grid=21, Toothbrush=12) : les intervalles percentiles sur petits échantillons peuvent sous-estimer légèrement la couverture nominale.",
            "Seuils et statistiques B2 fixés (conditionnels à la calibration historique) ; incertitude conjointe calibration+test non couverte par un seul bootstrap test.",
            "Multiplicité des comparaisons (4 paires × 3 catégories × 4 métriques) : ne pas conclure à une supériorité statistique universelle sans prudence.",
        ],
        "outputs": {
            "detailed_csv": "bootstrap_method_cis.csv",
            "paired_differences_csv": "bootstrap_paired_differences.csv",
            "aggregated_csv": "bootstrap_primary_pairs_perturbed_summary.csv",
            "figures": [f"figures/{f}" for f in figures],
        },
    }
    _write_json(out / "config.json", config)
    return {
        "output_dir": out,
        "method_cis": method_ci_df,
        "paired_differences": pair_diff_df,
        "primary_summary": primary_summary,
        "config": config,
    }
