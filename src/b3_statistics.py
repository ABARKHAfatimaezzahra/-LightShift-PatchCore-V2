"""Theoretical Beta analysis and Monte-Carlo validation for split-conformal B3.

Under i.i.d. (or exchangeable) normal calibration and test scores drawn from a
continuous distribution F with a fixed scoring function, and when the conformal
rank k = ceil((n + 1) * (1 - alpha)) satisfies k <= n, the conditional false
positive rate given the calibration sample D_cal is distributed exactly as:

    FPR_cond | D_cal = P(S_new > q_hat_k | D_cal) ~ Beta(a, b),
    where a = n + 1 - k  and  b = k.

Key theoretical distinctions enforced by this module:
- Marginal conformal risk: E[FPR_cond] = (n + 1 - k) / (n + 1) <= alpha.
- Conditional risk for one realized calibration sample: R ~ Beta(n + 1 - k, k).
- Finite-test empirical FPR on m i.i.d. normal test samples:
  FP | R ~ Binomial(m, R), so marginally FP ~ Beta-Binomial(m, a, b) and
  FPR_hat_m = FP / m.
- Infinite threshold regime (k > n, e.g., n < 19 at alpha = 0.05): the Beta
  distribution does NOT apply; the threshold is +inf and FPR_cond is
  identically 0 (degenerate at zero).
- Discrete / tied score distributions: the strict rule S_new > q_hat_k yields a
  conditional FPR stochastically dominated by Beta(n + 1 - k, k) (conservative).
"""

from __future__ import annotations

import json
import math
from numbers import Integral
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.b3_calibration import conformal_order_rank, conformal_threshold
from src.config import ALPHA, RESULTS_DIR


DEFAULT_BETA_SAMPLE_SIZES = (
    0, 1, 5, 10, 15, 18, 19, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500, 1000
)
DEFAULT_BETA_ALPHAS = (0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20)
DEFAULT_MC_SEED = 20261212
DEFAULT_MC_REPETITIONS = 20000


def _write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _clean_float(value) -> float | None:
    if value is None:
        return None
    f = float(value)
    return None if (math.isnan(f) or math.isinf(f)) else f


def minimum_finite_sample_size(alpha: float = ALPHA) -> int:
    """Return the smallest integer n >= 1 such that ceil((n + 1) * (1 - alpha)) <= n."""
    # Validate alpha via conformal_order_rank.
    conformal_order_rank(1, alpha)
    n = 1
    while conformal_order_rank(n, alpha) > n:
        n += 1
        if n > 10_000_000:
            raise RuntimeError("Alpha trop petit pour trouver une taille minimale raisonnable.")
    return n


def beta_conditional_fpr_summary(
    n: int,
    alpha: float = ALPHA,
    *,
    continuous_scores: bool = True,
    has_ties: bool = False,
) -> dict:
    """Compute exact Beta(n + 1 - k, k) statistics for conditional FPR.

    When k > n (infinite threshold), the Beta distribution is NOT applied and
    the regime is explicitly tagged as ``infinite_threshold_degenerate_zero``.
    When ``has_ties=True`` or ``continuous_scores=False``, the Beta parameters
    are reported only as a conservative upper stochastic bound, not an exact law.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 0:
        raise ValueError("n doit être un entier positif ou nul.")

    k = conformal_order_rank(int(n), alpha)
    alpha_f = float(alpha)

    if k > int(n):
        return {
            "n": int(n),
            "alpha": alpha_f,
            "rank_k": int(k),
            "threshold_is_infinite": True,
            "beta_applicable": False,
            "regime": "infinite_threshold_degenerate_zero",
            "beta_a": None,
            "beta_b": None,
            "marginal_conformal_bound": 0.0,
            "mean": 0.0,
            "variance": 0.0,
            "std": 0.0,
            "median": 0.0,
            "q025": 0.0,
            "q05": 0.0,
            "q25": 0.0,
            "q75": 0.0,
            "q95": 0.0,
            "q975": 0.0,
            "iqr": 0.0,
            "ci95_width": 0.0,
            "prob_exceed_alpha": 0.0,
            "continuous_assumption_met": bool(continuous_scores and not has_ties),
            "note": (
                f"k={k} > n={n}: seuil conforme = +inf, FPR conditionnel identiquement nul; "
                "la loi Beta ne s'applique pas."
            ),
        }

    a = int(n) + 1 - int(k)
    b = int(k)
    dist = stats.beta(a, b)
    q025, q05, q25, median, q75, q95, q975 = [
        float(dist.ppf(p)) for p in (0.025, 0.05, 0.25, 0.50, 0.75, 0.95, 0.975)
    ]
    mean = a / (a + b)
    variance = (a * b) / (((a + b) ** 2) * (a + b + 1))
    std = math.sqrt(variance)
    prob_exceed = float(dist.sf(alpha_f))
    exact = bool(continuous_scores and not has_ties)
    regime = "beta_exact_continuous" if exact else "beta_upper_bound_with_ties"
    note = (
        f"Loi exacte Beta({a}, {b}) sous hypothèses i.i.d., scores continus et fonction de scoring fixée."
        if exact
        else (
            f"Présence d'ex æquo / scores discrets : la règle stricte score > seuil est conservative "
            f"(FPR conditionnel stochastiquement dominé par Beta({a}, {b}))."
        )
    )

    return {
        "n": int(n),
        "alpha": alpha_f,
        "rank_k": int(k),
        "threshold_is_infinite": False,
        "beta_applicable": exact,
        "regime": regime,
        "beta_a": a,
        "beta_b": b,
        "marginal_conformal_bound": float(mean),
        "mean": float(mean),
        "variance": float(variance),
        "std": float(std),
        "median": median,
        "q025": q025,
        "q05": q05,
        "q25": q25,
        "q75": q75,
        "q95": q95,
        "q975": q975,
        "iqr": q75 - q25,
        "ci95_width": q975 - q025,
        "prob_exceed_alpha": prob_exceed,
        "continuous_assumption_met": exact,
        "note": note,
    }


def beta_binomial_finite_test_summary(
    n_cal: int,
    m_test_normal: int,
    alpha: float = ALPHA,
) -> dict:
    """Exact marginal distribution of empirical FPR on m_test_normal i.i.d. normal test images.

    Under exchangeability and continuous scores, given a finite calibration size n_cal
    with k <= n_cal, the number of false positives FP on m_test_normal independent
    normal test images follows Beta-Binomial(m_test_normal, a, b) where a = n_cal + 1 - k,
    b = k.
    """
    if isinstance(m_test_normal, (bool, np.bool_)) or not isinstance(m_test_normal, Integral) or m_test_normal <= 0:
        raise ValueError("m_test_normal doit être un entier strictement positif.")
    base = beta_conditional_fpr_summary(n_cal, alpha)
    m = int(m_test_normal)
    if base["threshold_is_infinite"]:
        return {
            "n_cal": int(n_cal),
            "m_test_normal": m,
            "alpha": float(alpha),
            "rank_k": base["rank_k"],
            "threshold_is_infinite": True,
            "expected_fpr": 0.0,
            "std_empirical_fpr": 0.0,
            "prob_empirical_fpr_gt_alpha": 0.0,
            "prob_zero_fp": 1.0,
            "q95_empirical_fpr": 0.0,
            "q975_empirical_fpr": 0.0,
            "fpr_resolution_step": 1.0 / m,
        }

    a, b = int(base["beta_a"]), int(base["beta_b"])
    bb = stats.betabinom(m, a, b)
    ks = np.arange(0, m + 1)
    pmf = bb.pmf(ks)
    fpr_vals = ks / m
    mean_fpr = float(np.sum(fpr_vals * pmf))
    var_fpr = float(np.sum(((fpr_vals - mean_fpr) ** 2) * pmf))
    prob_gt_alpha = float(np.sum(pmf[fpr_vals > float(alpha) + 1e-12]))
    return {
        "n_cal": int(n_cal),
        "m_test_normal": m,
        "alpha": float(alpha),
        "rank_k": int(base["rank_k"]),
        "threshold_is_infinite": False,
        "beta_a": a,
        "beta_b": b,
        "expected_fpr": mean_fpr,
        "std_empirical_fpr": math.sqrt(max(0.0, var_fpr)),
        "prob_empirical_fpr_gt_alpha": prob_gt_alpha,
        "prob_zero_fp": float(pmf[0]),
        "q95_empirical_fpr": float(bb.ppf(0.95) / m),
        "q975_empirical_fpr": float(bb.ppf(0.975) / m),
        "fpr_resolution_step": 1.0 / m,
    }


def _plot_beta_figures(
    summary_alpha05: pd.DataFrame,
    finite_test_df: pd.DataFrame,
    fig_dir: Path,
) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    valid = summary_alpha05[~summary_alpha05["threshold_is_infinite"]].copy()

    # 1. Beta PDF curves
    pdf_ns = [19, 20, 30, 50, 100, 200, 500]
    x = np.linspace(0.0, 0.25, 1000)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    cmap = plt.cm.viridis(np.linspace(0.08, 0.92, len(pdf_ns)))
    for color, n in zip(cmap, pdf_ns):
        row = valid[valid["n"] == n].iloc[0]
        a, b = int(row["beta_a"]), int(row["beta_b"])
        y = stats.beta.pdf(x, a, b)
        label = f"n={n} (k={int(row['rank_k'])}, Beta({a},{b}))"
        if n == 19:
            label += " [Toothbrush]"
        elif n == 50:
            label += " [Bottle/Grid]"
        lw = 2.4 if n in (19, 50) else 1.5
        ax.plot(x, y, color=color, lw=lw, label=label)
    ax.axvline(ALPHA, color="crimson", ls="--", lw=1.6, label=f"α = {ALPHA:.2f}")
    ax.set_xlim(0.0, 0.22)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("FPR conditionnel  P(S_new > q̂_k | D_cal)")
    ax.set_ylabel("Densité de probabilité Beta(n+1-k, k)")
    ax.set_title("Densité théorique du FPR conditionnel selon la taille de calibration n (α = 0,05)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, frameon=True)
    fig.tight_layout()
    p = fig_dir / "beta_pdf_curves.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # 2. Beta CDF curves
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for color, n in zip(cmap, pdf_ns):
        row = valid[valid["n"] == n].iloc[0]
        a, b = int(row["beta_a"]), int(row["beta_b"])
        y = stats.beta.cdf(x, a, b)
        label = f"n={n} (P(FPR>α)={row['prob_exceed_alpha']:.1%})"
        lw = 2.4 if n in (19, 50) else 1.5
        ax.plot(x, y, color=color, lw=lw, label=label)
    ax.axvline(ALPHA, color="crimson", ls="--", lw=1.6, label=f"α = {ALPHA:.2f}")
    ax.axhline(0.95, color="gray", ls=":", lw=1.2, label="Quantile 95 %")
    ax.set_xlim(0.0, 0.22)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Seuil de FPR conditionnel r")
    ax.set_ylabel("Fonction de répartition P(FPR_cond ≤ r)")
    ax.set_title("Fonctions de répartition (CDF) du FPR conditionnel Beta(n+1-k, k) (α = 0,05)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right", frameon=True)
    fig.tight_layout()
    p = fig_dir / "beta_cdf_curves.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # 3. Uncertainty vs n (dense grid 19..500)
    dense_n = np.arange(19, 501)
    dense_rows = [beta_conditional_fpr_summary(int(n), ALPHA) for n in dense_n]
    dense_df = pd.DataFrame(dense_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(dense_df["n"], dense_df["std"], color="#1f77b4", lw=1.8, label="Écart-type σ(FPR_cond)")
    axes[0].plot(dense_df["n"], dense_df["ci95_width"], color="#ff7f0e", lw=1.8, label="Largeur IC 95 % (q97,5 - q2,5)")
    for n_mark, tag, col in [(19, "n=19 (Toothbrush)", "crimson"), (50, "n=50 (Bottle/Grid)", "darkgreen")]:
        axes[0].axvline(n_mark, color=col, ls="--", lw=1.2, label=tag)
    axes[0].set_xlabel("Taille de calibration n")
    axes[0].set_ylabel("Dispersion du FPR conditionnel")
    axes[0].set_title("Décroissance de l'incertitude conditionnelle avec n")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].fill_between(
        dense_df["n"], dense_df["q025"], dense_df["q975"],
        color="#1f77b4", alpha=0.18, label="Intervalle théorique 95 % [q2,5 ; q97,5]"
    )
    axes[1].plot(dense_df["n"], dense_df["q95"], color="#d62728", ls="-.", lw=1.3, label="Quantile 95 %")
    axes[1].plot(dense_df["n"], dense_df["mean"], color="#1f77b4", lw=1.8, label="Espérance E[FPR_cond] = (n+1-k)/(n+1)")
    axes[1].plot(dense_df["n"], dense_df["median"], color="#2ca02c", ls=":", lw=1.5, label="Médiane")
    axes[1].axhline(ALPHA, color="black", ls="--", lw=1.2, label="α = 0,05")
    axes[1].set_xlabel("Taille de calibration n")
    axes[1].set_ylabel("FPR conditionnel")
    axes[1].set_title("Quantiles théoriques Beta(n+1-k, k) en fonction de n")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p = fig_dir / "uncertainty_vs_n.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # 4. Probability of exceeding alpha vs n (sawtooth behavior of discrete rank k)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(dense_df["n"], dense_df["prob_exceed_alpha"], color="#8c564b", lw=1.6,
            label="P(FPR_cond > α) sous Beta(n+1-k, k)")
    for n_mark, tag, col in [(19, "n=19 (Toothbrush)", "crimson"), (50, "n=50 (Bottle/Grid)", "darkgreen")]:
        val = float(dense_df.loc[dense_df["n"] == n_mark, "prob_exceed_alpha"].iloc[0])
        ax.scatter([n_mark], [val], color=col, s=55, zorder=5)
        ax.annotate(
            f"{tag}: {val:.1%}", (n_mark, val),
            xytext=(10, 8 if n_mark == 19 else -16), textcoords="offset points",
            fontsize=8.5, color=col, fontweight="bold",
        )
    ax.axhline(0.50, color="gray", ls=":", lw=1.0, label="50 % (référence asymptotique symétrique)")
    ax.set_xlabel("Taille de calibration n (n ≥ 19 pour α = 0,05)")
    ax.set_ylabel("P(FPR_cond > 0,05)")
    ax.set_title("Probabilité théorique que le FPR conditionnel dépasse α = 0,05 (effet dents de scie du rang discret k)")
    ax.set_ylim(0.0, 0.55)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    p = fig_dir / "prob_exceed_alpha_vs_n.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # 5. Theoretical conditional FPR intervals (selected n + real categories + Beta-Binomial note)
    sel_ns = [19, 20, 25, 30, 40, 50, 100, 200, 500, 1000]
    sub = valid[valid["n"].isin(sel_ns)].sort_values("n")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x_pos = np.arange(len(sub))
    y_mean = sub["mean"].to_numpy()
    y_lo = y_mean - sub["q025"].to_numpy()
    y_hi = sub["q975"].to_numpy() - y_mean
    colors = ["crimson" if n == 19 else ("darkgreen" if n == 50 else "#1f77b4") for n in sub["n"]]
    for i, (xp, ym, lo, hi, col, q95) in enumerate(zip(x_pos, y_mean, y_lo, y_hi, colors, sub["q95"])):
        ax.errorbar(xp, ym, yerr=[[lo], [hi]], fmt="o", color=col, ecolor=col, capsize=5, lw=2.0, ms=6)
        ax.scatter([xp], [q95], marker="_", color="black", s=90, zorder=5)
    ax.axhline(ALPHA, color="crimson", ls="--", lw=1.4, label="α = 0,05 (borne marginale cible)")
    ax.scatter([], [], marker="_", color="black", s=90, label="Quantile 95 %")
    ax.errorbar([], [], yerr=[[0], [0]], fmt="o", color="crimson", label="n = 19 (Toothbrush)")
    ax.errorbar([], [], yerr=[[0], [0]], fmt="o", color="darkgreen", label="n = 50 (Bottle / Grid)")
    ax.errorbar([], [], yerr=[[0], [0]], fmt="o", color="#1f77b4", label="Autres tailles théoriques (IC 95 %)")
    ax.set_xticks(x_pos, [f"n={int(n)}\n(k={int(k)})" for n, k in zip(sub["n"], sub["rank_k"])], fontsize=8.5)
    ax.set_ylabel("FPR conditionnel (Beta(n+1-k, k))")
    ax.set_title("Intervalles théoriques à 95 % [q2,5 ; q97,5] et espérance du FPR conditionnel (α = 0,05)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    p = fig_dir / "conditional_fpr_intervals.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    return generated


def run_beta_analysis(
    output_dir: Path | None = None,
    sample_sizes: tuple[int, ...] = DEFAULT_BETA_SAMPLE_SIZES,
    alphas: tuple[float, ...] = DEFAULT_BETA_ALPHAS,
) -> dict:
    """Run complete theoretical Beta and Beta-Binomial conditional FPR analysis."""
    out = Path(output_dir or (RESULTS_DIR / "b3_extended" / "beta_analysis"))
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"

    # Detailed table across all (n, alpha)
    detailed_rows = []
    for alpha in alphas:
        for n in sample_sizes:
            detailed_rows.append(beta_conditional_fpr_summary(n, alpha))
    detailed_df = pd.DataFrame(detailed_rows)
    detailed_df.to_csv(out / "beta_detailed_grid.csv", index=False)

    # Primary alpha=0.05 summary table
    summary_alpha05 = detailed_df[np.isclose(detailed_df["alpha"], ALPHA)].copy().reset_index(drop=True)
    summary_alpha05.to_csv(out / "beta_summary_alpha005.csv", index=False)

    # Real project category configurations + Beta-Binomial finite-test predictive distribution
    category_configs = [
        ("bottle", 50, 20),
        ("grid", 50, 21),
        ("toothbrush", 19, 12),
    ]
    finite_rows = []
    for category, n_cal, m_norm in category_configs:
        for alpha in (0.05, 0.10):
            rec = beta_binomial_finite_test_summary(n_cal, m_norm, alpha)
            rec["category"] = category
            beta_rec = beta_conditional_fpr_summary(n_cal, alpha)
            rec["conditional_fpr_mean"] = beta_rec["mean"]
            rec["conditional_fpr_std"] = beta_rec["std"]
            rec["conditional_fpr_q95"] = beta_rec["q95"]
            rec["conditional_fpr_q975"] = beta_rec["q975"]
            rec["prob_conditional_fpr_gt_alpha"] = beta_rec["prob_exceed_alpha"]
            finite_rows.append(rec)
    finite_df = pd.DataFrame(finite_rows)
    finite_df.to_csv(out / "beta_binomial_finite_test_summary.csv", index=False)

    # Minimum finite sample sizes per alpha
    min_n_table = pd.DataFrame([
        {
            "alpha": float(a),
            "min_n_finite_threshold": minimum_finite_sample_size(a),
            "rank_at_min_n": conformal_order_rank(minimum_finite_sample_size(a), a),
            "marginal_bound_at_min_n": (
                minimum_finite_sample_size(a) + 1 - conformal_order_rank(minimum_finite_sample_size(a), a)
            ) / (minimum_finite_sample_size(a) + 1),
        }
        for a in alphas
    ])
    min_n_table.to_csv(out / "min_sample_size_by_alpha.csv", index=False)

    figures = _plot_beta_figures(summary_alpha05, finite_df, fig_dir)

    config = {
        "study": "beta_analysis",
        "status": "completed",
        "data_provenance": "exact_analytical_mathematical_derivation",
        "primary_alpha": ALPHA,
        "alphas": [float(a) for a in alphas],
        "sample_sizes": [int(n) for n in sample_sizes],
        "seeds": [],
        "assumptions": [
            "Calibration scores and future normal test scores are i.i.d. (or exchangeable).",
            "Score distribution is continuous (probability of ties equals 0).",
            "Scoring function is fixed prior to split-conformal calibration.",
            "Finite threshold condition holds: k = ceil((n + 1) * (1 - alpha)) <= n.",
        ],
        "special_cases": {
            "infinite_threshold": "When k > n (e.g., n < 19 at alpha = 0.05), threshold is +inf, FPR_cond = 0 identically, and Beta law is NOT applied.",
            "ties": "Under discrete or tied scores with strict decision score > threshold, conditional FPR is stochastically dominated by Beta(n+1-k, k) (conservative).",
        },
        "risk_distinctions": {
            "marginal_conformal_risk": "E[FPR_cond] = (n + 1 - k) / (n + 1) <= alpha, averaged over both calibration draw and a fresh normal test draw.",
            "conditional_risk_given_calibration": "R(D_cal) = P(S_new > q_hat_k | D_cal) ~ Beta(n + 1 - k, k), random across calibration draws.",
            "finite_test_empirical_fpr": "FPR_hat_m = (1/m) * Binomial(m, R(D_cal)) on m i.i.d. normal test images; marginally Beta-Binomial(m, n+1-k, k) / m.",
        },
        "limitations": [
            "Exact Beta distribution requires exchangeability and continuity; real MVTec AD lighting shifts or train/test normal mismatch can violate exchangeability.",
            "Does not account for repeated evaluations of the same physical test images across 25 photometric conditions.",
        ],
        "outputs": {
            "detailed_csv": "beta_detailed_grid.csv",
            "aggregated_csv": "beta_summary_alpha005.csv",
            "finite_test_csv": "beta_binomial_finite_test_summary.csv",
            "min_sample_size_csv": "min_sample_size_by_alpha.csv",
            "figures": [f"figures/{name}" for name in figures],
        },
    }
    _write_json(out / "config.json", config)
    return {
        "output_dir": out,
        "detailed": detailed_df,
        "summary_alpha05": summary_alpha05,
        "finite_test": finite_df,
        "min_n": min_n_table,
        "config": config,
    }


def _sample_distribution(rng: np.random.Generator, dist_name: str, shape: tuple[int, ...]) -> np.ndarray:
    if dist_name == "normal_0_1":
        return rng.standard_normal(size=shape)
    if dist_name == "exponential_1":
        return rng.exponential(scale=1.0, size=shape)
    if dist_name == "lognormal_0_0p5":
        return rng.lognormal(mean=0.0, sigma=0.5, size=shape)
    if dist_name == "discrete_rounded_1dp":
        return np.round(rng.standard_normal(size=shape), 1)
    raise ValueError(f"Distribution simulée inconnue : {dist_name}")


def _true_tail_prob(dist_name: str, thresholds: np.ndarray) -> np.ndarray:
    """Analytical P(S_new > threshold) for each simulated continuous or discrete distribution."""
    out = np.zeros_like(thresholds, dtype=np.float64)
    finite = np.isfinite(thresholds)
    t = thresholds[finite]
    if dist_name == "normal_0_1":
        out[finite] = stats.norm.sf(t)
    elif dist_name == "exponential_1":
        out[finite] = stats.expon.sf(t)
    elif dist_name == "lognormal_0_0p5":
        out[finite] = stats.lognorm.sf(t, s=0.5)
    elif dist_name == "discrete_rounded_1dp":
        # Rounded to nearest 0.1: S_round > t iff S_raw > t + 0.05 (continuous boundary)
        out[finite] = stats.norm.sf(t + 0.05)
    else:
        raise ValueError(f"Distribution simulée inconnue : {dist_name}")
    return out


def simulate_conformal_monte_carlo(
    n: int,
    alpha: float = ALPHA,
    repetitions: int = DEFAULT_MC_REPETITIONS,
    *,
    distribution: str = "normal_0_1",
    seed: int = DEFAULT_MC_SEED,
    finite_test_m: int | None = None,
) -> tuple[dict, np.ndarray, np.ndarray | None]:
    """Run vectorized reproducible Monte-Carlo verification of split-conformal B3."""
    if repetitions < 100:
        raise ValueError("repetitions doit être >= 100.")
    rng = np.random.default_rng(int(seed))
    k = conformal_order_rank(int(n), alpha)
    is_discrete = distribution.startswith("discrete_")
    theory = beta_conditional_fpr_summary(
        int(n), alpha, continuous_scores=not is_discrete, has_ties=is_discrete
    )

    if k > int(n) or int(n) == 0:
        cond_fprs = np.zeros(repetitions, dtype=np.float64)
        marginal_indicators = np.zeros(repetitions, dtype=np.float64)
        finite_fprs = np.zeros(repetitions, dtype=np.float64) if finite_test_m else None
        ks_stat, ks_pval = 0.0, 1.0
    else:
        # Draw calibration samples + 1 independent test draw for marginal check
        cal = _sample_distribution(rng, distribution, (repetitions, int(n)))
        test_single = _sample_distribution(rng, distribution, (repetitions,))
        thresholds = np.partition(cal, k - 1, axis=1)[:, k - 1]
        cond_fprs = _true_tail_prob(distribution, thresholds)
        marginal_indicators = (test_single > thresholds).astype(np.float64)

        if finite_test_m is not None:
            # Binomial(m, cond_fpr) is exact for m i.i.d. test normal samples given threshold
            fp_counts = rng.binomial(int(finite_test_m), np.clip(cond_fprs, 0.0, 1.0))
            finite_fprs = fp_counts / float(finite_test_m)
        else:
            finite_fprs = None

        a, b = int(theory["beta_a"]), int(theory["beta_b"])
        ks_res = stats.kstest(cond_fprs, "beta", args=(a, b))
        ks_stat, ks_pval = float(ks_res.statistic), float(ks_res.pvalue)

    mc_marginal_fpr = float(np.mean(marginal_indicators))
    mc_marginal_se = math.sqrt(mc_marginal_fpr * (1.0 - mc_marginal_fpr) / repetitions)

    row = {
        "data_provenance": "synthetic_monte_carlo_simulation",
        "distribution": distribution,
        "is_continuous": not is_discrete,
        "n": int(n),
        "alpha": float(alpha),
        "rank_k": int(k),
        "threshold_is_infinite": bool(k > int(n)),
        "repetitions": int(repetitions),
        "seed": int(seed),
        "theoretical_marginal_bound": theory["marginal_conformal_bound"],
        "mc_marginal_fpr_single_test": mc_marginal_fpr,
        "mc_marginal_fpr_se": mc_marginal_se,
        "mc_cond_fpr_mean": float(np.mean(cond_fprs)),
        "theory_beta_mean": theory["mean"],
        "mc_cond_fpr_std": float(np.std(cond_fprs, ddof=1)),
        "theory_beta_std": theory["std"],
        "mc_cond_fpr_median": float(np.median(cond_fprs)),
        "theory_beta_median": theory["median"],
        "mc_cond_fpr_q025": float(np.quantile(cond_fprs, 0.025)),
        "theory_beta_q025": theory["q025"],
        "mc_cond_fpr_q95": float(np.quantile(cond_fprs, 0.95)),
        "theory_beta_q95": theory["q95"],
        "mc_cond_fpr_q975": float(np.quantile(cond_fprs, 0.975)),
        "theory_beta_q975": theory["q975"],
        "mc_prob_cond_exceed_alpha": float(np.mean(cond_fprs > float(alpha) + 1e-12)),
        "theory_prob_cond_exceed_alpha": theory["prob_exceed_alpha"],
        "ks_stat_vs_beta": ks_stat,
        "ks_pvalue_vs_beta": ks_pval,
        "finite_test_m": int(finite_test_m) if finite_test_m is not None else None,
        "mc_finite_test_fpr_mean": float(np.mean(finite_fprs)) if finite_fprs is not None else None,
        "mc_finite_test_fpr_std": float(np.std(finite_fprs, ddof=1)) if finite_fprs is not None else None,
        "mc_finite_test_prob_exceed_alpha": (
            float(np.mean(finite_fprs > float(alpha) + 1e-12)) if finite_fprs is not None else None
        ),
    }
    return row, cond_fprs, finite_fprs


def run_monte_carlo_study(
    output_dir: Path | None = None,
    repetitions: int = DEFAULT_MC_REPETITIONS,
    base_seed: int = DEFAULT_MC_SEED,
) -> dict:
    """Run full Monte-Carlo validation suite and generate publication-grade figures."""
    out = Path(output_dir or (RESULTS_DIR / "b3_extended" / "monte_carlo"))
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    saved_cond = {}
    saved_finite = {}
    seed_offset = 0

    # 1. Core sample sizes at alpha=0.05 (Normal(0,1))
    core_configs = [
        (5, 0.05, "normal_0_1", None),
        (10, 0.05, "normal_0_1", None),
        (19, 0.05, "normal_0_1", 12),   # Toothbrush-like (n=19, m=12)
        (20, 0.05, "normal_0_1", 20),
        (30, 0.05, "normal_0_1", 20),
        (50, 0.05, "normal_0_1", 20),   # Bottle-like (n=50, m=20)
        (50, 0.05, "normal_0_1", 21),   # Grid-like (n=50, m=21)
        (100, 0.05, "normal_0_1", None),
        (200, 0.05, "normal_0_1", None),
    ]
    # 2. Distribution-free invariance + discrete/ties conservatism at n=50, alpha=0.05
    dist_configs = [
        (50, 0.05, "exponential_1", None),
        (50, 0.05, "lognormal_0_0p5", None),
        (50, 0.05, "discrete_rounded_1dp", None),
        (19, 0.05, "exponential_1", None),
    ]
    # 3. Multiple alpha levels at n=19 and n=50
    alpha_configs = [
        (50, 0.01, "normal_0_1", None),
        (50, 0.025, "normal_0_1", None),
        (50, 0.10, "normal_0_1", None),
        (50, 0.20, "normal_0_1", None),
        (19, 0.10, "normal_0_1", None),
        (19, 0.20, "normal_0_1", None),
    ]

    all_configs = core_configs + dist_configs + alpha_configs
    seeds_used = []
    for n, alpha, dist_name, m_test in all_configs:
        seed = int(base_seed + seed_offset)
        seed_offset += 1
        seeds_used.append(seed)
        row, cond_fprs, finite_fprs = simulate_conformal_monte_carlo(
            n, alpha, repetitions, distribution=dist_name, seed=seed, finite_test_m=m_test
        )
        rows.append(row)
        key = (n, alpha, dist_name, m_test)
        if key in {
            (19, 0.05, "normal_0_1", 12),
            (50, 0.05, "normal_0_1", 20),
            (100, 0.05, "normal_0_1", None),
            (200, 0.05, "normal_0_1", None),
            (50, 0.05, "discrete_rounded_1dp", None),
        }:
            saved_cond[key] = cond_fprs
            if finite_fprs is not None:
                saved_finite[key] = finite_fprs

    detailed_df = pd.DataFrame(rows)
    detailed_df.to_csv(out / "monte_carlo_detailed.csv", index=False)

    agg_df = detailed_df[
        (detailed_df["distribution"] == "normal_0_1")
        & np.isclose(detailed_df["alpha"], ALPHA)
    ].drop_duplicates(subset=["n"]).sort_values("n").reset_index(drop=True)
    agg_df.to_csv(out / "monte_carlo_summary_alpha005.csv", index=False)

    # Figures
    generated = []

    # Fig 1: Histogram of MC conditional FPR vs exact Beta PDF
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    panel_specs = [
        ((19, 0.05, "normal_0_1", 12), "n = 19, k = 19 (Toothbrush-like)"),
        ((50, 0.05, "normal_0_1", 20), "n = 50, k = 49 (Bottle/Grid-like)"),
        ((100, 0.05, "normal_0_1", None), "n = 100, k = 96"),
        ((200, 0.05, "normal_0_1", None), "n = 200, k = 191"),
    ]
    for ax, (key, title) in zip(axes.ravel(), panel_specs):
        n_val = key[0]
        samples = saved_cond[key]
        k = conformal_order_rank(n_val, ALPHA)
        a, b = n_val + 1 - k, k
        x_max = min(0.30, max(0.12, float(np.quantile(samples, 0.995)) * 1.15))
        x = np.linspace(0, x_max, 500)
        ax.hist(samples, bins=55, range=(0, x_max), density=True, alpha=0.55,
                color="#4c78a8", edgecolor="white", linewidth=0.3,
                label=f"Monte-Carlo ({repetitions:,} rép.)")
        ax.plot(x, stats.beta.pdf(x, a, b), color="crimson", lw=2.2,
                label=f"Beta({a}, {b}) théorique")
        ax.axvline(ALPHA, color="black", ls="--", lw=1.3, label="α = 0,05")
        row = detailed_df[
            (detailed_df["n"] == n_val)
            & np.isclose(detailed_df["alpha"], ALPHA)
            & (detailed_df["distribution"] == "normal_0_1")
        ].iloc[0]
        ax.set_title(f"{title}\nKS = {row['ks_stat_vs_beta']:.4f} (p = {row['ks_pvalue_vs_beta']:.3f})")
        ax.set_xlabel("FPR conditionnel")
        ax.set_ylabel("Densité")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Simulation Monte-Carlo (données synthétiques) vs Loi Beta théorique (α = 0,05)", fontsize=12.5)
    fig.tight_layout()
    p = fig_dir / "mc_conditional_fpr_vs_beta.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # Fig 2: Marginal FPR MC vs Conformal Bound across n and alpha
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    x_pos = np.arange(len(agg_df))
    axes[0].errorbar(
        x_pos, agg_df["mc_marginal_fpr_single_test"],
        yerr=1.96 * agg_df["mc_marginal_fpr_se"],
        fmt="o", color="#1f77b4", capsize=4, label="FPR marginal MC ± IC 95 %"
    )
    axes[0].plot(
        x_pos, agg_df["theoretical_marginal_bound"],
        marker="s", color="crimson", lw=1.8, label="Borne théorique (n+1-k)/(n+1)"
    )
    axes[0].axhline(ALPHA, color="black", ls="--", lw=1.3, label="α = 0,05")
    axes[0].set_xticks(x_pos, [f"n={int(n)}" for n in agg_df["n"]])
    axes[0].set_ylabel("FPR marginal")
    axes[0].set_title("Validation du FPR marginal selon n (α = 0,05, synthétique)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    sub_a = detailed_df[
        (detailed_df["n"] == 50) & (detailed_df["distribution"] == "normal_0_1")
    ].drop_duplicates(subset=["alpha"]).sort_values("alpha")
    xa = np.arange(len(sub_a))
    axes[1].errorbar(
        xa, sub_a["mc_marginal_fpr_single_test"],
        yerr=1.96 * sub_a["mc_marginal_fpr_se"],
        fmt="o", color="#2ca02c", capsize=4, label="FPR marginal MC ± IC 95 %"
    )
    axes[1].plot(xa, sub_a["theoretical_marginal_bound"], marker="s", color="crimson", lw=1.8, label="Borne (n+1-k)/(n+1)")
    axes[1].plot(xa, sub_a["alpha"], ls="--", color="black", lw=1.3, label="Cible α")
    axes[1].set_xticks(xa, [f"α={a:g}" for a in sub_a["alpha"]])
    axes[1].set_ylabel("FPR marginal")
    axes[1].set_title("Validation du FPR marginal selon α (n = 50, synthétique)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p = fig_dir / "mc_marginal_fpr_vs_bound.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # Fig 3: Finite test-set variability (Toothbrush n=19, m=12 vs Bottle n=50, m=20)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    for ax, key, title in [
        (axes[0], (19, 0.05, "normal_0_1", 12), "Régime Toothbrush simulé (n=19, m_test_normal=12)"),
        (axes[1], (50, 0.05, "normal_0_1", 20), "Régime Bottle simulé (n=50, m_test_normal=20)"),
    ]:
        n_val, _, _, m_val = key
        fin = saved_finite[key]
        cond = saved_cond[key]
        ks = np.arange(0, m_val + 1)
        counts = np.array([np.mean(np.isclose(fin, k_i / m_val)) for k_i in ks])
        bb_theo = stats.betabinom.pmf(ks, m_val, n_val + 1 - conformal_order_rank(n_val, ALPHA), conformal_order_rank(n_val, ALPHA))
        max_k = min(m_val, 8)
        x_k = ks[:max_k + 1] / m_val
        width = 0.36 / m_val
        ax.bar(x_k - width / 2, counts[:max_k + 1], width=width, color="#4c78a8", alpha=0.8, label="MC empirique (20k rép.)")
        ax.bar(x_k + width / 2, bb_theo[:max_k + 1], width=width, color="#f58518", alpha=0.8, label="Beta-Binomial théorique")
        ax.axvline(ALPHA, color="crimson", ls="--", lw=1.4, label="α = 0,05")
        ax.set_xlabel("FPR empirique observé sur m images normales (FP / m)")
        ax.set_ylabel("Probabilité")
        ax.set_title(f"{title}\nP(FPR_emp > 0,05) = {np.mean(fin > 0.05 + 1e-12):.1%} | P(FPR_cond > 0,05) = {np.mean(cond > 0.05):.1%}")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Incertitude cumulée : calibration finie (n) + test fini (m) — Simulation synthétique", fontsize=12)
    fig.tight_layout()
    p = fig_dir / "mc_finite_test_variability.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    # Fig 4: Q-Q plot validation + discrete/ties conservative dominance
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    probs = np.linspace(0.01, 0.99, 99)
    for key, label, col in [
        ((19, 0.05, "normal_0_1", 12), "n=19 continu (Normal)", "crimson"),
        ((50, 0.05, "normal_0_1", 20), "n=50 continu (Normal)", "#1f77b4"),
        ((50, 0.05, "discrete_rounded_1dp", None), "n=50 discret (ex æquo)", "#2ca02c"),
    ]:
        n_val = key[0]
        k = conformal_order_rank(n_val, ALPHA)
        theo_q = stats.beta.ppf(probs, n_val + 1 - k, k)
        emp_q = np.quantile(saved_cond[key], probs)
        axes[0].plot(theo_q, emp_q, lw=1.8, color=col, label=label)
    lim = max(axes[0].get_xlim()[1], axes[0].get_ylim()[1])
    axes[0].plot([0, lim], [0, lim], color="black", ls="--", lw=1.1, label="Identité y = x")
    axes[0].set_xlabel("Quantiles théoriques Beta(n+1-k, k)")
    axes[0].set_ylabel("Quantiles empiriques Monte-Carlo")
    axes[0].set_title("Q-Q plot : exactitude continue vs conservatisme avec ex æquo")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    # Distribution-free bar chart at n=50, alpha=0.05
    dist_sub = detailed_df[
        (detailed_df["n"] == 50) & np.isclose(detailed_df["alpha"], ALPHA) & (detailed_df["finite_test_m"].isna() | (detailed_df["finite_test_m"] == 20))
    ].drop_duplicates(subset=["distribution"])
    xd = np.arange(len(dist_sub))
    axes[1].bar(xd, dist_sub["mc_cond_fpr_mean"], color=["#1f77b4", "#ff7f0e", "#9467bd", "#2ca02c"], alpha=0.85)
    axes[1].axhline(2.0 / 51.0, color="crimson", ls="--", lw=1.5, label=f"Borne théorique 2/51 = {2/51:.4f}")
    axes[1].axhline(ALPHA, color="black", ls=":", lw=1.3, label="α = 0,05")
    axes[1].set_xticks(xd, dist_sub["distribution"], rotation=18, ha="right", fontsize=8.5)
    axes[1].set_ylabel("E[FPR conditionnel] simulé")
    axes[1].set_title("Invariance à la loi continue (distribution-free) et ex æquo (n=50)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p = fig_dir / "mc_qq_beta_validation.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    generated.append(p.name)

    config = {
        "study": "monte_carlo",
        "status": "completed",
        "data_provenance": "synthetic_monte_carlo_simulation",
        "warning_not_real_mvtec": (
            "Ces résultats proviennent exclusivement de simulations statistiques synthétiques "
            "sous échangeabilité exacte ; ils ne représentent pas des mesures industrielles MVTec AD."
        ),
        "repetitions": int(repetitions),
        "base_seed": int(base_seed),
        "seeds": seeds_used,
        "distributions_tested": ["normal_0_1", "exponential_1", "lognormal_0_0p5", "discrete_rounded_1dp"],
        "limitations": [
            "Simulations i.i.d. idéalisées destinées à vérifier la théorie conforme ; les images industrielles peuvent présenter des dérives résiduelles ou des structures de dépendance.",
        ],
        "outputs": {
            "detailed_csv": "monte_carlo_detailed.csv",
            "aggregated_csv": "monte_carlo_summary_alpha005.csv",
            "figures": [f"figures/{name}" for name in generated],
        },
    }
    _write_json(out / "config.json", config)
    return {
        "output_dir": out,
        "detailed": detailed_df,
        "summary": agg_df,
        "config": config,
    }
