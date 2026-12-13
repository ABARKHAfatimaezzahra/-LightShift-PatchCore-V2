"""Factorial ablations, paired clustered bootstrap, B1-extended B3 checks, and figures.

Implements Sections 16, 17, 18, and 19 of the B1 finalisation protocol:
- Controlled factorial ablations isolating B1, B2-A/B/C, B3, and interaction effects.
- Paired, original-image clustered, normal/abnormal stratified bootstrap (B = 5,000
  replicates by default) across all 16 configurations and pre-registered contrasts,
  with Holm-Bonferroni multiplicity correction for confirmatory comparisons.
- Selective empirical B3 Extended reuse on B1 scoring functions (sample-size
  sensitivity, alpha sensitivity, Toothbrush diagnostic, 25x25 post-calibration drift)
  strictly separated from historical ``results/b3_extended/``.
- Reproducible 300-dpi publication figures with explicit scope/aggregation annotations.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.b1_sixteen_pipeline import METHOD_FACTORS, SCOPES, SIXTEEN_METHODS
from src.b1_source_calibration import atomic_write_csv, atomic_write_json
from src.b3_bootstrap import _macro_metrics_from_counts, _summarize_ci
from src.b3_calibration import conformal_order_rank, conformal_predict, conformal_threshold
from src.config import ALPHA, CATEGORIES, RESULTS_DIR

DEFAULT_BOOT_REPS = 5000
DEFAULT_BOOT_SEED = 20261214
BOOT_METRICS = ("fpr", "recall", "precision", "f1_score")

# Pre-registered primary confirmatory contrasts (distinguished from exploratory contrasts)
PRIMARY_ABLATION_CONTRASTS = (
    ("Vanilla", "B1", "B1_effect_no_alignment_no_B3"),
    ("Vanilla+B3", "B1+B3", "B1_effect_with_B3"),
    ("Vanilla+B2-A", "B1+B2-A", "B1_effect_with_B2A_no_B3"),
    ("Vanilla+B2-A+B3", "B1+B2-A+B3", "B1_effect_with_B2A_B3"),
    ("B1", "B1+B3", "B3_effect_on_B1"),
    ("B1+B2-A", "B1+B2-A+B3", "B3_effect_on_B1_B2A"),
    ("B1+B3", "B1+B2-A+B3", "B2A_effect_on_B1_B3"),
    ("Vanilla+B2-A+B3", "B1+B3", "B1_B3_vs_Vanilla_B2A_B3_zero_b2_budget"),
)

SECONDARY_ABLATION_CONTRASTS = (
    ("Vanilla+B2-B", "B1+B2-B", "B1_effect_with_B2B_no_B3"),
    ("Vanilla+B2-C", "B1+B2-C", "B1_effect_with_B2C_no_B3"),
    ("Vanilla+B2-B+B3", "B1+B2-B+B3", "B1_effect_with_B2B_B3"),
    ("Vanilla+B2-C+B3", "B1+B2-C+B3", "B1_effect_with_B2C_B3"),
    ("B1+B2-B", "B1+B2-B+B3", "B3_effect_on_B1_B2B"),
    ("B1+B2-C", "B1+B2-C+B3", "B3_effect_on_B1_B2C"),
    ("B1", "B1+B2-A", "B2A_effect_on_B1_no_B3"),
    ("B1", "B1+B2-B", "B2B_effect_on_B1_no_B3"),
    ("B1", "B1+B2-C", "B2C_effect_on_B1_no_B3"),
    ("B1+B3", "B1+B2-B+B3", "B2B_effect_on_B1_B3"),
    ("B1+B3", "B1+B2-C+B3", "B2C_effect_on_B1_B3"),
)


def compute_factorial_ablations(
    summary_global: pd.DataFrame,
    summary_by_category: pd.DataFrame,
    output_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute B1, B2, B3, and interaction ablation tables across all scopes."""
    ablation_metrics = ("fpr", "recall", "precision", "f1_score", "image_auroc", "average_precision", "pixel_auroc", "aupro")

    def _diff_row(scope: str, category: str, block: str, label: str, base_m: str, cand_m: str, lookup: dict) -> dict:
        b = lookup[base_m]
        c = lookup[cand_m]
        row = {
            "scope": scope,
            "category": category,
            "ablation_block": block,
            "contrast_label": label,
            "baseline_method": base_m,
            "candidate_method": cand_m,
        }
        for m in ablation_metrics:
            row[f"base_{m}"] = float(b[m])
            row[f"cand_{m}"] = float(c[m])
            row[f"delta_{m}"] = float(c[m]) - float(b[m])
        return row

    rows = []
    interaction_rows = []

    def _process_slice(scope: str, category: str, df_slice: pd.DataFrame) -> None:
        lookup = {row["method"]: row for _, row in df_slice.iterrows()}
        if not set(SIXTEEN_METHODS).issubset(lookup):
            return
        # 1. Apport de B1 (8 pairs)
        for align in ("None", "B2-A", "B2-B", "B2-C"):
            for use_b3 in (False, True):
                v_m = "Vanilla" + (f"+{align}" if align != "None" else "") + ("+B3" if use_b3 else "")
                b_m = "B1" + (f"+{align}" if align != "None" else "") + ("+B3" if use_b3 else "")
                rows.append(_diff_row(scope, category, "B1_contribution", f"{b_m} - {v_m}", v_m, b_m, lookup))

        # 2. Apport de B2 (12 pairs)
        for bank in ("Vanilla", "B1"):
            for use_b3 in (False, True):
                base_m = bank + ("+B3" if use_b3 else "")
                for align in ("B2-A", "B2-B", "B2-C"):
                    cand_m = f"{bank}+{align}" + ("+B3" if use_b3 else "")
                    rows.append(_diff_row(scope, category, "B2_contribution", f"{cand_m} - {base_m}", base_m, cand_m, lookup))

        # 3. Apport de B3 (8 pairs)
        for bank in ("Vanilla", "B1"):
            for align in ("None", "B2-A", "B2-B", "B2-C"):
                base_m = bank + (f"+{align}" if align != "None" else "")
                cand_m = base_m + "+B3"
                rows.append(_diff_row(scope, category, "B3_contribution", f"{cand_m} - {base_m}", base_m, cand_m, lookup))

        # 4. Interactions (difference-in-differences): B1xB2, B1xB3, B2xB3, B1xB2xB3
        for align in ("B2-A", "B2-B", "B2-C"):
            # B1 x B2 without B3: (B1+align - B1) - (Vanilla+align - Vanilla)
            rec_b1_b2 = {"scope": scope, "category": category, "interaction": f"B1 x {align} (no B3)"}
            # B1 x B2 with B3: (B1+align+B3 - B1+B3) - (Vanilla+align+B3 - Vanilla+B3)
            rec_b1_b2_b3 = {"scope": scope, "category": category, "interaction": f"B1 x {align} (with B3)"}
            # B2 x B3 on B1: (B1+align+B3 - B1+align) - (B1+B3 - B1)
            rec_b2_b3_on_b1 = {"scope": scope, "category": category, "interaction": f"{align} x B3 (on B1)"}
            # Three-way B1 x B2 x B3
            rec_3way = {"scope": scope, "category": category, "interaction": f"B1 x {align} x B3"}
            for m in ablation_metrics:
                d_b1_b2_no = (float(lookup[f"B1+{align}"][m]) - float(lookup["B1"][m])) - (
                    float(lookup[f"Vanilla+{align}"][m]) - float(lookup["Vanilla"][m])
                )
                d_b1_b2_yes = (float(lookup[f"B1+{align}+B3"][m]) - float(lookup["B1+B3"][m])) - (
                    float(lookup[f"Vanilla+{align}+B3"][m]) - float(lookup["Vanilla+B3"][m])
                )
                d_b2_b3_b1 = (float(lookup[f"B1+{align}+B3"][m]) - float(lookup[f"B1+{align}"][m])) - (
                    float(lookup["B1+B3"][m]) - float(lookup["B1"][m])
                )
                rec_b1_b2[f"did_{m}"] = d_b1_b2_no
                rec_b1_b2_b3[f"did_{m}"] = d_b1_b2_yes
                rec_b2_b3_on_b1[f"did_{m}"] = d_b2_b3_b1
                rec_3way[f"did_{m}"] = d_b1_b2_yes - d_b1_b2_no
            interaction_rows.extend([rec_b1_b2, rec_b1_b2_b3, rec_b2_b3_on_b1, rec_3way])

        # B1 x B3 without B2
        rec_b1_b3 = {"scope": scope, "category": category, "interaction": "B1 x B3 (no B2)"}
        for m in ablation_metrics:
            rec_b1_b3[f"did_{m}"] = (float(lookup["B1+B3"][m]) - float(lookup["B1"][m])) - (
                float(lookup["Vanilla+B3"][m]) - float(lookup["Vanilla"][m])
            )
        interaction_rows.append(rec_b1_b3)

    for scope in SCOPES:
        g_slice = summary_global[summary_global["scope"] == scope]
        if not g_slice.empty:
            _process_slice(scope, "global_macro", g_slice)
        for cat in CATEGORIES:
            c_slice = summary_by_category[
                (summary_by_category["scope"] == scope) & (summary_by_category["category"] == cat)
            ]
            if not c_slice.empty:
                _process_slice(scope, cat, c_slice)

    ablation_df = pd.DataFrame(rows)
    interactions_df = pd.DataFrame(interaction_rows)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        atomic_write_csv(out / "factorial_ablations.csv", ablation_df)
        atomic_write_csv(out / "factorial_interactions.csv", interactions_df)
    return {"ablations": ablation_df, "interactions": interactions_df}


def _holm_bonferroni(pvalues: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni multiplicity adjustment."""
    m = len(pvalues)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvalues), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank_0, (orig_idx, pval) in enumerate(indexed):
        val = min(1.0, float(pval) * (m - rank_0))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def _paired_two_sided_pvalue(draws: np.ndarray) -> float:
    p_le = (np.sum(draws <= 0.0) + 1.0) / (len(draws) + 1.0)
    p_ge = (np.sum(draws >= 0.0) + 1.0) / (len(draws) + 1.0)
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def run_sixteen_method_bootstrap(
    predictions_long: pd.DataFrame,
    *,
    output_dir: Path | None = None,
    n_replicates: int = DEFAULT_BOOT_REPS,
    seed: int = DEFAULT_BOOT_SEED,
    scopes: Sequence[str] = ("photometric_shifts", "all_conditions", "neutral_conditions"),
    chunk_size: int = 1000,
) -> dict[str, pd.DataFrame]:
    """Run paired original-image clustered stratified bootstrap across all 16 methods."""
    if n_replicates < 100:
        raise ValueError("n_replicates doit être >= 100.")

    method_ci_rows = []
    contrast_rows = []
    interaction_boot_rows = []

    # Principal factorial interactions evaluated on the exact same paired bootstrap replicates
    interaction_specs = [
        ("B1 x B3 (no B2)", "primary_interaction",
         lambda m, k: (m["B1+B3"][k] - m["B1"][k]) - (m["Vanilla+B3"][k] - m["Vanilla"][k])),
        ("B1 x B2-A (no B3)", "primary_interaction",
         lambda m, k: (m["B1+B2-A"][k] - m["B1"][k]) - (m["Vanilla+B2-A"][k] - m["Vanilla"][k])),
        ("B1 x B2-A (with B3)", "primary_interaction",
         lambda m, k: (m["B1+B2-A+B3"][k] - m["B1+B3"][k]) - (m["Vanilla+B2-A+B3"][k] - m["Vanilla+B3"][k])),
        ("B2-A x B3 (on B1)", "primary_interaction",
         lambda m, k: (m["B1+B2-A+B3"][k] - m["B1+B2-A"][k]) - (m["B1+B3"][k] - m["B1"][k])),
        ("B1 x B2-A x B3", "primary_interaction",
         lambda m, k: ((m["B1+B2-A+B3"][k] - m["B1+B3"][k]) - (m["Vanilla+B2-A+B3"][k] - m["Vanilla+B3"][k]))
         - ((m["B1+B2-A"][k] - m["B1"][k]) - (m["Vanilla+B2-A"][k] - m["Vanilla"][k]))),
        ("B1 x B2-B (with B3)", "secondary_interaction",
         lambda m, k: (m["B1+B2-B+B3"][k] - m["B1+B3"][k]) - (m["Vanilla+B2-B+B3"][k] - m["Vanilla+B3"][k])),
        ("B1 x B2-C (with B3)", "secondary_interaction",
         lambda m, k: (m["B1+B2-C+B3"][k] - m["B1+B3"][k]) - (m["Vanilla+B2-C+B3"][k] - m["Vanilla+B3"][k])),
    ]

    for scope_idx, scope in enumerate(scopes):
        if scope == "photometric_shifts":
            sub_scope = predictions_long[~predictions_long["neutral"].astype(bool)].copy()
        elif scope == "neutral_conditions":
            sub_scope = predictions_long[predictions_long["neutral"].astype(bool)].copy()
        elif scope == "all_conditions":
            sub_scope = predictions_long.copy()
        else:
            raise ValueError(f"Scope inconnu : {scope}")

        cat_boot = {}
        cat_obs = {}
        for cat_idx, cat in enumerate(CATEGORIES):
            cat_df = sub_scope[sub_scope["category"] == cat]
            conditions = sorted(cat_df["condition_slug"].astype(str).unique().tolist())
            norm_paths = sorted(cat_df.loc[cat_df["label"] == 0, "path"].astype(str).unique().tolist())
            anom_paths = sorted(cat_df.loc[cat_df["label"] == 1, "path"].astype(str).unique().tolist())
            m_norm, m_anom = len(norm_paths), len(anom_paths)

            norm_mats = {}
            anom_mats = {}
            for method in SIXTEEN_METHODS:
                mdf = cat_df[cat_df["method"] == method]
                piv = mdf.pivot(index="path", columns="condition_slug", values="prediction").reindex(columns=conditions)
                norm_mats[method] = piv.loc[norm_paths].to_numpy(dtype=np.int16)
                anom_mats[method] = piv.loc[anom_paths].to_numpy(dtype=np.int16)

            rng = np.random.default_rng(int(seed) + scope_idx * 100 + cat_idx)
            obs_c = {}
            for method in SIXTEEN_METHODS:
                res_o = _macro_metrics_from_counts(
                    norm_mats[method].sum(axis=0, keepdims=True),
                    anom_mats[method].sum(axis=0, keepdims=True),
                    m_norm,
                    m_anom,
                )
                obs_c[method] = {k: float(v[0]) for k, v in res_o.items()}

            boot_c = {
                m: {k: np.empty(n_replicates, dtype=np.float64) for k in BOOT_METRICS}
                for m in SIXTEEN_METHODS
            }
            done = 0
            while done < n_replicates:
                b = min(chunk_size, n_replicates - done)
                w_norm = rng.multinomial(m_norm, np.full(m_norm, 1.0 / m_norm), size=b)
                w_anom = rng.multinomial(m_anom, np.full(m_anom, 1.0 / m_anom), size=b)
                for method in SIXTEEN_METHODS:
                    res_b = _macro_metrics_from_counts(
                        w_norm @ norm_mats[method],
                        w_anom @ anom_mats[method],
                        m_norm,
                        m_anom,
                    )
                    for k in BOOT_METRICS:
                        boot_c[method][k][done:done + b] = res_b[k]
                done += b

            cat_boot[cat] = boot_c
            cat_obs[cat] = obs_c

            for method in SIXTEEN_METHODS:
                for metric in BOOT_METRICS:
                    ci = _summarize_ci(obs_c[method][metric], boot_c[method][metric])
                    method_ci_rows.append({
                        "scope": scope,
                        "category": cat,
                        "method": method,
                        "metric": metric,
                        **ci,
                        "n_replicates": int(n_replicates),
                        "ci_type": "percentile_95_clustered_stratified",
                    })

        # Global macro across the 3 categories (equal weight)
        global_obs = {
            m: {k: float(np.mean([cat_obs[c][m][k] for c in CATEGORIES])) for k in BOOT_METRICS}
            for m in SIXTEEN_METHODS
        }
        global_boot = {
            m: {k: np.mean([cat_boot[c][m][k] for c in CATEGORIES], axis=0) for k in BOOT_METRICS}
            for m in SIXTEEN_METHODS
        }

        for method in SIXTEEN_METHODS:
            for metric in BOOT_METRICS:
                ci = _summarize_ci(global_obs[method][metric], global_boot[method][metric])
                method_ci_rows.append({
                    "scope": scope,
                    "category": "global_macro",
                    "method": method,
                    "metric": metric,
                    **ci,
                    "n_replicates": int(n_replicates),
                    "ci_type": "percentile_95_clustered_stratified",
                })

        # Paired contrasts (global + per category)
        all_contrasts = [
            (*c, "primary_confirmatory") for c in PRIMARY_ABLATION_CONTRASTS
        ] + [
            (*c, "secondary_exploratory") for c in SECONDARY_ABLATION_CONTRASTS
        ]
        for target_label, obs_map, boot_map in (
            [("global_macro", global_obs, global_boot)]
            + [(cat, cat_obs[cat], cat_boot[cat]) for cat in CATEGORIES]
        ):
            for metric in BOOT_METRICS:
                primary_indices = []
                primary_pvals = []
                for left_m, right_m, contrast_id, role in all_contrasts:
                    obs_diff = obs_map[right_m][metric] - obs_map[left_m][metric]
                    draw_diff = boot_map[right_m][metric] - boot_map[left_m][metric]
                    ci = _summarize_ci(obs_diff, draw_diff)
                    pval = _paired_two_sided_pvalue(draw_diff)
                    row = {
                        "scope": scope,
                        "category": target_label,
                        "contrast_id": contrast_id,
                        "contrast_role": role,
                        "left_method": left_m,
                        "right_method": right_m,
                        "diff_definition": f"{right_m} - {left_m}",
                        "metric": metric,
                        **ci,
                        "ci95_excludes_zero": bool(ci["ci95_low"] > 0.0 or ci["ci95_high"] < 0.0),
                        "two_sided_boot_pvalue": pval,
                        "holm_adjusted_pvalue": np.nan,
                        "n_replicates": int(n_replicates),
                    }
                    if role == "primary_confirmatory":
                        primary_indices.append(len(contrast_rows))
                        primary_pvals.append(pval)
                    contrast_rows.append(row)

                # Apply Holm-Bonferroni correction across the primary confirmatory family
                adj_pvals = _holm_bonferroni(primary_pvals)
                for row_idx, adj_p in zip(primary_indices, adj_pvals):
                    contrast_rows[row_idx]["holm_adjusted_pvalue"] = adj_p

                # Principal factorial interactions with paired bootstrap CIs & Holm-Bonferroni
                int_primary_idx = []
                int_primary_pvals = []
                for int_name, int_role, fn in interaction_specs:
                    obs_did = float(fn(obs_map, metric))
                    draw_did = fn(boot_map, metric)
                    ci_i = _summarize_ci(obs_did, draw_did)
                    pval_i = _paired_two_sided_pvalue(draw_did)
                    row_i = {
                        "scope": scope,
                        "category": target_label,
                        "interaction": int_name,
                        "interaction_role": int_role,
                        "metric": metric,
                        **ci_i,
                        "ci95_excludes_zero": bool(ci_i["ci95_low"] > 0.0 or ci_i["ci95_high"] < 0.0),
                        "two_sided_boot_pvalue": pval_i,
                        "holm_adjusted_pvalue": np.nan,
                        "n_replicates": int(n_replicates),
                    }
                    if int_role == "primary_interaction":
                        int_primary_idx.append(len(interaction_boot_rows))
                        int_primary_pvals.append(pval_i)
                    interaction_boot_rows.append(row_i)
                for r_idx, adj_p in zip(int_primary_idx, _holm_bonferroni(int_primary_pvals)):
                    interaction_boot_rows[r_idx]["holm_adjusted_pvalue"] = adj_p

    method_cis_df = pd.DataFrame(method_ci_rows)
    contrasts_df = pd.DataFrame(contrast_rows)
    interactions_boot_df = pd.DataFrame(interaction_boot_rows)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        atomic_write_csv(out / "bootstrap_16_methods_cis.csv", method_cis_df)
        atomic_write_csv(out / "bootstrap_paired_contrasts.csv", contrasts_df)
        atomic_write_csv(out / "bootstrap_interactions.csv", interactions_boot_df)
        atomic_write_json(out / "bootstrap_config.json", {
            "n_replicates": int(n_replicates),
            "seed": int(seed),
            "scopes": list(scopes),
            "resampling_unit": "original_mvtec_test_image_cluster",
            "stratification": "category x (normal vs abnormal)",
            "pvalue_method": "paired_two_sided_bootstrap_with_plus_one_continuity_correction",
            "multiplicity_adjustment": (
                "Step-down Holm-Bonferroni across pre-registered primary_confirmatory contrasts "
                "(8 contrasts) and separately across primary_interaction terms (5 interactions) "
                "per (scope, category, metric)"
            ),
            "uncertainty_scope_note": (
                "Bootstrap intervals capture finite test-set sampling uncertainty at fixed calibrated "
                "thresholds; they do NOT capture calibration-sample variance or memory-bank construction variance. "
                "A 95% CI containing zero is NOT proof of statistical equivalence."
            ),
        })
    return {"method_cis": method_cis_df, "contrasts": contrasts_df, "interactions": interactions_boot_df}


def run_b1_extended_b3_empirical_analysis(
    *,
    b1_cal_root: Path,
    b1_eval_root: Path,
    output_dir: Path,
    alpha_grid: Sequence[float] = (0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20),
    sample_sizes: Sequence[int] = (0, 1, 5, 10, 19, 20, 30, 40, 50),
    subsample_seeds: Sequence[int] = (42, 101, 202, 303, 404, 505, 606, 707, 808, 909),
) -> dict:
    """Offline empirical reuse of B3 Extended analyses on saved B1 calibration/test scores.

    Computes ONLY empirical studies that depend on the new B1 scoring functions
    (zero extra CNN passes; Beta theory and Monte-Carlo simulations are explicitly
    referenced from ``results/b3_extended/`` without duplication).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    from scipy import stats as sp_stats
    variants = ("b1", "b1_b2_a", "b1_b2_b", "b1_b2_c")
    v_label = {"b1": "B1+B3", "b1_b2_a": "B1+B2-A+B3", "b1_b2_b": "B1+B2-B+B3", "b1_b2_c": "B1+B2-C+B3"}

    alpha_rows = []
    sample_size_rows = []
    drift_summary_rows = []
    drift_detail_rows = []
    toothbrush_diag_rows = []
    toothbrush_fp_profile_rows = []
    contam_regime_rows = []

    for cat in CATEGORIES:
        cal_df = pd.read_csv(Path(b1_cal_root) / cat / "calibration_scores.csv")
        test_df = pd.read_csv(Path(b1_eval_root) / cat / "test_predictions_wide.csv")
        perturbed_slugs = sorted(test_df.loc[~test_df["neutral"].astype(bool), "condition_slug"].unique().tolist())
        all_slugs = sorted(test_df["condition_slug"].unique().tolist())

        # 1. Alpha sensitivity (photometric_shifts)
        for alpha in alpha_grid:
            for v in variants:
                scol = f"{v}_score"
                fprs, recs, precs, f1s = [], [], [], []
                n_inf = 0
                for slug in perturbed_slugs:
                    c_scores = cal_df.loc[cal_df["condition_slug"] == slug, scol].to_numpy(float)
                    thr = conformal_threshold(c_scores, alpha=alpha)
                    if math.isinf(thr):
                        n_inf += 1
                    t_sub = test_df[test_df["condition_slug"] == slug]
                    preds = conformal_predict(t_sub[scol].to_numpy(float), thr).astype(int)
                    lbls = t_sub["label"].to_numpy(int)
                    tp = int(((preds == 1) & (lbls == 1)).sum())
                    fp = int(((preds == 1) & (lbls == 0)).sum())
                    tn = int(((preds == 0) & (lbls == 0)).sum())
                    fn = int(((preds == 0) & (lbls == 1)).sum())
                    fprs.append(fp / (fp + tn))
                    recs.append(tp / (tp + fn))
                    precs.append(tp / (tp + fp) if (tp + fp) else 0.0)
                    f1s.append((2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
                alpha_rows.append({
                    "scope": "photometric_shifts",
                    "category": cat,
                    "method": v_label[v],
                    "alpha": float(alpha),
                    "is_primary_config": math.isclose(alpha, ALPHA, abs_tol=1e-12),
                    "n_calibration": int(cal_df["n"].iloc[0]),
                    "rank_ascending_1based": conformal_order_rank(int(cal_df["n"].iloc[0]), alpha),
                    "infinite_threshold_conditions": n_inf,
                    "fpr": float(np.mean(fprs)),
                    "recall": float(np.mean(recs)),
                    "precision": float(np.mean(precs)),
                    "f1_score": float(np.mean(f1s)),
                })

        # 2. Sample-size sensitivity (QR4) across all 4 B1+B3 scoring functions
        cal_paths = sorted(cal_df["path"].astype(str).unique().tolist())
        n_max = len(cal_paths)
        for n_sub in sample_sizes:
            if n_sub > n_max:
                continue
            rank_n = conformal_order_rank(n_sub, ALPHA)
            for v in variants:
                scol = f"{v}_score"
                seed_fprs, seed_recs, seed_f1s = [], [], []
                seeds_to_run = (subsample_seeds[0],) if n_sub in (0, n_max) else subsample_seeds
                for s_seed in seeds_to_run:
                    rng = np.random.default_rng(int(s_seed))
                    chosen = set(rng.choice(cal_paths, size=n_sub, replace=False).tolist()) if n_sub > 0 else set()
                    fprs, recs, f1s = [], [], []
                    for slug in perturbed_slugs:
                        c_sub = cal_df[(cal_df["condition_slug"] == slug) & (cal_df["path"].astype(str).isin(chosen))]
                        thr = conformal_threshold(c_sub[scol].to_numpy(float), alpha=ALPHA)
                        t_sub = test_df[test_df["condition_slug"] == slug]
                        preds = conformal_predict(t_sub[scol].to_numpy(float), thr).astype(int)
                        lbls = t_sub["label"].to_numpy(int)
                        tp = int(((preds == 1) & (lbls == 1)).sum())
                        fp = int(((preds == 1) & (lbls == 0)).sum())
                        tn = int(((preds == 0) & (lbls == 0)).sum())
                        fn = int(((preds == 0) & (lbls == 1)).sum())
                        fprs.append(fp / (fp + tn))
                        recs.append(tp / (tp + fn))
                        f1s.append((2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
                    seed_fprs.append(float(np.mean(fprs)))
                    seed_recs.append(float(np.mean(recs)))
                    seed_f1s.append(float(np.mean(f1s)))
                sample_size_rows.append({
                    "scope": "photometric_shifts",
                    "category": cat,
                    "method": v_label[v],
                    "n_b3_calibration": int(n_sub),
                    "rank_ascending_1based": rank_n,
                    "threshold_is_infinite": bool(rank_n > n_sub),
                    "n_seeds": len(seeds_to_run),
                    "fpr_mean": float(np.mean(seed_fprs)),
                    "fpr_std": float(np.std(seed_fprs, ddof=1)) if len(seed_fprs) > 1 else 0.0,
                    "recall_mean": float(np.mean(seed_recs)),
                    "f1_mean": float(np.mean(seed_f1s)),
                    "f1_std": float(np.std(seed_f1s, ddof=1)) if len(seed_f1s) > 1 else 0.0,
                })

        # 3. 25x25 Post-calibration drift across all 4 B1+B3 scoring functions
        for v in variants:
            scol = f"{v}_score"
            b2_drift_scope = (
                "b3_threshold_only_b2_stats_matched_to_eval_condition"
                if v in ("b1_b2_a", "b1_b2_c")
                else "b3_threshold_only_no_target_b2_stats"
            )
            cal_thr_by_slug = {
                slug: conformal_threshold(
                    cal_df.loc[cal_df["condition_slug"] == slug, scol].to_numpy(float), alpha=ALPHA
                )
                for slug in all_slugs
            }
            diag_pert_fprs, off_diag_fprs, neutral_to_pert_fprs = [], [], []
            for cal_slug in all_slugs:
                thr = cal_thr_by_slug[cal_slug]
                for eval_slug in all_slugs:
                    t_sub = test_df[test_df["condition_slug"] == eval_slug]
                    preds = conformal_predict(t_sub[scol].to_numpy(float), thr).astype(int)
                    lbls = t_sub["label"].to_numpy(int)
                    tp = int(((preds == 1) & (lbls == 1)).sum())
                    fp = int(((preds == 1) & (lbls == 0)).sum())
                    tn = int(((preds == 0) & (lbls == 0)).sum())
                    fn = int(((preds == 0) & (lbls == 1)).sum())
                    fpr = fp / (fp + tn)
                    rec = tp / (tp + fn)
                    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
                    drift_detail_rows.append({
                        "category": cat,
                        "method": v_label[v],
                        "b2_alignment_drift_scope": b2_drift_scope,
                        "cal_condition_slug": cal_slug,
                        "eval_condition_slug": eval_slug,
                        "is_matched_diagonal": bool(cal_slug == eval_slug),
                        "fpr": fpr,
                        "recall": rec,
                        "f1_score": f1,
                    })
                    if cal_slug == eval_slug and eval_slug in perturbed_slugs:
                        diag_pert_fprs.append(fpr)
                    if cal_slug != eval_slug:
                        off_diag_fprs.append(fpr)
                    if cal_slug == "brightness_1" and eval_slug in perturbed_slugs:
                        neutral_to_pert_fprs.append(fpr)
            drift_summary_rows.append({
                "category": cat,
                "method": v_label[v],
                "b2_alignment_drift_scope": b2_drift_scope,
                "matched_diagonal_perturbed_fpr": float(np.mean(diag_pert_fprs)),
                "all_off_diagonal_600_fpr": float(np.mean(off_diag_fprs)),
                "all_off_diagonal_pct_gt_alpha": float(np.mean(np.array(off_diag_fprs) > ALPHA)),
                "neutral_cal_to_perturbed_eval_fpr": float(np.mean(neutral_to_pert_fprs)),
                "neutral_cal_to_perturbed_pct_gt_alpha": float(np.mean(np.array(neutral_to_pert_fprs) > ALPHA)),
            })

        # 4. Distribution diagnostic (neutral brightness_1: cal vs test normal + normal vs anomaly gap)
        #    and synthetic contamination breakdown mapping (zero test-anomaly leakage)
        n_cal_cat = int(cal_df["n"].iloc[0])
        k_cat = conformal_order_rank(n_cal_cat, ALPHA)
        c_break = n_cal_cat + 1 - k_cat
        for v in variants:
            scol = f"{v}_score"
            c_neut = cal_df.loc[cal_df["condition_slug"] == "brightness_1", scol].to_numpy(float)
            t_neut = test_df[test_df["condition_slug"] == "brightness_1"]
            t_norm = t_neut.loc[t_neut["label"] == 0, scol].to_numpy(float)
            t_anom = t_neut.loc[t_neut["label"] == 1, scol].to_numpy(float)
            ks_res = sp_stats.ks_2samp(c_neut, t_norm)
            mw_res = sp_stats.mannwhitneyu(t_norm, c_neut, alternative="two-sided")
            n_ties = int(len(c_neut) - len(np.unique(c_neut)))
            std_norm = float(np.std(t_norm, ddof=1)) if len(t_norm) > 1 else np.nan
            sep_z = float((np.mean(t_anom) - np.mean(t_norm)) / std_norm) if (std_norm and std_norm > 0) else np.nan
            if np.isnan(sep_z):
                regime = "unknown"
            elif sep_z >= 3.5:
                regime = "very_strong_auroc_0p998"
            elif sep_z >= 2.5:
                regime = "strong_auroc_0p98"
            else:
                regime = "moderate_auroc_0p92"
            contam_regime_rows.append({
                "category": cat,
                "method": v_label[v],
                "n_calibration": n_cal_cat,
                "rank_k_alpha005": k_cat,
                "exact_breakdown_count_c": c_break,
                "exact_breakdown_rate": c_break / float(n_cal_cat),
                "cal_ties_neutral": n_ties,
                "cal_mean_neutral": float(np.mean(c_neut)),
                "test_norm_mean_neutral": float(np.mean(t_norm)),
                "test_anom_mean_neutral": float(np.mean(t_anom)),
                "standardized_separation_z": sep_z,
                "mapped_study7_synthetic_regime": regime,
                "mvtec_test_anomalies_used_in_calibration": False,
            })
            toothbrush_diag_rows.append({
                "category": cat,
                "method": v_label[v],
                "n_calibration": n_cal_cat,
                "n_test_normal": len(t_norm),
                "fpr_resolution_step": 1.0 / len(t_norm),
                "cal_mean_neutral": float(np.mean(c_neut)),
                "cal_max_neutral": float(np.max(c_neut)),
                "test_norm_mean_neutral": float(np.mean(t_norm)),
                "test_norm_max_neutral": float(np.max(t_norm)),
                "test_minus_cal_mean_shift": float(np.mean(t_norm) - np.mean(c_neut)),
                "ks_stat_cal_vs_test_norm": float(ks_res.statistic),
                "ks_pvalue_cal_vs_test_norm": float(ks_res.pvalue),
                "mw_pvalue_cal_vs_test_norm": float(mw_res.pvalue),
                "test_norm_exceeding_cal_max_neutral": int(np.sum(t_norm > np.max(c_neut))),
            })

            if cat == "toothbrush":
                t_norm_all = test_df[test_df["label"] == 0]
                for img_name, grp in t_norm_all.groupby("image", sort=True):
                    fp_cnt = int(grp[f"{v}_b3_pred"].sum())
                    margins = grp[scol].to_numpy(float) - grp[f"{v}_b3_threshold"].to_numpy(float)
                    toothbrush_fp_profile_rows.append({
                        "category": "toothbrush",
                        "method": v_label[v],
                        "image": str(img_name),
                        "n_conditions": len(grp),
                        "fp_count_25cond": fp_cnt,
                        "fp_rate_25cond": fp_cnt / float(len(grp)),
                        "mean_margin_score_minus_thr": float(np.mean(margins)),
                        "max_margin_score_minus_thr": float(np.max(margins)),
                    })

    alpha_df = pd.DataFrame(alpha_rows)
    ss_df = pd.DataFrame(sample_size_rows)
    drift_df = pd.DataFrame(drift_summary_rows)
    drift_detail_df = pd.DataFrame(drift_detail_rows)
    tb_diag_df = pd.DataFrame(toothbrush_diag_rows)
    tb_fp_df = pd.DataFrame(toothbrush_fp_profile_rows)
    contam_df = pd.DataFrame(contam_regime_rows)

    atomic_write_csv(out / "b1_alpha_sensitivity_by_category.csv", alpha_df)
    atomic_write_csv(out / "b1_sample_size_sensitivity_by_category.csv", ss_df)
    atomic_write_csv(out / "b1_post_calibration_drift_summary.csv", drift_df)
    atomic_write_csv(out / "b1_post_calibration_drift_matrix_detailed.csv", drift_detail_df)
    atomic_write_csv(out / "b1_toothbrush_and_category_diagnostics.csv", tb_diag_df)
    atomic_write_csv(out / "b1_toothbrush_normal_image_fp_profile.csv", tb_fp_df)
    atomic_write_csv(out / "b1_contamination_regime_mapping.csv", contam_df)
    atomic_write_json(out / "b1_extended_b3_provenance.json", {
        "schema_version": 1,
        "empirical_b1_studies": [
            "alpha_sensitivity_all_4_b1_variants",
            "sample_size_qr4_all_4_b1_variants",
            "toothbrush_and_category_diagnostics",
            "post_calibration_drift_25x25_all_4_b1_variants",
            "contamination_breakdown_and_regime_mapping",
        ],
        "drift_scope_clarification": (
            "For B1+B3 and B1+B2-B+B3 (no target_b2 stats), drift tests pure B3 threshold transfer "
            "across conditions. For B1+B2-A+B3 and B1+B2-C+B3, the evaluated test scores already use "
            "eval-condition target_b2 alignment stats while ONLY the B3 conformal threshold is transferred "
            "from cal_condition to eval_condition (joint stale-B2 + stale-B3 drift would require new CNN/kNN passes "
            "and is documented as future work)."
        ),
        "reused_distribution_free_theory": (
            "results/b3_extended/beta_analysis/, results/b3_extended/monte_carlo/, and "
            "results/b3_extended/contamination/ (unchanged; distribution-free for continuous exchangeable scores "
            "and exact finite-sample breakdown c >= n + 1 - k regardless of Memory Bank)"
        ),
        "historical_b3_extended_modified": False,
    })
    return {
        "alpha": alpha_df,
        "sample_size": ss_df,
        "drift": drift_df,
        "drift_detail": drift_detail_df,
        "toothbrush_diag": tb_diag_df,
        "toothbrush_fp_profile": tb_fp_df,
        "contamination_mapping": contam_df,
    }


def generate_sixteen_method_figures(
    summary_global: pd.DataFrame,
    summary_by_category: pd.DataFrame,
    summary_by_family: pd.DataFrame,
    summary_by_severity: pd.DataFrame,
    metrics_by_condition: pd.DataFrame,
    bootstrap_contrasts: pd.DataFrame,
    figures_dir: Path,
    *,
    ablations_df: pd.DataFrame | None = None,
    budgets_df: pd.DataFrame | None = None,
    latency_df: pd.DataFrame | None = None,
    b1_ext_res: dict | None = None,
    bootstrap_interactions: pd.DataFrame | None = None,
) -> list[str]:
    """Generate 15 high-resolution (300 dpi) scientific figures + figures_metadata.json."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    fig_meta: list[dict] = []

    def _register(fname: str, title: str, source: str, metrics: list[str], unit: str, scope: str, categories: str, aggregation: str, limits: str) -> None:
        generated.append(fname)
        fig_meta.append({
            "filename": fname,
            "title": title,
            "dpi": 300,
            "source_data": source,
            "metrics": metrics,
            "unit": unit,
            "scope": scope,
            "categories": categories,
            "aggregation": aggregation,
            "interpretation_limits": limits,
        })

    g_pert = summary_global[summary_global["scope"] == "photometric_shifts"].copy()
    g_pert = g_pert.set_index("method").loc[list(SIXTEEN_METHODS)].reset_index()
    cat_pert = summary_by_category[summary_by_category["scope"] == "photometric_shifts"].copy()

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})

    # 1. Global 16-method multi-metric horizontal bar comparison
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=True)
    panels = [
        ("fpr", "FPR (lower is better)", True),
        ("recall", "Recall", False),
        ("f1_score", "F1-score", False),
        ("image_auroc", "Image AUROC", False),
        ("pixel_auroc", "Pixel AUROC", False),
        ("aupro", "AUPRO (max FPR 0.30)", False),
    ]
    colors = ["#4C72B0" if row["memory_bank"] == "Vanilla" else "#DD8452" for _, row in g_pert.iterrows()]
    y_pos = np.arange(len(g_pert))
    for ax, (col, title, show_alpha) in zip(axes.ravel(), panels):
        ax.barh(y_pos, g_pert[col].to_numpy(float), color=colors, edgecolor="#222222", linewidth=0.4)
        ax.set_title(title)
        ax.set_xlim(0.0, 1.05)
        ax.grid(axis="x", alpha=0.3, linestyle="--")
        if show_alpha:
            ax.axvline(ALPHA, color="crimson", linestyle="--", linewidth=1.2, label="alpha=0.05")
            ax.legend(loc="lower right", fontsize=8)
    axes[0, 0].set_yticks(y_pos)
    axes[0, 0].set_yticklabels(g_pert["method"].tolist())
    axes[1, 0].set_yticks(y_pos)
    axes[1, 0].set_yticklabels(g_pert["method"].tolist())
    axes[0, 0].invert_yaxis()
    fig.suptitle(
        "LightShift-PatchCore V2 — 16 Configurations Global Macro Comparison (photometric_shifts, 20 shifts x 3 categories)\n"
        "Blue = Vanilla Memory Bank | Orange = B1 Invariant Memory Bank (equal budget)",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p1 = fig_dir / "fig01_global_16_methods_overview.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    _register(
        p1.name, "Global 16-Configuration Multi-Metric Comparison",
        "results/b1_finalisation/sixteen_methods/summary_global_16_methods.csv",
        ["fpr", "recall", "f1_score", "image_auroc", "pixel_auroc", "aupro"],
        "proportion [0, 1]", "photometric_shifts (20 perturbed conditions)", "Bottle, Grid, Toothbrush (macro)",
        "macro_equal_category_then_condition",
        "Methods differ in unlabeled target-domain budgets (0 vs 20/50/70 images); macro hides category heterogeneity.",
    )

    # 2. FPR vs Recall Trade-off (Vanilla vs B1)
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    markers = {"None": "o", "B2-A": "s", "B2-B": "^", "B2-C": "D"}
    for _, row in g_pert.iterrows():
        c = "#1f77b4" if row["memory_bank"] == "Vanilla" else "#d95f02"
        fc = c if row["uses_b3"] else "white"
        ax.scatter(
            row["fpr"], row["recall"],
            s=95, marker=markers[row["alignment"]],
            facecolor=fc, edgecolor=c, linewidth=1.8, zorder=3,
        )
        ax.annotate(row["method"], (row["fpr"] + 0.008, row["recall"] + 0.006), fontsize=7.5)
    ax.axvline(ALPHA, color="crimson", linestyle="--", linewidth=1.2, label="alpha = 0.05")
    ax.set_xlabel("Macro FPR (photometric_shifts)")
    ax.set_ylabel("Macro Recall (photometric_shifts)")
    ax.set_title("FPR vs Recall Trade-off — 16 Configurations (Filled = +B3, Open = No B3; Blue = Vanilla, Orange = B1)")
    max_fpr_val = float(g_pert["fpr"].max())
    min_rec_val = float(g_pert["recall"].min())
    ax.set_xlim(-0.02, max(0.80, max_fpr_val + 0.12))
    ax.set_ylim(max(0.0, min(0.45, min_rec_val - 0.05)), 1.05)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="lower right")
    plt.tight_layout()
    p2 = fig_dir / "fig02_fpr_recall_tradeoff_16_methods.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    _register(
        p2.name, "FPR vs Recall Trade-off across 16 Configurations",
        "results/b1_finalisation/sixteen_methods/summary_global_16_methods.csv",
        ["fpr", "recall"], "proportion [0, 1]", "photometric_shifts", "Bottle, Grid, Toothbrush (macro)",
        "macro_equal_category_then_condition",
        "Lower FPR alone does not indicate superiority if accompanied by severe Recall collapse (e.g. Grid B2-B/C).",
    )

    # 3. Category-Level Comparison (FPR, Recall, F1, Image AUROC)
    fig, axes = plt.subplots(3, 4, figsize=(18, 11.5), sharey=True)
    for r_idx, cat in enumerate(CATEGORIES):
        sub = cat_pert[cat_pert["category"] == cat].set_index("method").loc[list(SIXTEEN_METHODS)].reset_index()
        for c_idx, (mcol, title) in enumerate([("fpr", "FPR"), ("recall", "Recall"), ("f1_score", "F1-score"), ("image_auroc", "Image AUROC")]):
            ax = axes[r_idx, c_idx]
            ax.barh(y_pos, sub[mcol].to_numpy(float), color=colors, edgecolor="#222222", linewidth=0.4)
            if r_idx == 0:
                ax.set_title(title)
            if c_idx == 0:
                ax.set_ylabel(cat.capitalize(), fontweight="bold")
                ax.axvline(ALPHA, color="crimson", linestyle="--", linewidth=1.0)
            ax.set_xlim(0.0, 1.05)
            ax.grid(axis="x", alpha=0.3, linestyle="--")
    axes[0, 0].set_yticks(y_pos)
    axes[0, 0].set_yticklabels(list(SIXTEEN_METHODS))
    axes[0, 0].invert_yaxis()
    fig.suptitle("Category-Level Comparison (Bottle, Grid, Toothbrush) — Scope: photometric_shifts (20 shifts)", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    p3 = fig_dir / "fig03_by_category_16_methods.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    _register(
        p3.name, "Category-Level FPR, Recall, F1, and Image AUROC (16 Configurations)",
        "results/b1_finalisation/sixteen_methods/summary_by_category_16_methods.csv",
        ["fpr", "recall", "f1_score", "image_auroc"], "proportion [0, 1]", "photometric_shifts",
        "Bottle, Grid, Toothbrush (separate rows)", "macro_over_20_perturbed_conditions",
        "Toothbrush has only n_target_b3=19 (k=19 max threshold) and 12 normal test images (FPR step 1/12=8.33%).",
    )

    # 4-6. Heatmaps Method x Condition (FPR, F1, Image AUROC on photometric_shifts)
    m_pert = metrics_by_condition[~metrics_by_condition["neutral"].astype(bool)].copy()
    for metric, cmap, fname in [
        ("fpr", "YlOrRd", "fig04_heatmap_fpr_method_condition.png"),
        ("f1_score", "viridis", "fig05_heatmap_f1_method_condition.png"),
        ("image_auroc", "viridis", "fig06_heatmap_auroc_method_condition.png"),
    ]:
        piv = m_pert.groupby(["method", "condition_slug"])[metric].mean().unstack()
        piv = piv.loc[list(SIXTEEN_METHODS)]
        fig, ax = plt.subplots(figsize=(15, 7))
        im = ax.imshow(piv.to_numpy(float), aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_yticks(np.arange(len(piv.index)))
        ax.set_yticklabels(piv.index.tolist())
        ax.set_xticks(np.arange(len(piv.columns)))
        ax.set_xticklabels(piv.columns.tolist(), rotation=55, ha="right", fontsize=8)
        ax.set_title(f"{metric.upper()} Heatmap across 16 Methods x 20 Perturbed Conditions (Macro over 3 categories)")
        cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_label(metric)
        plt.tight_layout()
        out_p = fig_dir / fname
        fig.savefig(out_p, dpi=300)
        plt.close(fig)
        _register(
            out_p.name, f"{metric.upper()} Heatmap (16 Methods x 20 Perturbed Conditions)",
            "results/b1_finalisation/sixteen_methods/metrics_by_condition_16_methods.csv",
            [metric], "proportion [0, 1]", "photometric_shifts", "Macro over Bottle, Grid, Toothbrush",
            "equal_average_across_3_categories_per_condition",
            "Averaging across categories can smooth out category-specific extreme failures (inspect per-category CSV).",
        )

    # 7. Forest plot of primary bootstrap paired contrasts (photometric_shifts, global_macro)
    bc = bootstrap_contrasts[
        (bootstrap_contrasts["scope"] == "photometric_shifts")
        & (bootstrap_contrasts["category"] == "global_macro")
        & (bootstrap_contrasts["contrast_role"] == "primary_confirmatory")
    ]
    if not bc.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.5), sharey=True)
        for ax, metric, title in zip(axes, ("fpr", "recall", "f1_score"), ("Delta FPR (95% CI)", "Delta Recall (95% CI)", "Delta F1 (95% CI)")):
            sub = bc[bc["metric"] == metric].reset_index(drop=True)
            yp = np.arange(len(sub))
            obs = sub["observed"].to_numpy(float)
            lo = obs - sub["ci95_low"].to_numpy(float)
            hi = sub["ci95_high"].to_numpy(float) - obs
            ax.errorbar(obs, yp, xerr=[lo, hi], fmt="o", color="#1b9e77", ecolor="#333333", capsize=4, linewidth=1.4)
            ax.axvline(0.0, color="crimson", linestyle="--", linewidth=1.0)
            ax.set_title(title)
            ax.grid(axis="x", alpha=0.3, linestyle="--")
            if ax is axes[0]:
                ax.set_yticks(yp)
                ax.set_yticklabels(sub["diff_definition"].tolist())
                ax.invert_yaxis()
        fig.suptitle(
            "Paired Clustered Stratified Bootstrap (B=5,000, Global Macro, photometric_shifts)\n"
            "Pre-registered Primary Contrasts (95% Percentile CIs at Fixed Thresholds)",
            fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.91])
        p7 = fig_dir / "fig07_bootstrap_forest_primary_contrasts.png"
        fig.savefig(p7, dpi=300)
        plt.close(fig)
        _register(
            p7.name, "Bootstrap 95% CI Forest Plot for Primary Confirmatory Contrasts",
            "results/b1_finalisation/statistical_validation/bootstrap_paired_contrasts.csv",
            ["delta_fpr", "delta_recall", "delta_f1_score"], "difference in proportion", "photometric_shifts",
            "Global Macro (Bottle, Grid, Toothbrush)", "paired_original_image_clustered_bootstrap_B5000",
            "Captures test-set sampling uncertainty at fixed thresholds only; CI containing 0 is not proof of equivalence.",
        )

    # 8. Photometric Family comparison
    key_methods = ["Vanilla", "Vanilla+B2-A", "Vanilla+B3", "Vanilla+B2-A+B3", "B1", "B1+B2-A", "B1+B3", "B1+B2-A+B3"]
    fam_pert = summary_by_family[
        (summary_by_family["scope"] == "photometric_shifts")
        & (summary_by_family["method"].isin(key_methods))
    ]
    if not fam_pert.empty:
        fams = sorted(fam_pert["transformation"].unique().tolist())
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
        x = np.arange(len(fams))
        width = 0.095
        for ax, metric, title in zip(axes, ("fpr", "f1_score"), ("FPR by Photometric Family", "F1-score by Photometric Family")):
            for idx, m in enumerate(key_methods):
                vals = [
                    float(fam_pert[(fam_pert["transformation"] == f) & (fam_pert["method"] == m)][metric].iloc[0])
                    for f in fams
                ]
                ax.bar(x + (idx - 3.5) * width, vals, width=width, label=m)
            ax.set_xticks(x)
            ax.set_xticklabels(fams, rotation=20, ha="right")
            ax.set_ylim(0.0, 1.05)
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.3, linestyle="--")
            if metric == "fpr":
                ax.axhline(ALPHA, color="crimson", linestyle="--", linewidth=1.0)
        axes[1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
        fig.suptitle("Key Vanilla vs B1 Methods across Photometric Shift Families (photometric_shifts, Macro)", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 0.90, 0.94])
        p8 = fig_dir / "fig08_by_photometric_family_key_methods.png"
        fig.savefig(p8, dpi=300)
        plt.close(fig)
        _register(
            p8.name, "FPR and F1-score by Photometric Shift Family",
            "results/b1_finalisation/sixteen_methods/summary_by_family_16_methods.csv",
            ["fpr", "f1_score"], "proportion [0, 1]", "photometric_shifts (4 shifted factors per family)",
            "Global Macro", "macro_equal_category_then_condition",
            "Shows 8 key configurations (None and B2-A); see CSV for B2-B and B2-C.",
        )

    # 9. Severity curves
    sev_all = summary_by_severity[
        (summary_by_severity["scope"] == "all_conditions")
        & (summary_by_severity["method"].isin(key_methods))
    ]
    if not sev_all.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
        for ax, metric, title in zip(axes, ("fpr", "f1_score", "image_auroc"), ("FPR vs Severity", "F1 vs Severity", "Image AUROC vs Severity")):
            for m in key_methods:
                sub = sev_all[sev_all["method"] == m].sort_values("severity_order")
                ls = "--" if m.startswith("Vanilla") else "-"
                ax.plot(sub["severity_order"], sub[metric], marker="o", linestyle=ls, label=m)
            ax.set_xlabel("Severity Order (0 = Neutral)")
            ax.set_title(title)
            ax.set_ylim(0.0, 1.05)
            ax.grid(alpha=0.3, linestyle="--")
            if metric == "fpr":
                ax.axhline(ALPHA, color="crimson", linestyle=":", linewidth=1.0)
        axes[2].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
        fig.suptitle("Response by Photometric Severity (Dashed = Vanilla, Solid = B1; all_conditions)", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 0.88, 0.93])
        p9 = fig_dir / "fig09_severity_response_vanilla_vs_b1.png"
        fig.savefig(p9, dpi=300)
        plt.close(fig)
        _register(
            p9.name, "Response by Photometric Severity (Vanilla vs B1)",
            "results/b1_finalisation/sixteen_methods/summary_by_severity_16_methods.csv",
            ["fpr", "f1_score", "image_auroc"], "proportion [0, 1]", "all_conditions (severity 0=neutral to max)",
            "Global Macro", "macro_equal_category_then_condition",
            "Severity orders group heterogeneous photometric families at ordinal severity levels.",
        )

    # 10. Direct Vanilla vs B1 paired comparison at equal memory budget (all 8 pairs, 6 metrics)
    pairs_b1 = [
        ("Vanilla", "B1", "None"),
        ("Vanilla+B2-A", "B1+B2-A", "B2-A"),
        ("Vanilla+B2-B", "B1+B2-B", "B2-B"),
        ("Vanilla+B2-C", "B1+B2-C", "B2-C"),
        ("Vanilla+B3", "B1+B3", "B3"),
        ("Vanilla+B2-A+B3", "B1+B2-A+B3", "B2-A+B3"),
        ("Vanilla+B2-B+B3", "B1+B2-B+B3", "B2-B+B3"),
        ("Vanilla+B2-C+B3", "B1+B2-C+B3", "B2-C+B3"),
    ]
    g_idx = g_pert.set_index("method")
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharex=True)
    x = np.arange(len(pairs_b1))
    w = 0.36
    for ax, (col, title, show_a) in zip(axes.ravel(), panels):
        v_vals = [float(g_idx.loc[v_m, col]) for v_m, _, _ in pairs_b1]
        b_vals = [float(g_idx.loc[b_m, col]) for _, b_m, _ in pairs_b1]
        ax.bar(x - w / 2, v_vals, width=w, color="#4C72B0", label="Vanilla Bank")
        ax.bar(x + w / 2, b_vals, width=w, color="#DD8452", label="B1 Bank (equal budget)")
        ax.set_title(title)
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        if show_a:
            ax.axhline(ALPHA, color="crimson", linestyle="--", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, _, lbl in pairs_b1], rotation=30, ha="right", fontsize=8)
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle(
        "Direct Vanilla vs B1 Comparison at Strictly Equal Memory Budget (7761 / 12073 / 2038 x 384)\n"
        "Scope: photometric_shifts (20 perturbed conditions, Global Macro)",
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p10 = fig_dir / "fig10_vanilla_vs_b1_equal_budget.png"
    fig.savefig(p10, dpi=300)
    plt.close(fig)
    _register(
        p10.name, "Paired Vanilla vs B1 Comparison at Equal Memory Budget",
        "results/b1_finalisation/sixteen_methods/summary_global_16_methods.csv",
        ["fpr", "recall", "f1_score", "image_auroc", "pixel_auroc", "aupro"], "proportion [0, 1]",
        "photometric_shifts", "Global Macro", "macro_equal_category_then_condition",
        "Memory bank size is identical (11.37 / 17.69 / 2.99 MiB), while B1 requires 2x offline reference extraction.",
    )

    # 11. B2 Variants Comparison (None, B2-A, B2-B, B2-C across Vanilla/B1 and No-B3/+B3)
    align_order = ["None", "B2-A", "B2-B", "B2-C"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    groups_b2 = [
        ("Vanilla", False, "Vanilla (No B3)", "#4C72B0", "--"),
        ("B1", False, "B1 (No B3)", "#DD8452", "-"),
        ("Vanilla", True, "Vanilla + B3", "#1b9e77", "--"),
        ("B1", True, "B1 + B3", "#d95f02", "-"),
    ]
    xa = np.arange(len(align_order))
    for ax, (mcol, title) in zip(axes.ravel(), [("fpr", "Macro FPR"), ("recall", "Macro Recall"), ("f1_score", "Macro F1-score"), ("image_auroc", "Macro Image AUROC")]):
        for bank, use_b3, lbl, col_c, ls in groups_b2:
            vals = []
            for al in align_order:
                m_name = bank + (f"+{al}" if al != "None" else "") + ("+B3" if use_b3 else "")
                vals.append(float(g_idx.loc[m_name, mcol]))
            ax.plot(xa, vals, marker="o", linestyle=ls, color=col_c, linewidth=2.0, label=lbl)
        ax.set_title(title)
        ax.set_xticks(xa)
        ax.set_xticklabels(align_order)
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3, linestyle="--")
        if mcol == "fpr":
            ax.axhline(ALPHA, color="crimson", linestyle=":", linewidth=1.1)
    axes[0, 1].legend(loc="lower left", fontsize=8)
    fig.suptitle("Comparison of B2 Alignment Variants (None, AdaBN/B2-A, InstanceNorm/B2-B, CORAL/B2-C) — photometric_shifts", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p11 = fig_dir / "fig11_b2_variants_comparison.png"
    fig.savefig(p11, dpi=300)
    plt.close(fig)
    _register(
        p11.name, "Comparison of B2 Alignment Variants with/without B1 and B3",
        "results/b1_finalisation/sixteen_methods/summary_global_16_methods.csv",
        ["fpr", "recall", "f1_score", "image_auroc"], "proportion [0, 1]", "photometric_shifts",
        "Global Macro", "macro_equal_category_then_condition",
        "B2-A and B2-C require target_b2 normal images (20/20/5); B2-B requires 0 target images.",
    )

    # 12. Impact of B3 (Delta No-B3 -> +B3) on Vanilla vs B1
    base_scoring = ["None", "B2-A", "B2-B", "B2-C"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), sharey=False)
    xb = np.arange(len(base_scoring))
    wb = 0.35
    for ax, (mcol, title) in zip(axes, [("fpr", "Delta FPR (+B3 - NoB3)"), ("recall", "Delta Recall"), ("precision", "Delta Precision"), ("f1_score", "Delta F1-score")]):
        d_van = []
        d_b1 = []
        for al in base_scoring:
            v0 = "Vanilla" + (f"+{al}" if al != "None" else "")
            b0 = "B1" + (f"+{al}" if al != "None" else "")
            d_van.append(float(g_idx.loc[v0 + "+B3", mcol] - g_idx.loc[v0, mcol]))
            d_b1.append(float(g_idx.loc[b0 + "+B3", mcol] - g_idx.loc[b0, mcol]))
        ax.bar(xb - wb / 2, d_van, width=wb, color="#4C72B0", label="Vanilla Bank")
        ax.bar(xb + wb / 2, d_b1, width=wb, color="#DD8452", label="B1 Bank")
        ax.axhline(0.0, color="#222222", linewidth=0.9)
        ax.set_xticks(xb)
        ax.set_xticklabels(base_scoring)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Impact of Split-Conformal Calibration (B3, alpha=0.05) on Vanilla vs B1 Scoring Functions (photometric_shifts)", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    p12 = fig_dir / "fig12_b3_impact_vanilla_vs_b1.png"
    fig.savefig(p12, dpi=300)
    plt.close(fig)
    _register(
        p12.name, "Impact of Conformal Calibration (B3) on Vanilla vs B1",
        "results/b1_finalisation/sixteen_methods/summary_global_16_methods.csv",
        ["delta_fpr", "delta_recall", "delta_precision", "delta_f1_score"], "difference in proportion",
        "photometric_shifts", "Global Macro", "macro_equal_category_then_condition",
        "B3 leaves Image AUROC, AP, Pixel AUROC, and AUPRO strictly invariant (delta = 0.0).",
    )

    # 13. Factorial Ablation Contrasts & Interactions
    if ablations_df is not None and not ablations_df.empty:
        ab_g = ablations_df[
            (ablations_df["scope"] == "photometric_shifts")
            & (ablations_df["category"] == "global_macro")
        ].copy()
        fig, axes = plt.subplots(1, 3, figsize=(16, 6.8), sharey=True)
        b1_ab = ab_g[ab_g["ablation_block"] == "B1_contribution"].reset_index(drop=True)
        y_ab = np.arange(len(b1_ab))
        for ax, (dcol, title) in zip(axes, [("delta_fpr", "Delta FPR (B1 - Vanilla)"), ("delta_f1_score", "Delta F1 (B1 - Vanilla)"), ("delta_image_auroc", "Delta Image AUROC (B1 - Vanilla)")]):
            vals = b1_ab[dcol].to_numpy(float)
            c_bar = ["#2ca02c" if (v < 0 if dcol == "delta_fpr" else v > 0) else "#d62728" for v in vals]
            ax.barh(y_ab, vals, color=c_bar, edgecolor="#222222", linewidth=0.5)
            ax.axvline(0.0, color="#111111", linewidth=1.0)
            ax.set_title(title)
            ax.grid(axis="x", alpha=0.3, linestyle="--")
            if ax is axes[0]:
                ax.set_yticks(y_ab)
                ax.set_yticklabels(b1_ab["contrast_label"].tolist())
                ax.invert_yaxis()
        fig.suptitle("Isolated B1 Memory Bank Contribution across All 8 Paired Factorial Configurations (photometric_shifts, Global Macro)", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        p13 = fig_dir / "fig13_factorial_ablation_contrasts.png"
        fig.savefig(p13, dpi=300)
        plt.close(fig)
        _register(
            p13.name, "Factorial Ablation Contrasts: Isolated B1 Contribution",
            "results/b1_finalisation/ablations/factorial_ablations.csv",
            ["delta_fpr", "delta_f1_score", "delta_image_auroc"], "difference in proportion",
            "photometric_shifts", "Global Macro", "paired_factorial_difference_at_equal_memory_budget",
            "Green indicates favorable direction (lower FPR, higher F1/AUROC); verify statistical significance via bootstrap CIs.",
        )

    # 14. Memory Bank Size, Target Budgets, and Measured CPU Latency
    if budgets_df is not None and not budgets_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
        # Panel A: Memory bank budget by category (Vanilla == B1)
        b_cat = budgets_df.drop_duplicates(["category", "memory_bank"])
        cats_u = list(CATEGORIES)
        xc = np.arange(len(cats_u))
        mibs_v = [float(b_cat[(b_cat["category"] == c) & (b_cat["memory_bank"] == "Vanilla")]["bank_mib"].iloc[0]) for c in cats_u]
        mibs_b = [float(b_cat[(b_cat["category"] == c) & (b_cat["memory_bank"] == "B1")]["bank_mib"].iloc[0]) for c in cats_u]
        axes[0].bar(xc - 0.18, mibs_v, width=0.34, color="#4C72B0", label="Vanilla")
        axes[0].bar(xc + 0.18, mibs_b, width=0.34, color="#DD8452", label="B1 (exact equal budget)")
        axes[0].set_xticks(xc)
        axes[0].set_xticklabels([c.capitalize() for c in cats_u])
        axes[0].set_ylabel("Memory Bank Size (MiB)")
        axes[0].set_title("Equal Memory Bank Budget (float32, 384-D)")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="y", alpha=0.3, linestyle="--")

        # Panel B: Target unlabeled image budgets (Bottle/Grid vs Toothbrush)
        b_bt = budgets_df[budgets_df["category"] == "bottle"].set_index("method").loc[list(SIXTEEN_METHODS)]
        ym = np.arange(len(SIXTEEN_METHODS))
        axes[1].barh(ym, b_bt["n_target_b2"].to_numpy(int), color="#66c2a5", label="target_b2 (B2-A/C)")
        axes[1].barh(ym, b_bt["n_target_b3"].to_numpy(int), left=b_bt["n_target_b2"].to_numpy(int), color="#fc8d62", label="target_b3 (B3)")
        axes[1].set_yticks(ym)
        axes[1].set_yticklabels(list(SIXTEEN_METHODS), fontsize=7.5)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Unlabeled Target Images (Bottle/Grid; Toothbrush: 5/19/24)")
        axes[1].set_title("Unlabeled Target Domain Data Budget")
        axes[1].legend(loc="lower right", fontsize=8)
        axes[1].grid(axis="x", alpha=0.3, linestyle="--")

        # Panel C: Measured CPU latency breakdown per image (from test_eval latency_metrics.csv)
        if latency_df is not None and not latency_df.empty:
            lat_cat = latency_df.groupby("category")[["cnn_median_ms", "knn_4variants_median_ms", "shared_total_median_ms"]].median().reindex(cats_u)
            cnn_ms = lat_cat["cnn_median_ms"].to_numpy(float)
            knn_ms = lat_cat["knn_4variants_median_ms"].to_numpy(float)
            other_ms = np.maximum(0.0, lat_cat["shared_total_median_ms"].to_numpy(float) - cnn_ms - knn_ms)
            axes[2].bar(xc, cnn_ms, color="#4C72B0", label="ResNet18 CNN (1x shared)")
            axes[2].bar(xc, knn_ms, bottom=cnn_ms, color="#DD8452", label="Batched 1-NN (4 B1 variants)")
            axes[2].bar(xc, other_ms, bottom=cnn_ms + knn_ms, color="#8da0cb", label="Alignment + Patch concat")
            axes[2].set_xticks(xc)
            axes[2].set_xticklabels([c.capitalize() for c in cats_u])
            axes[2].set_ylabel("Median CPU Latency per Image-Condition (ms)")
            axes[2].set_title("Measured Shared-Pass CPU Inference Cost")
            axes[2].legend(fontsize=8)
            axes[2].grid(axis="y", alpha=0.3, linestyle="--")
        else:
            axes[2].text(0.5, 0.5, "Latency data unavailable", ha="center", va="center")
            axes[2].set_title("CPU Latency")
        fig.suptitle("Memory, Target Data Budget, and Computational Cost Comparison (QR5)", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        p14 = fig_dir / "fig14_memory_and_latency_costs.png"
        fig.savefig(p14, dpi=300)
        plt.close(fig)
        _register(
            p14.name, "Memory Bank Size, Target Data Budgets, and Measured CPU Latency",
            "results/b1_finalisation/sixteen_methods/budgets_16_methods.csv & test_eval/*/latency_metrics.csv",
            ["bank_mib", "n_target_b2", "n_target_b3", "cnn_median_ms", "knn_4variants_median_ms", "shared_total_median_ms"],
            "MiB, image count, milliseconds", "all_conditions", "Bottle, Grid, Toothbrush",
            "exact_budget_and_median_latency",
            "CPU-only timings (12 logical cores, no GPU); batched 4-variant k-NN amortizes overhead compared to 4 separate passes.",
        )

    # 15. B1 Extended B3 Empirical Sensitivity (Sample Size n & Alpha)
    if b1_ext_res is not None and "sample_size" in b1_ext_res and "alpha" in b1_ext_res:
        ss_df = b1_ext_res["sample_size"]
        al_df = b1_ext_res["alpha"]
        fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
        for cat in CATEGORIES:
            sub_ss = ss_df[(ss_df["category"] == cat) & (ss_df["method"] == "B1+B2-A+B3")].sort_values("n_b3_calibration")
            axes[0, 0].errorbar(sub_ss["n_b3_calibration"], sub_ss["fpr_mean"], yerr=sub_ss["fpr_std"], marker="o", capsize=3, label=cat.capitalize())
            axes[0, 1].errorbar(sub_ss["n_b3_calibration"], sub_ss["f1_mean"], yerr=sub_ss["f1_std"], marker="o", capsize=3, label=cat.capitalize())
        axes[0, 0].axhline(ALPHA, color="crimson", linestyle="--", linewidth=1.0, label="alpha=0.05")
        axes[0, 0].axvline(19, color="gray", linestyle=":", linewidth=1.0, label="n_min=19")
        axes[0, 1].axvline(19, color="gray", linestyle=":", linewidth=1.0, label="n_min=19")
        axes[0, 0].set_title("B1+B2-A+B3: FPR vs Calibration Size n (10 seeds)")
        axes[0, 1].set_title("B1+B2-A+B3: F1-score vs Calibration Size n (10 seeds)")
        axes[0, 0].set_xlabel("n (target_b3 calibration images)")
        axes[0, 1].set_xlabel("n (target_b3 calibration images)")
        axes[0, 0].set_ylabel("Macro FPR (photometric_shifts)")
        axes[0, 1].set_ylabel("Macro F1 (photometric_shifts)")

        # Bottom row: Alpha sensitivity (macro across 3 categories for all 4 B1+B3 methods)
        al_glob = al_df.groupby(["method", "alpha"])[["fpr", "f1_score"]].mean().reset_index()
        for m in ("B1+B3", "B1+B2-A+B3", "B1+B2-B+B3", "B1+B2-C+B3"):
            sub_a = al_glob[al_glob["method"] == m].sort_values("alpha")
            axes[1, 0].plot(sub_a["alpha"], sub_a["fpr"], marker="o", label=m)
            axes[1, 1].plot(sub_a["alpha"], sub_a["f1_score"], marker="o", label=m)
        axes[1, 0].axvline(ALPHA, color="crimson", linestyle="--", linewidth=1.0, label="primary alpha=0.05")
        axes[1, 1].axvline(ALPHA, color="crimson", linestyle="--", linewidth=1.0, label="primary alpha=0.05")
        axes[1, 0].set_title("B1 Conformal Methods: Macro FPR vs alpha (exploratory)")
        axes[1, 1].set_title("B1 Conformal Methods: Macro F1 vs alpha (exploratory)")
        axes[1, 0].set_xlabel("Nominal conformal level alpha")
        axes[1, 1].set_xlabel("Nominal conformal level alpha")
        axes[1, 0].set_ylabel("Macro FPR (photometric_shifts)")
        axes[1, 1].set_ylabel("Macro F1 (photometric_shifts)")
        for ax in axes.ravel():
            ax.set_ylim(-0.02, 1.05)
            ax.grid(alpha=0.3, linestyle="--")
            ax.legend(fontsize=8)
        fig.suptitle("B1 Extended B3 Empirical Sensitivity — Sample Size n (QR4) & Exploratory Alpha Sweep", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        p15 = fig_dir / "fig15_b1_extended_b3_sensitivity.png"
        fig.savefig(p15, dpi=300)
        plt.close(fig)
        _register(
            p15.name, "B1 Extended B3 Sensitivity to Calibration Size n and Alpha",
            "results/b1_finalisation/extended_b3_analysis/b1_sample_size_sensitivity_by_category.csv & b1_alpha_sensitivity_by_category.csv",
            ["fpr", "f1_score"], "proportion [0, 1]", "photometric_shifts", "Bottle, Grid, Toothbrush",
            "10_seed_subsampling_mean_std_and_macro_alpha_sweep",
            "Alpha != 0.05 is strictly exploratory; Toothbrush is capped at n=19 (threshold=+inf for n<=18 at alpha=0.05).",
        )

    atomic_write_json(fig_dir / "figures_metadata.json", {
        "schema_version": 1,
        "dpi": 300,
        "total_figures": len(fig_meta),
        "figures": fig_meta,
    })
    return generated
