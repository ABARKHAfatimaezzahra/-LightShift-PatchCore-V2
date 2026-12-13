"""Reproducible generator of publication-ready Markdown and LaTeX (booktabs) tables.

Reads strictly from frozen CSV/JSON exports (Phase C and Phase D). Never fabricates
missing values, never silently modifies the historical PDF, and strictly separates
experimental scopes (``photometric_shifts`` 20, ``all_conditions`` 25,
``neutral_conditions`` 5).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
B1_DIR = PROJECT_DIR / "results" / "b1_finalisation"
PHASE_D_DIR = PROJECT_DIR / "results" / "phase_d"
DEFAULT_OUT_DIR = PHASE_D_DIR / "scientific_tables"

METHOD_ORDER_16 = [
    "Vanilla", "Vanilla+B2-A", "Vanilla+B2-B", "Vanilla+B2-C",
    "Vanilla+B3", "Vanilla+B2-A+B3", "Vanilla+B2-B+B3", "Vanilla+B2-C+B3",
    "B1", "B1+B2-A", "B1+B2-B", "B1+B2-C",
    "B1+B3", "B1+B2-A+B3", "B1+B2-B+B3", "B1+B2-C+B3",
]


def _tex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def _write_table_pair(
    df: pd.DataFrame,
    out_dir: Path,
    stem: str,
    title: str,
    scope: str,
    aggregation: str,
    source_rel: str,
    caption: str,
    label: str,
    col_formats: dict[str, str] | None = None,
) -> dict:
    col_formats = col_formats or {}
    formatted = df.copy()
    for col, fmt in col_formats.items():
        if col in formatted.columns:
            formatted[col] = formatted[col].apply(
                lambda v: "--" if pd.isna(v) else fmt.format(v)
            )

    headers = list(formatted.columns)
    md_lines = [
        f"# {title}",
        "",
        f"- **Périmètre :** `{scope}`",
        f"- **Agrégation :** `{aggregation}`",
        f"- **Source CSV :** `{source_rel}`",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in formatted.iterrows():
        md_lines.append("| " + " | ".join(str(row[c]) for c in headers) + " |")
    md_path = out_dir / f"{stem}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    aligns = "".join("r" if col in col_formats else "l" for col in headers)
    tex_lines = [
        f"% Auto-generated from {source_rel}",
        f"% Scope: {scope} | Aggregation: {aggregation}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{aligns}}}",
        r"\toprule",
        " & ".join(_tex_escape(h) for h in headers) + r" \\",
        r"\midrule",
    ]
    for _, row in formatted.iterrows():
        tex_lines.append(" & ".join(_tex_escape(row[c]) for c in headers) + r" \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    tex_path = out_dir / f"{stem}.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    return {
        "stem": stem,
        "title": title,
        "scope": scope,
        "aggregation": aggregation,
        "source": source_rel,
        "rows": int(len(df)),
        "markdown": md_path.relative_to(PROJECT_DIR).as_posix(),
        "latex": tex_path.relative_to(PROJECT_DIR).as_posix(),
    }


def generate_all_tables(out_dir: Path = DEFAULT_OUT_DIR, include_phase_d: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[dict] = []

    six_dir = B1_DIR / "sixteen_methods"
    abl_dir = B1_DIR / "ablations"
    stat_dir = B1_DIR / "statistical_validation"

    global_df = pd.read_csv(six_dir / "summary_global_16_methods.csv")
    cat_df = pd.read_csv(six_dir / "summary_by_category_16_methods.csv")
    budget_df = pd.read_csv(six_dir / "budgets_16_methods.csv")
    abl_df = pd.read_csv(abl_dir / "factorial_ablations.csv")
    boot_df = pd.read_csv(stat_dir / "bootstrap_paired_contrasts.csv")
    cond_df = pd.read_csv(six_dir / "metrics_by_condition_16_methods.csv")

    order_map = {m: i for i, m in enumerate(METHOD_ORDER_16)}

    # 1. Global 16 configs (seed 42, 3 scopes strictly separated)
    for scope, scope_desc in [
        ("photometric_shifts", "20 conditions perturbées (périmètre principal)"),
        ("all_conditions", "25 conditions complètes"),
        ("neutral_conditions", "5 conditions neutres"),
    ]:
        sub = global_df[global_df["scope"] == scope].copy()
        sub["_ord"] = sub["method"].map(order_map)
        sub = sub.sort_values("_ord").drop(columns=["_ord"])
        cols = [
            "method", "memory_bank", "alignment", "uses_b3",
            "fpr", "recall", "precision", "f1_score",
            "image_auroc", "average_precision", "pixel_auroc", "aupro",
        ]
        table = sub[cols].copy()
        for c in cols[4:]:
            table[c] = table[c] * 100.0
        table.columns = [
            "Méthode", "Banque", "B2", "B3",
            "FPR (%)", "Recall (%)", "Precision (%)", "F1 (%)",
            "Img AUROC (%)", "AP (%)", "Pix AUROC (%)", "AUPRO (%)",
        ]
        generated.append(_write_table_pair(
            table, out_dir,
            stem=f"tab_16_methods_global_{scope}",
            title=f"16 configurations (seed 42) — {scope_desc}",
            scope=scope,
            aggregation="macro_equal_category_then_condition (3 catégories)",
            source_rel="results/b1_finalisation/sixteen_methods/summary_global_16_methods.csv",
            caption=f"Performances macro globales des 16 configurations (graine 42) sur {scope_desc} (en %).",
            label=f"tab:16methods_{scope}",
            col_formats={c: "{:.2f}" for c in table.columns[4:]},
        ))

    # 2. Category tables (Bottle, Grid, Toothbrush, seed 42, photometric_shifts)
    for cat in ("bottle", "grid", "toothbrush"):
        sub = cat_df[(cat_df["scope"] == "photometric_shifts") & (cat_df["category"] == cat)].copy()
        sub["_ord"] = sub["method"].map(order_map)
        sub = sub.sort_values("_ord").drop(columns=["_ord"])
        cols = ["method", "fpr", "recall", "precision", "f1_score", "image_auroc", "pixel_auroc", "aupro"]
        table = sub[cols].copy()
        for c in cols[1:]:
            table[c] = table[c] * 100.0
        table.columns = ["Méthode", "FPR (%)", "Recall (%)", "Precision (%)", "F1 (%)", "Img AUROC (%)", "Pix AUROC (%)", "AUPRO (%)"]
        generated.append(_write_table_pair(
            table, out_dir,
            stem=f"tab_category_{cat}_photometric_shifts",
            title=f"{cat.capitalize()} — 16 configurations (seed 42, photometric_shifts)",
            scope="photometric_shifts (20 conditions perturbées)",
            aggregation=f"macro_over_20_perturbed_conditions ({cat})",
            source_rel="results/b1_finalisation/sixteen_methods/summary_by_category_16_methods.csv",
            caption=f"Performances des 16 configurations sur {cat.capitalize()} (graine 42, 20 conditions perturbées, en %).",
            label=f"tab:cat_{cat}_shifted",
            col_formats={c: "{:.2f}" for c in table.columns[1:]},
        ))

    # 3. Budgets (memory & target)
    b_cols = [
        "category", "method", "memory_bank", "alignment", "uses_b3",
        "n_reference_images", "n_reference_views_for_bank",
        "n_target_b2", "n_target_b3", "n_total_target", "bank_patches", "bank_mib",
    ]
    generated.append(_write_table_pair(
        budget_df[b_cols].copy(), out_dir,
        stem="tab_budgets_memory_and_target",
        title="Budgets mémoire et budgets de données cibles (16 configurations × 3 catégories)",
        scope="structural_protocol",
        aggregation="exact_per_category_and_configuration",
        source_rel="results/b1_finalisation/sixteen_methods/budgets_16_methods.csv",
        caption="Budgets mémoire (MiB) et budgets d'images normales cibles non étiquetées.",
        label="tab:budgets_16",
        col_formats={"bank_mib": "{:.4f}"},
    ))

    # 4. Seed 42 B1 ablation & Bootstrap
    abl_b1 = abl_df[
        (abl_df["scope"] == "photometric_shifts")
        & (abl_df["category"] == "global_macro")
        & (abl_df["ablation_block"] == "B1_contribution")
    ][["contrast_label", "delta_fpr", "delta_recall", "delta_f1_score", "delta_image_auroc", "delta_aupro"]].copy()
    for c in abl_b1.columns[1:]:
        abl_b1[c] = abl_b1[c] * 100.0
    abl_b1.columns = ["Contraste B1", "dFPR (pp)", "dRecall (pp)", "dF1 (pp)", "dAUROC (pp)", "dAUPRO (pp)"]
    generated.append(_write_table_pair(
        abl_b1, out_dir,
        stem="tab_ablation_b1_seed42_photometric_shifts",
        title="Ablation B1 à budget égal (seed 42, photometric_shifts, Global Macro)",
        scope="photometric_shifts",
        aggregation="paired_factorial_difference_global_macro",
        source_rel="results/b1_finalisation/ablations/factorial_ablations.csv",
        caption="Apport isolé de B1 (graine 42, en pp) à budget mémoire égal.",
        label="tab:ablation_b1_s42",
        col_formats={c: "{:+.2f}" for c in abl_b1.columns[1:]},
    ))

    b_prim = boot_df[
        (boot_df["scope"] == "photometric_shifts")
        & (boot_df["category"] == "global_macro")
        & (boot_df["contrast_role"] == "primary_confirmatory")
        & (boot_df["metric"].isin(["fpr", "recall", "f1_score"]))
    ][["diff_definition", "metric", "observed", "ci95_low", "ci95_high", "two_sided_boot_pvalue", "holm_adjusted_pvalue"]].copy()
    for c in ["observed", "ci95_low", "ci95_high"]:
        b_prim[c] = b_prim[c] * 100.0
    b_prim.columns = ["Contraste", "Métrique", "Delta (pp)", "IC95 bas (pp)", "IC95 haut (pp)", "p_boot", "p_Holm"]
    generated.append(_write_table_pair(
        b_prim, out_dir,
        stem="tab_bootstrap_primary_seed42",
        title="Bootstrap apparié (seed 42, B = 5 000, Holm-Bonferroni)",
        scope="photometric_shifts",
        aggregation="paired_clustered_stratified_bootstrap_B5000_fixed_thresholds",
        source_rel="results/b1_finalisation/statistical_validation/bootstrap_paired_contrasts.csv",
        caption="Contrastes primaires par bootstrap apparié (graine 42, B = 5 000, Holm-Bonferroni).",
        label="tab:bootstrap_s42",
        col_formats={"Delta (pp)": "{:+.2f}", "IC95 bas (pp)": "{:+.2f}", "IC95 haut (pp)": "{:+.2f}", "p_boot": "{:.4f}", "p_Holm": "{:.4f}"},
    ))

    # 5. Rebuilt PDF Table 5, Table 6 (drift), Table 7 (Bottle shading 0.8), Table 8 (Oracle)
    base_rows = []
    for cat in ("bottle", "grid", "toothbrush"):
        bp = PROJECT_DIR / "results" / "baseline" / cat / "baseline_metrics.csv"
        if bp.is_file():
            r = pd.read_csv(bp).iloc[0].to_dict()
            r["category"] = cat
            base_rows.append(r)
    if base_rows:
        t5 = pd.DataFrame(base_rows)
        keep = [c for c in ["category", "accuracy", "precision", "recall", "f1_score", "fpr", "image_auroc", "pixel_auroc", "aupro", "threshold"] if c in t5.columns]
        generated.append(_write_table_pair(
            t5[keep].copy(), out_dir,
            stem="tab_pdf05_vanilla_original_baseline",
            title="Reconstruction Tableau 5 PDF — Vanilla sous éclairage original",
            scope="original_unperturbed_baseline",
            aggregation="per_category_exact",
            source_rel="results/baseline/{bottle,grid,toothbrush}/baseline_metrics.csv",
            caption="Performances Vanilla (ResNet18) sous éclairage original.",
            label="tab:pdf05_vanilla",
            col_formats={c: "{:.4f}" for c in keep[1:]},
        ))

    t7 = cond_df[(cond_df["category"] == "bottle") & (cond_df["condition_slug"] == "directional_shading_0p8")].copy()
    t7["_ord"] = t7["method"].map(order_map)
    t7 = t7.sort_values("_ord")[["method", "fpr", "recall", "f1_score", "image_auroc", "pixel_auroc", "aupro"]]
    for c in t7.columns[1:]:
        t7[c] = t7[c] * 100.0
    t7.columns = ["Méthode", "FPR (%)", "Recall (%)", "F1 (%)", "Img AUROC (%)", "Pix AUROC (%)", "AUPRO (%)"]
    generated.append(_write_table_pair(
        t7, out_dir,
        stem="tab_pdf07_bottle_shading_0p8",
        title="Reconstruction Tableau 7 PDF — Bottle sous ombrage 0,8 (16 méthodes)",
        scope="single_condition: directional_shading_0p8",
        aggregation="exact_condition_metrics (bottle, 83 images test)",
        source_rel="results/b1_finalisation/sixteen_methods/metrics_by_condition_16_methods.csv",
        caption="Performances sur Bottle sous ombrage directionnel sévère 0,8 (en %).",
        label="tab:pdf07_bottle_shading",
        col_formats={c: "{:.2f}" for c in t7.columns[1:]},
    ))

    oracle_p = PROJECT_DIR / "results" / "global_comparison" / "oracle_comparison.csv"
    if oracle_p.is_file():
        odf = pd.read_csv(oracle_p)
        generated.append(_write_table_pair(
            odf, out_dir,
            stem="tab_pdf08_oracle_f1_comparison",
            title="Reconstruction Tableau 8 PDF — F1 initial, F1 oracle et gain (exports globaux historiques)",
            scope="historical_pre_b3_global_comparison",
            aggregation="as_recorded_in_oracle_comparison_csv",
            source_rel="results/global_comparison/oracle_comparison.csv",
            caption="Comparaison F1 initial vs F1 oracle historique (avant B3).",
            label="tab:pdf08_oracle",
            col_formats={c: "{:.4f}" for c in odf.select_dtypes("number").columns},
        ))

    # 6. Phase D Multiseed, Ablations, Bootstrap & Grid Diagnostic Tables
    if include_phase_d:
        ms_glob_p = PHASE_D_DIR / "statistical_validation" / "multiseed_method_summary_global.csv"
        if ms_glob_p.is_file():
            mg = pd.read_csv(ms_glob_p)
            for scope, sdesc in (("photometric_shifts", "20 conditions perturbées"), ("all_conditions", "25 conditions")):
                sub = mg[mg["scope"] == scope].copy()
                sub["_o"] = sub["method"].map(order_map)
                sub = sub.sort_values("_o")
                rows_fmt = []
                for _, r in sub.iterrows():
                    rows_fmt.append({
                        "Méthode": r["method"],
                        "FPR mean±sd (%)": f"{r['fpr_mean']*100:.2f} ± {r['fpr_std']*100:.2f}",
                        "Recall mean±sd (%)": f"{r['recall_mean']*100:.2f} ± {r['recall_std']*100:.2f}",
                        "F1 mean±sd (%)": f"{r['f1_score_mean']*100:.2f} ± {r['f1_score_std']*100:.2f}",
                        "F1 [min, max] (%)": f"[{r['f1_score_min']*100:.2f}, {r['f1_score_max']*100:.2f}]",
                        "AUROC mean±sd (%)": f"{r['image_auroc_mean']*100:.2f} ± {r['image_auroc_std']*100:.2f}",
                        "AUPRO mean±sd (%)": f"{r['aupro_mean']*100:.2f} ± {r['aupro_std']*100:.2f}",
                    })
                generated.append(_write_table_pair(
                    pd.DataFrame(rows_fmt), out_dir,
                    stem=f"tab_phase_d_multiseed_global_{scope}",
                    title=f"Phase D — 16 configurations sur 3 graines (42, 123, 456) — {sdesc}",
                    scope=scope,
                    aggregation="inter_seed_mean_std_K3_global_macro",
                    source_rel="results/phase_d/statistical_validation/multiseed_method_summary_global.csv",
                    caption=f"Synthèse multi-graines (K=3 : 42, 123, 456) des 16 configurations sur {sdesc} (en %).",
                    label=f"tab:multiseed_{scope}",
                ))

            # Per-seed individual F1 & FPR table on photometric_shifts
            sub_p = mg[mg["scope"] == "photometric_shifts"].copy()
            sub_p["_o"] = sub_p["method"].map(order_map)
            sub_p = sub_p.sort_values("_o")
            per_seed = pd.DataFrame({
                "Méthode": sub_p["method"],
                "FPR s42 (%)": sub_p["fpr_seed_42"] * 100.0,
                "FPR s123 (%)": sub_p["fpr_seed_123"] * 100.0,
                "FPR s456 (%)": sub_p["fpr_seed_456"] * 100.0,
                "F1 s42 (%)": sub_p["f1_score_seed_42"] * 100.0,
                "F1 s123 (%)": sub_p["f1_score_seed_123"] * 100.0,
                "F1 s456 (%)": sub_p["f1_score_seed_456"] * 100.0,
                "F1 Student IC95 (%)": [
                    f"[{lo*100:.2f}, {hi*100:.2f}]"
                    for lo, hi in zip(sub_p["f1_score_student_ci95_low"], sub_p["f1_score_student_ci95_high"])
                ],
            })
            generated.append(_write_table_pair(
                per_seed, out_dir,
                stem="tab_phase_d_per_seed_42_123_456_photometric_shifts",
                title="Phase D — Résultats individuels des 3 graines (42, 123, 456) et IC Student 95 % (K=3, t=4,303)",
                scope="photometric_shifts",
                aggregation="per_seed_global_macro_and_student_t_df2",
                source_rel="results/phase_d/statistical_validation/multiseed_method_summary_global.csv",
                caption="Résultats individuels par graine (42, 123, 456) et IC Student à 95 % (K=3, ddl=2, t=4,303).",
                label="tab:per_seed_3",
                col_formats={c: "{:.2f}" for c in per_seed.columns[1:7]},
            ))

        ms_abl_p = PHASE_D_DIR / "ablations" / "multiseed_factorial_ablations.csv"
        if ms_abl_p.is_file():
            ma = pd.read_csv(ms_abl_p)
            sub_a = ma[
                (ma["scope"] == "photometric_shifts")
                & (ma["category"] == "global_macro")
                & (ma["ablation_block"] == "B1_contribution")
                & (ma["metric"].isin(["fpr", "recall", "f1_score", "image_auroc"]))
            ][["contrast_label", "metric", "diff_seed_42", "diff_seed_123", "diff_seed_456", "mean_diff", "std_diff", "stability_class"]].copy()
            for c in ("diff_seed_42", "diff_seed_123", "diff_seed_456", "mean_diff", "std_diff"):
                sub_a[c] = sub_a[c] * 100.0
            sub_a.columns = ["Contraste B1", "Métrique", "s42 (pp)", "s123 (pp)", "s456 (pp)", "Moy (pp)", "SD (pp)", "Stabilité"]
            generated.append(_write_table_pair(
                sub_a, out_dir,
                stem="tab_phase_d_multiseed_ablation_b1",
                title="Phase D — Stabilité inter-graines des ablations B1 (photometric_shifts, Global Macro)",
                scope="photometric_shifts",
                aggregation="paired_per_seed_difference_K3",
                source_rel="results/phase_d/ablations/multiseed_factorial_ablations.csv",
                caption="Différences appariées B1 − Vanilla sur les trois graines (42, 123, 456) et classification de stabilité.",
                label="tab:ms_ablation_b1",
                col_formats={"s42 (pp)": "{:+.2f}", "s123 (pp)": "{:+.2f}", "s456 (pp)": "{:+.2f}", "Moy (pp)": "{:+.2f}", "SD (pp)": "{:.2f}"},
            ))

        ms_boot_p = PHASE_D_DIR / "statistical_validation" / "multiseed_bootstrap_paired_contrasts.csv"
        if ms_boot_p.is_file():
            mb = pd.read_csv(ms_boot_p)
            sub_b = mb[(mb["category"] == "global_macro") & (mb["metric"].isin(["fpr", "recall", "f1_score"]))][
                ["contrast_label", "metric", "observed_3seed_mean_diff", "boot_ci95_low", "boot_ci95_high", "two_sided_boot_pvalue", "holm_adjusted_pvalue"]
            ].copy()
            for c in ("observed_3seed_mean_diff", "boot_ci95_low", "boot_ci95_high"):
                sub_b[c] = sub_b[c] * 100.0
            sub_b.columns = ["Contraste", "Métrique", "Delta 3-graines (pp)", "IC95 bas (pp)", "IC95 haut (pp)", "p_boot", "p_Holm"]
            generated.append(_write_table_pair(
                sub_b, out_dir,
                stem="tab_phase_d_multiseed_bootstrap_contrasts",
                title="Phase D — Bootstrap apparié en grappes d'images sur la moyenne des 3 graines (B = 5 000, Holm-Bonferroni)",
                scope="photometric_shifts",
                aggregation="paired_original_image_clustered_bootstrap_3seeds_B5000",
                source_rel="results/phase_d/statistical_validation/multiseed_bootstrap_paired_contrasts.csv",
                caption="Validation bootstrap en grappes d'images originales appariée sur les 3 graines (B = 5 000, seuils fixés, Holm-Bonferroni).",
                label="tab:ms_bootstrap",
                col_formats={"Delta 3-graines (pp)": "{:+.2f}", "IC95 bas (pp)": "{:+.2f}", "IC95 haut (pp)": "{:+.2f}", "p_boot": "{:.4f}", "p_Holm": "{:.4f}"},
            ))

        grid_fn_p = PHASE_D_DIR / "grid_diagnostics" / "grid_fn_by_defect_type.csv"
        if grid_fn_p.is_file():
            gdf = pd.read_csv(grid_fn_p)
            sub_g = gdf[(gdf["scope"] == "photometric_shifts") & (gdf["method"].str.contains(r"\+B3"))].pivot(
                index="method", columns="defect_type", values="recall"
            ).reindex([m for m in METHOD_ORDER_16 if "+B3" in m]) * 100.0
            sub_g = sub_g.reset_index().rename(columns={"method": "Méthode B3"})
            generated.append(_write_table_pair(
                sub_g, out_dir,
                stem="tab_phase_d_grid_recall_by_defect_type",
                title="Phase D — Diagnostic Grid : Recall (%) par type de défaut (8 méthodes B3, photometric_shifts)",
                scope="photometric_shifts (grid, 57 anomalies × 20 conditions)",
                aggregation="exact_recall_per_defect_type",
                source_rel="results/phase_d/grid_diagnostics/grid_fn_by_defect_type.csv",
                caption="Recall (%) par type de défaut sur Grid pour les 8 configurations conformes B3.",
                label="tab:grid_defect_recall",
                col_formats={c: "{:.2f}" for c in sub_g.columns[1:]},
            ))

        coral_ab_p = PHASE_D_DIR / "grid_diagnostics" / "coral_diagnostic_ablation_results.csv"
        if coral_ab_p.is_file():
            cadf = pd.read_csv(coral_ab_p)
            sub_ca = (
                cadf[cadf["memory_bank"] == "B1"]
                .groupby(["variant_id", "active_layers"], sort=False)[["b3_threshold", "fpr_b3", "recall_b3", "f1_b3", "image_auroc", "aupro"]]
                .mean()
                .reset_index()
            )
            for c in ("fpr_b3", "recall_b3", "f1_b3", "image_auroc", "aupro"):
                sub_ca[c] = sub_ca[c] * 100.0
            sub_ca.columns = ["Variante diagnostique (exploratoire)", "Couches", "Seuil B3", "FPR (%)", "Recall (%)", "F1 (%)", "AUROC (%)", "AUPRO (%)"]
            generated.append(_write_table_pair(
                sub_ca, out_dir,
                stem="tab_phase_d_coral_exploratory_ablations_grid",
                title="Phase D — Ablations diagnostiques exploratoires CORAL sur Grid (B1, moy. 3 conditions)",
                scope="exploratory_3_conditions: brightness_1, brightness_0p5, directional_shading_0p8",
                aggregation="mean_over_3_diagnostic_conditions (exploratory only)",
                source_rel="results/phase_d/grid_diagnostics/coral_diagnostic_ablation_results.csv",
                caption="Ablations diagnostiques exploratoires de la régularisation ridge et des couches CORAL sur Grid (ne remplace pas CORAL historique).",
                label="tab:coral_diag_grid",
                col_formats={"Seuil B3": "{:.3f}", "FPR (%)": "{:.2f}", "Recall (%)": "{:.2f}", "F1 (%)": "{:.2f}", "AUROC (%)": "{:.2f}", "AUPRO (%)": "{:.2f}"},
            ))

    # 7. Explicit reconciliation of all 13 PDF tables
    reconciliation = [
        {"pdf_table": "Tableau 1 (p. 7)", "title": "Taille des banques nominales", "status": "reconstructed_and_extended_to_16", "generated_stem": "tab_budgets_memory_and_target"},
        {"pdf_table": "Tableau 2 (p. 10)", "title": "Effectifs des partitions nominales et test", "status": "reconstructed_from_splits_csv", "generated_stem": "tab_budgets_memory_and_target"},
        {"pdf_table": "Tableau 3 (p. 10)", "title": "Statistiques photométriques sur le train nominal", "status": "static_dataset_metadata_not_evaluation_csv", "generated_stem": None},
        {"pdf_table": "Tableau 4 (p. 13)", "title": "Facteurs de perturbation", "status": "static_protocol_config_in_src_lighting_shift", "generated_stem": None},
        {"pdf_table": "Tableau 5 (p. 15)", "title": "Performances Vanilla sous éclairage original", "status": "reproduced_exact_from_baseline_csv", "generated_stem": "tab_pdf05_vanilla_original_baseline"},
        {"pdf_table": "Tableau 6 (p. 16)", "title": "Réduction relative de dérive B2-A", "status": "reconstructible_via_bottle_reconstructed_exports_and_b2_drift", "generated_stem": None},
        {"pdf_table": "Tableau 7 (p. 17)", "title": "Bottle sous ombrage 0,8", "status": "reproduced_and_extended_to_16", "generated_stem": "tab_pdf07_bottle_shading_0p8"},
        {"pdf_table": "Tableau 8 (p. 18)", "title": "F1 initial, F1 oracle et gain", "status": "reproduced_from_historical_oracle_csv", "generated_stem": "tab_pdf08_oracle_f1_comparison"},
        {"pdf_table": "Tableau 9 (p. 19)", "title": "Performances macro sur conditions perturbées", "status": "reproduced_and_extended_to_16_and_3seeds", "generated_stem": "tab_16_methods_global_photometric_shifts"},
        {"pdf_table": "Tableau 10 (p. 22)", "title": "Bottle avant/après B3", "status": "reproduced_and_extended_to_16", "generated_stem": "tab_category_bottle_photometric_shifts"},
        {"pdf_table": "Tableau 11 (p. 22)", "title": "Grid avant/après B3 (incl. CORAL+B3 = 4,39 %)", "status": "reproduced_and_extended_to_16", "generated_stem": "tab_category_grid_photometric_shifts"},
        {"pdf_table": "Tableau 12 (p. 22)", "title": "Toothbrush avant/après B3", "status": "reproduced_and_extended_to_16", "generated_stem": "tab_category_toothbrush_photometric_shifts"},
        {"pdf_table": "Tableau 13 (p. 27)", "title": "Synthèse exigences, preuves et travaux restants", "status": "superseded_by_PROFESSOR_FEEDBACK_RESPONSE_md", "generated_stem": None},
    ]
    (out_dir / "pdf_13_tables_reconciliation.json").write_text(
        json.dumps({"schema_version": 1, "pdf_source": "reports/LightShift_Rapport_Avancement_Final.pdf", "reconciliation": reconciliation}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "schema_version": 2,
        "total_tables_generated": len(generated),
        "include_phase_d": include_phase_d,
        "tables": generated,
        "pdf_13_tables_reconciliation_file": (out_dir / "pdf_13_tables_reconciliation.json").relative_to(PROJECT_DIR).as_posix(),
    }
    (out_dir / "tables_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible Markdown and LaTeX scientific tables.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--no-phase-d", action="store_true")
    args = parser.parse_args()
    summary = generate_all_tables(out_dir=args.out_dir, include_phase_d=not args.no_phase_d)
    print(json.dumps({"total_tables_generated": summary["total_tables_generated"], "out_dir": str(args.out_dir)}, indent=2))


if __name__ == "__main__":
    main()
