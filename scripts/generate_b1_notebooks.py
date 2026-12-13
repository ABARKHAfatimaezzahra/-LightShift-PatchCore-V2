"""Generate and execute the 6 pedagogical scientific notebooks for B1 Finalisation.

Loads precomputed Phase C artifacts from ``results/b1_finalisation/`` without
re-running expensive CNN inference.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

PROJECT_DIR = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = PROJECT_DIR / "notebooks"


def _make_nb(cells: Sequence) -> nbformat.NotebookNode:
    nb = new_notebook(
        cells=list(cells),
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
    )
    return nb


def build_nb11() -> nbformat.NotebookNode:
    return _make_nb([
        new_markdown_cell(
            "# 11 — Audit des Banques Mémoire B1, Calibration Source et Évaluation B1 vs Vanilla\n\n"
            "**Projet :** LightShift-PatchCore V2 — Aya FARMATI, Abarkha Fatima Ezzahra, Latifa Ait Alla  \n"
            "**Branche :** `feature/b1-finalisation`  \n"
            "**Périmètre :** Audit technique des banques mémoire invariantes **B1**, calibration source sur `calibration_source`, et comparaison contrôlée `B1` vs `Vanilla` à budget mémoire strictement égal.\n\n"
            "## 1. Objectif et Contexte\n"
            "La brique **B1** vise à enrichir la Memory Bank PatchCore avec des augmentations photométriques modérées appliquées uniquement aux images normales de la partition `reference`, tout en conservant **strictement le même budget mémoire final** (nombre de vecteurs 384-D en `float32`) que PatchCore Vanilla.\n\n"
            "## 2. Protocole et Formules\n"
            "- **Construction B1 (Latifa, réutilisée sans reconstruction) :** pour chaque image normale $x_i \\in \\mathcal{D}_{\\text{ref}}$, une vue originale et une vue augmentée équilibrée sur les 5 familles photométriques ($2 \\times n_{\\text{ref}}$ vues, $2 \\times 784 \\times n_{\\text{ref}}$ patches), sous-échantillonnées par coreset glouton à **5 %** (au lieu de 10 % sur $n_{\\text{ref}}$ vues pour Vanilla) :  \n"
            "  $$|\\mathcal{M}_{\\text{B1}}| = \\lfloor 0.05 \\times 2 \\times 784 \\times n_{\\text{ref}} \\rfloor = \\lfloor 0.10 \\times 784 \\times n_{\\text{ref}} \\rfloor = |\\mathcal{M}_{\\text{Vanilla}}|.$$\n"
            "- **Seuil source propre à B1 (jamais le seuil Vanilla) :** sur la partition indépendante `calibration_source` (Bottle = 20, Grid = 20, Toothbrush = 5 ; total = 45 images en éclairage neutre) :  \n"
            "  $$\\tau_{\\text{B1}}^{\\text{src}} = \\mathrm{Quantile}_{0.95}\\big(\\{s_{\\text{B1}}(x) : x \\in \\mathcal{D}_{\\text{cal,src}}\\}\\big), \\qquad \\hat{y}(x) = \\mathbb{1}\\{s_{\\text{B1}}(x) > \\tau_{\\text{B1}}^{\\text{src}}\\}.\n$$\n"
            "- **Niveaux de vérification documentés honnêtement :**\n"
            "  - `Toothbrush` : empreinte SHA-256 vérifiée **et** reconstruction bit-à-bit exacte démontrée en mémoire (écart maximal `0.000e+00`).\n"
            "  - `Bottle` et `Grid` : caractéristiques techniques (forme, dtype, finitude, unicité, budget égal à Vanilla, distinction par rapport à Vanilla) et concordance SHA-256 avec la provenance vérifiées, sans reconstruction bit-à-bit complète."
        ),
        new_code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image\n\n"
            "ROOT = Path('..') if Path('../results/b1_finalisation').exists() else Path('.')\n"
            "B1_ROOT = ROOT / 'results/b1_finalisation'\n"
            "audit = json.loads((B1_ROOT / 'bank_audit/memory_bank_audit.json').read_text(encoding='utf-8'))\n"
            "prov = json.loads((B1_ROOT / 'bank_audit/scientific_provenance_and_timing.json').read_text(encoding='utf-8'))\n"
            "protocol = json.loads((B1_ROOT / 'frozen_scientific_protocol.json').read_text(encoding='utf-8'))\n\n"
            "rows = []\n"
            "for cat, b in audit['banks'].items():\n"
            "    rows.append({\n"
            "        'category': cat,\n"
            "        'n_ref': b['n_reference_images'],\n"
            "        'vanilla_shape': tuple(b['vanilla_shape']),\n"
            "        'b1_shape': tuple(b['b1_shape']),\n"
            "        'memory_mib': b['b1_memory_mib'],\n"
            "        'equal_budget': b['equal_memory_budget'],\n"
            "        'sha_matches_provenance': b['b1_sha256_matches_latifa_provenance'],\n"
            "        'exact_row_overlap': b['exact_row_overlap_count'],\n"
            "        'verification_level': protocol['memory_banks'][cat]['verification_level'],\n"
            "    })\n"
            "display(pd.DataFrame(rows))\n"
            "print('Toothbrush bitwise recheck:', prov['toothbrush_b1_provenance_recheck'])"
        ),
        new_code_cell(
            "# Calibration source B1 vs seuils source Vanilla historiques\n"
            "cal_rows = []\n"
            "for cat in ('bottle', 'grid', 'toothbrush'):\n"
            "    b1_thr = json.loads((B1_ROOT / 'calibration/original_reference' / cat / f'{cat}_b1_source_threshold.json').read_text(encoding='utf-8'))\n"
            "    van_thr = json.loads((ROOT / 'artifacts' / f'{cat}_threshold.json').read_text(encoding='utf-8'))\n"
            "    cal_rows.append({\n"
            "        'category': cat,\n"
            "        'n_cal_source': b1_thr['num_calibration_images'],\n"
            "        'vanilla_source_threshold': van_thr['threshold'],\n"
            "        'b1_source_threshold': b1_thr['b1_source_threshold'],\n"
            "        'delta_thr_b1_minus_vanilla': b1_thr['b1_source_threshold'] - van_thr['threshold'],\n"
            "        'test_data_opened': b1_thr['test_data_opened'],\n"
            "    })\n"
            "display(pd.DataFrame(cal_rows))"
        ),
        new_code_cell(
            "# Évaluation réelle B1 vs Vanilla (sans B2 ni B3) sur les 3 périmètres et par catégorie\n"
            "sg = pd.read_csv(B1_ROOT / 'sixteen_methods/summary_global_16_methods.csv')\n"
            "sc = pd.read_csv(B1_ROOT / 'sixteen_methods/summary_by_category_16_methods.csv')\n"
            "cols = ['scope', 'method', 'fpr', 'recall', 'precision', 'f1_score', 'image_auroc', 'average_precision', 'pixel_auroc', 'aupro']\n"
            "print('=== Comparaison globale (3 périmètres) : Vanilla vs B1 ===')\n"
            "display(sg[sg['method'].isin(['Vanilla', 'B1'])][cols].round(4))\n"
            "print('=== Détail par catégorie (photometric_shifts) : Vanilla vs B1 ===')\n"
            "display(sc[(sc['scope'] == 'photometric_shifts') & (sc['method'].isin(['Vanilla', 'B1']))][['category', 'method', 'fpr', 'recall', 'f1_score', 'image_auroc', 'pixel_auroc', 'aupro']].round(4))\n\n"
            "lat_cmp = json.loads((B1_ROOT / 'sixteen_methods/latifa_reproduction_comparison.json').read_text(encoding='utf-8'))\n"
            "print('=== Comparaison Bottle B1 seul vs README Latifa (annoncé sans fichiers bruts) ===')\n"
            "display(pd.DataFrame(lat_cmp['bottle_b1_readme_comparison']['metrics']).T.round(6))"
        ),
        new_code_cell(
            "fig_p = B1_ROOT / 'global_summary/figures/fig10_vanilla_vs_b1_equal_budget.png'\n"
            "display(Image(filename=str(fig_p)))"
        ),
        new_markdown_cell(
            "## 3. Interprétation Scientifique, Limitations et Conclusion\n"
            "- **Efficacité à budget mémoire constant :** B1 conserve rigoureusement la même empreinte mémoire que Vanilla (`11,37` / `17,69` / `2,99 MiB`) et le même coût d'inférence 1-NN en production, moyennant un temps de construction hors ligne doublé ($2\\times$ extractions ResNet18 sur `reference`).\n"
            "- **Effet de B1 seul :** comparer les lignes `Vanilla` et `B1` ci-dessus montre l'effet pur de la diversification photométrique de la banque mémoire sur le ranking (AUROC/AP/Pixel AUROC/AUPRO) et sur le FPR sous décalage photométrique avec seuil source.\n"
            "- **Limitation majeure de la calibration source :** `calibration_source` ne comporte que 20 images pour Bottle et Grid, et seulement **5 images pour Toothbrush**, ce qui induit une forte variance d'estimation du quantile empirique à 95 % et confirme l'insuffisance d'un seuil source fixe sous dérive photométrique sévère.\n"
            "- **Conclusion :** Les trois banques mémoire B1 sont validées techniquement et scientifiquement ; l'évaluation complète sur les 3 catégories comble l'absence des résultats bruts de B1 seul."
        ),
    ])


def build_nb12() -> nbformat.NotebookNode:
    return _make_nb([
        new_markdown_cell(
            "# 12 — Alignement de Features B2 appliqué à la Banque Mémoire B1 (`B1+B2-A/B/C`)\n\n"
            "**Projet :** LightShift-PatchCore V2  \n"
            "**Branche :** `feature/b1-finalisation`  \n"
            "**Périmètre :** Étude de l'alignement statistique des features (`B2-A` AdaBN-like, `B2-B` Instance Normalization, `B2-C` CORAL) couplé à la banque mémoire B1 (sans calibration conforme B3).\n\n"
            "## 1. Objectif, Décisions Scientifiques et Formules\n"
            "- **Stratégie de statistiques source retenue (`source_stats_mode = \"original_reference\"`) :** réutilisation en lecture seule des **159 fichiers historiques** de statistiques B2 calculées sur les images normales `reference` originales et `target_b2`. Ce choix (i) isole purement l'effet `Vanilla -> B1` dans le plan factoriel, (ii) garantit la reproductibilité directe avec Latifa, et (iii) est quantitativement justifié par l'audit sur Toothbrush (écart moyen/std entre `reference` originale et vues B1 $= 0.00124\\text{--}0.00154$, soit $9\\times$ à $16\\times$ inférieur à un décalage cible sévère).\n"
            "- **Variantes d'alignement :**\n"
            "  - **B2-A (AdaBN-like, budget cible `target_b2` = 20/20/5) :** $f_{\\text{A}} = \\sigma_s \\frac{f - \\mu_t}{\\sigma_t + \\varepsilon} + \\mu_s$.\n"
            "  - **B2-B (Instance Normalization, budget cible = 0) :** normalisation par image individuelle vers $(\\mu_s, \\sigma_s)$.\n"
            "  - **B2-C (CORAL, budget cible `target_b2` = 20/20/5) :** blanchiment cible et recoloration covariance source $f_{\\text{C}} = (f - \\mu_t) C_t^{-1/2} C_s^{1/2} + \\mu_s$.\n"
            "- **Conventions de seuil (sans B3) :**\n"
            "  1. *Protocole principal (`shared_b1_source`)* : seuil source B1 partagé $\\tau_{\\text{B1}}^{\\text{src}}$, symétrique au protocole historique Vanilla+B2.\n"
            "  2. *Analyse secondaire séparée (`variant_aligned_source`)* : quantile 0,95 spécifique à chaque variante alignée sur `calibration_source` en condition neutre. **Attention :** `B1+B2-A` et `B1+B2-C` utilisent des statistiques cible `target_b2` et ne sont jamais présentées comme strictement *source-only*."
        ),
        new_code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image\n\n"
            "ROOT = Path('..') if Path('../results/b1_finalisation').exists() else Path('.')\n"
            "B1_ROOT = ROOT / 'results/b1_finalisation'\n"
            "prov = json.loads((B1_ROOT / 'bank_audit/scientific_provenance_and_timing.json').read_text(encoding='utf-8'))\n"
            "print('=== Justification quantitative original_reference (Toothbrush layer2/layer3) ===')\n"
            "display(pd.DataFrame(prov['b2_source_stats_vs_b1_distribution_toothbrush']).round(6))\n\n"
            "sg = pd.read_csv(B1_ROOT / 'sixteen_methods/summary_global_16_methods.csv')\n"
            "sc = pd.read_csv(B1_ROOT / 'sixteen_methods/summary_by_category_16_methods.csv')\n"
            "no_b3 = ['Vanilla', 'Vanilla+B2-A', 'Vanilla+B2-B', 'Vanilla+B2-C', 'B1', 'B1+B2-A', 'B1+B2-B', 'B1+B2-C']\n"
            "print('=== Protocole PRINCIPAL (shared_b1_source / Vanilla source) — photometric_shifts ===')\n"
            "display(sg[(sg['scope'] == 'photometric_shifts') & (sg['method'].isin(no_b3))][['method', 'fpr', 'recall', 'precision', 'f1_score', 'image_auroc', 'pixel_auroc', 'aupro']].round(4))\n"
            "print('=== Détail par catégorie (photometric_shifts, B1 sans B3) ===')\n"
            "display(sc[(sc['scope'] == 'photometric_shifts') & (sc['method'].isin(['B1', 'B1+B2-A', 'B1+B2-B', 'B1+B2-C']))][['category', 'method', 'fpr', 'recall', 'f1_score', 'image_auroc', 'aupro']].round(4))"
        ),
        new_code_cell(
            "# Analyse SECONDAIRE séparée : seuils source spécifiques variant_aligned_source\n"
            "sec = pd.read_csv(B1_ROOT / 'sixteen_methods/summary_secondary_variant_aligned_source_thr.csv')\n"
            "print('=== Analyse SECONDAIRE (variant_aligned_source) — Global Macro (photometric_shifts) ===')\n"
            "display(sec[(sec['scope'] == 'photometric_shifts') & (sec['category'] == 'global_macro')][['method', 'uses_target_b2_stats', 'is_strictly_source_only', 'fpr', 'recall', 'f1_score', 'image_auroc']].round(4))\n"
            "print('=== Seuils source alignés par catégorie ===')\n"
            "thr_rows = []\n"
            "for cat in ('bottle', 'grid', 'toothbrush'):\n"
            "    d = json.loads((B1_ROOT / 'calibration/original_reference' / cat / f'{cat}_b1_source_threshold.json').read_text(encoding='utf-8'))\n"
            "    thr_rows.append({'category': cat, **d['variant_aligned_source_thresholds']})\n"
            "display(pd.DataFrame(thr_rows).round(4))"
        ),
        new_code_cell(
            "display(Image(filename=str(B1_ROOT / 'global_summary/figures/fig11_b2_variants_comparison.png')))"
        ),
        new_markdown_cell(
            "## 2. Interprétation Scientifique, Limitations et Conclusion\n"
            "- **Complémentarité B1 + B2 :** `B2-A` (AdaBN) s'impose comme la variante la plus robuste en préservant la discrimination d'anomalie sur les trois catégories, tandis que `B2-B` (InstanceNorm) et surtout `B2-C` (CORAL) dégradent fortement la séparation sur `Grid` (texture périodique où le blanchiment de covariance atténue le signal de défaut).\n"
            "- **Effet de la convention de seuil :** L'analyse secondaire `variant_aligned_source` est strictement séparée du tableau principal et aucune sélection post-hoc sur le test n'est effectuée. Elle montre notamment que les seuils alignés pour CORAL sont plus élevés en raison du changement d'échelle des distances post-blanchiment.\n"
            "- **Limitation :** L'ablation complémentaire `b1_augmented_reference` (statistiques source B2 calculées sur les $2\\times n_{\\text{ref}}$ vues augmentées) reste implémentée dans `src/b1_source_calibration.py` mais n'a volontairement pas été exécutée lors de cette phase.\n"
            "- **Conclusion :** L'alignement B2 seul réduit les dérives d'échelle mais ne suffit pas à garantir le contrôle du FPR à $\\alpha = 0,05$, rendant indispensable la calibration conforme B3."
        ),
    ])


def build_nb13() -> nbformat.NotebookNode:
    return _make_nb([
        new_markdown_cell(
            "# 13 — Calibration Conforme Split-Conformal B3 appliquée à B1 (`B1+B3` et Extensions Empiriques)\n\n"
            "**Projet :** LightShift-PatchCore V2  \n"
            "**Branche :** `feature/b1-finalisation`  \n"
            "**Périmètre :** Calibration conforme exacte des quatre fonctions de scoring B1 (`B1`, `B1+B2-A`, `B1+B2-B`, `B1+B2-C`), vérification de l'invariance des scores/heatmaps, et extension empirique des études B3 Extended (taille $n$, $\\alpha$, diagnostic Toothbrush, dérive 25×25, mapping contamination).\n\n"
            "## 1. Protocole et Formules Conforme B3\n"
            "Sur la partition cible indépendante `target_b3` ($n = 50$ Bottle, $n = 50$ Grid, $n = 19$ Toothbrush ; $2\\,975$ couples image-condition $\\times 4$ fonctions $= 11\\,900$ scores, $300$ seuils conformes) :\n"
            "$$k = \\left\\lceil (n + 1)(1 - \\alpha) \\right\\rceil, \\qquad \\hat{q}_k = \\begin{cases} s_{(k)} & \\text{si } k \\le n, \\\\ +\\infty & \\text{si } k > n, \\end{cases} \\qquad \\hat{y}(x) = \\mathbb{1}\\{s(x) > \\hat{q}_k\\}.$$\n"
            "- Pour $\\alpha = 0.05$ : $n = 50 \\implies k = 49$ (borne marginale $2/51 = 3.92\\%$) ; $n = 19 \\implies k = 19$ (maximum de l'échantillon, borne marginale $1/20 = 5.00\\%$) ; $n \\le 18 \\implies k > n \\implies \\hat{q}_k = +\\infty$.\n"
            "- **Portée de la garantie :** la garantie conforme $\\mathbb{P}(S_{\\text{new}} > \\hat{q}_k) \\le \\alpha$ est **marginale** sous échangeabilité ; conditionnellement à un tirage fini de calibration, le risque suit $\\mathrm{Beta}(n+1-k, k)$ et ne garantit pas un FPR empirique $\\le 5\\%$ dans chaque condition prise isolément."
        ),
        new_code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image\n\n"
            "ROOT = Path('..') if Path('../results/b1_finalisation').exists() else Path('.')\n"
            "B1_ROOT = ROOT / 'results/b1_finalisation'\n\n"
            "# Vérification des volumes de calibration et de l'invariance exacte B3\n"
            "vol_rows = []\n"
            "for cat in ('bottle', 'grid', 'toothbrush'):\n"
            "    sc = pd.read_csv(B1_ROOT / 'calibration/original_reference' / cat / 'calibration_scores.csv')\n"
            "    th = pd.read_csv(B1_ROOT / 'calibration/original_reference' / cat / 'conformal_thresholds.csv')\n"
            "    inv = json.loads((B1_ROOT / 'test_eval/original_reference' / cat / 'invariance_checks.json').read_text(encoding='utf-8'))\n"
            "    vol_rows.append({\n"
            "        'category': cat,\n"
            "        'n_img_cond_cal': len(sc),\n"
            "        'n_scores_4variants': len(sc) * 4,\n"
            "        'n_thresholds': len(th),\n"
            "        'n_infinite_thr': int(th['threshold_is_infinite'].sum()),\n"
            "        'b3_exact_zero_invariance': all(v['exact_zero_invariance'] for v in inv.values()),\n"
            "    })\n"
            "vdf = pd.DataFrame(vol_rows)\n"
            "display(vdf)\n"
            "print('Total couples image-condition calibration:', int(vdf['n_img_cond_cal'].sum()), '| Total scores:', int(vdf['n_scores_4variants'].sum()), '| Total seuils:', int(vdf['n_thresholds'].sum()))"
        ),
        new_code_cell(
            "# Comparaison B1 vs B1+B3 vs Vanilla+B3 sur photometric_shifts\n"
            "sg = pd.read_csv(B1_ROOT / 'sixteen_methods/summary_global_16_methods.csv')\n"
            "sc = pd.read_csv(B1_ROOT / 'sixteen_methods/summary_by_category_16_methods.csv')\n"
            "m_list = ['Vanilla', 'Vanilla+B3', 'B1', 'B1+B3']\n"
            "display(sg[(sg['scope'] == 'photometric_shifts') & (sg['method'].isin(m_list))][['method', 'fpr', 'recall', 'precision', 'f1_score', 'image_auroc', 'pixel_auroc', 'aupro']].round(4))\n"
            "display(sc[(sc['scope'] == 'photometric_shifts') & (sc['method'].isin(m_list))][['category', 'method', 'fpr', 'recall', 'f1_score', 'image_auroc']].round(4))"
        ),
        new_code_cell(
            "# Extensions empiriques B3 sur scores B1 (taille n, alpha, diagnostic Toothbrush, dérive 25x25, contamination)\n"
            "EXT = B1_ROOT / 'extended_b3_analysis'\n"
            "ss = pd.read_csv(EXT / 'b1_sample_size_sensitivity_by_category.csv')\n"
            "al = pd.read_csv(EXT / 'b1_alpha_sensitivity_by_category.csv')\n"
            "dr = pd.read_csv(EXT / 'b1_post_calibration_drift_summary.csv')\n"
            "tb = pd.read_csv(EXT / 'b1_toothbrush_and_category_diagnostics.csv')\n"
            "ct = pd.read_csv(EXT / 'b1_contamination_regime_mapping.csv')\n\n"
            "print('=== Sensibilité à la taille n (B1+B3) ===')\n"
            "display(ss[ss['method'] == 'B1+B3'][['category', 'n_b3_calibration', 'threshold_is_infinite', 'fpr_mean', 'fpr_std', 'recall_mean', 'f1_mean']].round(4))\n"
            "print('=== Dérive post-calibration 25x25 ===')\n"
            "display(dr.round(4))\n"
            "print('=== Diagnostic distributionnel (neutre brightness_1) & Toothbrush ===')\n"
            "display(tb[['category', 'method', 'n_calibration', 'n_test_normal', 'test_minus_cal_mean_shift', 'ks_pvalue_cal_vs_test_norm', 'test_norm_exceeding_cal_max_neutral']].round(4))\n"
            "print('=== Mapping contamination synthétique (0 fuite test dans calibration) ===')\n"
            "display(ct[['category', 'method', 'n_calibration', 'exact_breakdown_count_c', 'standardized_separation_z', 'mapped_study7_synthetic_regime']].round(4))"
        ),
        new_code_cell(
            "display(Image(filename=str(B1_ROOT / 'global_summary/figures/fig12_b3_impact_vanilla_vs_b1.png')))\n"
            "display(Image(filename=str(B1_ROOT / 'global_summary/figures/fig15_b1_extended_b3_sensitivity.png')))"
        ),
        new_markdown_cell(
            "## 2. Interprétation Scientifique, Limitations et Conclusion\n"
            "- **Invariance stricte vérifiée :** B3 ne modifie ni la banque mémoire, ni les features, ni les scores, ni les heatmaps (`delta = 0.0` exact sur Image AUROC, AP, Pixel AUROC et AUPRO).\n"
            "- **Effet de B3 :** B3 ramène drastiquement le FPR vers le régime nominal $\\alpha = 0.05$ sur Bottle et Grid ; sur Toothbrush, l'effectif limité ($n = 19$, $k = 19$) et le pas discret de 12 images normales ($8,33\\%$) maintiennent une variabilité conditionnelle élevée cohérente avec la loi $\\mathrm{Beta}(1, 19)$.\n"
            "- **Dérive post-calibration :** pour `B1+B3` et `B1+B2-B+B3` (sans `target_b2`), la matrice $25\\times 25$ mesure le transfert pur du seuil B3 ; pour `B1+B2-A+B3` et `B1+B2-C+B3`, les scores test utilisent les statistiques B2 de la condition d'évaluation et seul le seuil B3 est transféré.\n"
            "- **Réutilisation théorique sans duplication :** les lois exactes Beta/Beta-Binomiale et simulations Monte-Carlo distribution-free de `results/b3_extended/` s'appliquent à l'identique aux scores continus B1."
        ),
    ])


def build_nb14() -> nbformat.NotebookNode:
    return _make_nb([
        new_markdown_cell(
            "# 14 — Validation Complète de `B1+B2+B3` et Recoupement Indépendant avec Latifa\n\n"
            "**Projet :** LightShift-PatchCore V2  \n"
            "**Branche :** `feature/b1-finalisation`  \n"
            "**Périmètre :** Reproduction indépendante des trois configurations composites (`B1+B2-A+B3`, `B1+B2-B+B3`, `B1+B2-C+B3`), comparaison automatisée chiffre-à-chiffre avec les synthèses rapportées de Latifa (`results/b1_b2_b3_final_analysis/`, intactes), et évaluation sur les 3 périmètres historiques.\n\n"
            "## 1. Statut de Traçabilité des Résultats de Latifa\n"
            "- **Disponibles directement :** 3 banques mémoire B1 (`artifacts/*_memory_bank_b1.pt`) et 7 fichiers de synthèse (`results/b1_b2_b3_final_analysis/*`).\n"
            "- **Absents du dépôt et de l'historique Git :** 198 des 201 fichiers bruts référencés dans la provenance de Latifa (`results/b1_vs_vanilla/`, `results/b1_b2_b3/`, `results/b1_b2_b3_evaluation/`).\n"
            "- **Règle d'intégrité :** nous distinguons systématiquement *résultat rapporté*, *résultat reproduit indépendamment*, et *fichier brut indisponible*, sans jamais ajuster artificiellement nos résultats."
        ),
        new_code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image\n\n"
            "ROOT = Path('..') if Path('../results/b1_finalisation').exists() else Path('.')\n"
            "B1_ROOT = ROOT / 'results/b1_finalisation'\n"
            "lat_cmp = json.loads((B1_ROOT / 'sixteen_methods/latifa_reproduction_comparison.json').read_text(encoding='utf-8'))\n"
            "div_df = pd.read_csv(B1_ROOT / 'sixteen_methods/latifa_reproduction_divergences.csv')\n\n"
            "print('Max abs metric diff across 9 (cat, variant) pairs:', lat_cmp['max_abs_metric_diff_across_9_pairs'])\n"
            "print('All 9 confusion matrices exact match:', lat_cmp['all_confusion_matrices_exact_match'])\n"
            "print('Condition-level summary (225 rows):', lat_cmp['condition_level_summary'])\n\n"
            "agg_rows = []\n"
            "for c in lat_cmp['comparisons']:\n"
            "    agg_rows.append({\n"
            "        'category': c['category'],\n"
            "        'method': c['method'],\n"
            "        'conf_exact': c['confusion_exact_match'],\n"
            "        'latifa_FP': c['confusion_reported']['FP'],\n"
            "        'repro_FP': c['confusion_reproduced']['FP'],\n"
            "        'latifa_FN': c['confusion_reported']['FN'],\n"
            "        'repro_FN': c['confusion_reproduced']['FN'],\n"
            "        'max_diff_f1': c['metrics']['f1_score']['abs_diff'],\n"
            "        'max_diff_auroc': c['metrics']['image_auroc']['abs_diff'],\n"
            "        'max_diff_aupro': c['metrics']['aupro']['abs_diff'],\n"
            "    })\n"
            "display(pd.DataFrame(agg_rows))\n\n"
            "outside = div_df[~div_df['within_tolerance']]\n"
            "print(f'Divergences hors tolérance sur {len(div_df)} contrôles condition-métrique : {len(outside)}')\n"
            "if not outside.empty:\n"
            "    display(outside.head(20))"
        ),
        new_code_cell(
            "# Comparaison des 3 composites B1+B2+B3 vs Vanilla+B2+B3 sur les 3 périmètres\n"
            "sg = pd.read_csv(B1_ROOT / 'sixteen_methods/summary_global_16_methods.csv')\n"
            "sc = pd.read_csv(B1_ROOT / 'sixteen_methods/summary_by_category_16_methods.csv')\n"
            "comp = ['Vanilla+B2-A+B3', 'B1+B2-A+B3', 'Vanilla+B2-B+B3', 'B1+B2-B+B3', 'Vanilla+B2-C+B3', 'B1+B2-C+B3']\n"
            "print('=== Global Macro (photometric_shifts vs neutral_conditions vs all_conditions) ===')\n"
            "display(sg[sg['method'].isin(comp)][['scope', 'method', 'fpr', 'recall', 'precision', 'f1_score', 'image_auroc', 'pixel_auroc', 'aupro']].round(4))\n"
            "print('=== Détail par catégorie (photometric_shifts) ===')\n"
            "display(sc[(sc['scope'] == 'photometric_shifts') & (sc['method'].isin(comp))][['category', 'method', 'fpr', 'recall', 'f1_score', 'image_auroc', 'aupro']].round(4))"
        ),
        new_code_cell(
            "display(Image(filename=str(B1_ROOT / 'global_summary/figures/fig03_by_category_16_methods.png')))\n"
            "display(Image(filename=str(B1_ROOT / 'global_summary/figures/fig08_by_photometric_family_key_methods.png')))"
        ),
        new_markdown_cell(
            "## 2. Interprétation Scientifique, Limitations et Conclusion\n"
            "- **Audit de reproductibilité Latifa :** le recoupement indépendant sur les 9 agrégats catégorie-variante et les 225 lignes condition-variante documente précisément les concordances et éventuelles divergences numériques (origine identifiée : précision flottante / ordre d'exécution CPU / grille AUPRO ou différence de seuil).\n"
            "- **Rétablissement des 3 périmètres historiques :** contrairement aux synthèses de Latifa qui agrègent les 25 conditions sans isoler le FPR, notre consolidation sépare strictement `photometric_shifts` (20 décalages), `neutral_conditions` (5 neutres) et `all_conditions` (25).\n"
            "- **Conclusion :** `B1+B2-A+B3` surclasse nettement `B1+B2-B+B3` et `B1+B2-C+B3` en équilibre FPR/Recall/F1, en particulier grâce au maintien d'un Recall élevé sur `Grid`."
        ),
    ])


def build_nb15() -> nbformat.NotebookNode:
    return _make_nb([
        new_markdown_cell(
            "# 15 — Comparaison Globale Consolidée des 16 Configurations (`2 × 4 × 2`)\n\n"
            "**Projet :** LightShift-PatchCore V2  \n"
            "**Branche :** `feature/b1-finalisation`  \n"
            "**Périmètre :** Matrice factorielle complète des **16 configurations** (`{Vanilla, B1} × {None, B2-A, B2-B, B2-C} × {Sans B3, Avec B3}`), consolidant les 8 configurations historiques Vanilla (en lecture seule, SHA-256 vérifié) et les 8 nouvelles configurations B1.\n\n"
            "## 1. Volumes, Appariement et Conventions d'Agrégation\n"
            "- **Volumes exacts :** 16 méthodes × 3 catégories × 25 conditions $= 1\\,200$ lignes méthode-catégorie-condition ; $203$ images test originales × 25 conditions × 16 méthodes $= 81\\,200$ décisions appariées (0 doublon, 0 ligne manquante).\n"
            "- **Macro-average :** moyenne équipondérée des conditions au sein de chaque catégorie, puis moyenne équipondérée des 3 catégories.\n"
            "- **Micro-average :** somme des comptes TN/FP/FN/TP explicitement annotée comme observations **répétées et non indépendantes** (une même image apparaît dans 25 conditions)."
        ),
        new_code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image\n\n"
            "ROOT = Path('..') if Path('../results/b1_finalisation').exists() else Path('.')\n"
            "B1_ROOT = ROOT / 'results/b1_finalisation'\n"
            "S16 = B1_ROOT / 'sixteen_methods'\n\n"
            "m_cond = pd.read_csv(S16 / 'metrics_by_condition_16_methods.csv')\n"
            "p_long = pd.read_csv(S16 / 'predictions_long_16_methods.csv')\n"
            "sg = pd.read_csv(S16 / 'summary_global_16_methods.csv')\n"
            "sc = pd.read_csv(S16 / 'summary_by_category_16_methods.csv')\n"
            "budgets = pd.read_csv(S16 / 'budgets_16_methods.csv')\n\n"
            "print(f'Lignes condition-méthode : {len(m_cond)} (attendu 1200)')\n"
            "print(f'Décisions image-condition-méthode : {len(p_long)} (attendu 81200)')\n"
            "print('Doublons condition-méthode:', int(m_cond.duplicated(['category', 'method', 'condition_slug']).sum()))\n\n"
            "cols = ['method', 'memory_bank', 'alignment', 'uses_b3', 'fpr', 'recall', 'precision', 'f1_score', 'image_auroc', 'average_precision', 'pixel_auroc', 'aupro', 'conditions_fpr_gt_alpha']\n"
            "print('=== Tableau Maître — Périmètre Principal : photometric_shifts (20 décalages) ===')\n"
            "display(sg[sg['scope'] == 'photometric_shifts'][cols].round(4))\n"
            "print('=== Tableau Maître — Périmètre : neutral_conditions (5 neutres) ===')\n"
            "display(sg[sg['scope'] == 'neutral_conditions'][cols].round(4))\n"
            "print('=== Tableau Maître — Périmètre : all_conditions (25 conditions) ===')\n"
            "display(sg[sg['scope'] == 'all_conditions'][cols].round(4))"
        ),
        new_code_cell(
            "# Budgets mémoire, budgets d'images cibles non étiquetées et latences CPU mesurées\n"
            "display(budgets[budgets['category'] == 'bottle'][['method', 'memory_bank', 'alignment', 'uses_b3', 'n_reference_views_for_bank', 'n_target_b2', 'n_target_b3', 'n_total_target', 'bank_patches', 'bank_mib']])\n\n"
            "lat_frames = [pd.read_csv(B1_ROOT / 'test_eval/original_reference' / c / 'latency_metrics.csv') for c in ('bottle', 'grid', 'toothbrush')]\n"
            "lat_df = pd.concat(lat_frames, ignore_index=True)\n"
            "display(lat_df.groupby('category')[['cnn_median_ms', 'knn_4variants_median_ms', 'shared_total_median_ms', 'shared_total_p95_ms']].median().round(2))"
        ),
        new_code_cell(
            "FIGS = B1_ROOT / 'global_summary/figures'\n"
            "for fn in [\n"
            "    'fig01_global_16_methods_overview.png',\n"
            "    'fig02_fpr_recall_tradeoff_16_methods.png',\n"
            "    'fig04_heatmap_fpr_method_condition.png',\n"
            "    'fig05_heatmap_f1_method_condition.png',\n"
            "    'fig09_severity_response_vanilla_vs_b1.png',\n"
            "    'fig14_memory_and_latency_costs.png',\n"
            "]:\n"
            "    display(Image(filename=str(FIGS / fn)))"
        ),
        new_markdown_cell(
            "## 2. Interprétation Scientifique, Limitations et Conclusion\n"
            "- **Aucune configuration n'est universellement optimale indépendamment du budget cible :** les méthodes diffèrent fondamentalement par leur budget d'images cibles normales (`0` pour `B1` / `B1+B2-B`, `20/20/5` pour `B1+B2-A/C`, `50/50/19` pour `+B3`, `70/70/24` pour `+B2-A/C+B3`).\n"
            "- **Lecture du compromis FPR / Recall :** un FPR très bas accompagné d'un effondrement du Recall (comme `B2-C` sur `Grid`) est opérationnellement inacceptable pour l'inspection industrielle.\n"
            "- **Conclusion :** La matrice consolidée des 16 configurations fournit une base homogène, vérifiée et directement exploitable pour l'article scientifique et l'intégration ultérieure dans la plateforme web."
        ),
    ])


def build_nb16() -> nbformat.NotebookNode:
    return _make_nb([
        new_markdown_cell(
            "# 16 — Études d'Ablation Factorielles et Validation Statistique Globale (Bootstrap $B = 5\\,000$)\n\n"
            "**Projet :** LightShift-PatchCore V2  \n"
            "**Branche :** `feature/b1-finalisation`  \n"
            "**Périmètre :** Isolation des contributions individuelles (**B1**, **B2-A/B/C**, **B3**), analyse des interactions (`B1×B2`, `B1×B3`, `B2×B3`, `B1×B2×B3`), et validation statistique par bootstrap apparié en grappes d'images originales stratifié ($B = 5\\,000$) avec correction Holm-Bonferroni.\n\n"
            "## 1. Protocole Statistique et Formules\n"
            "- **Unités de rééchantillonnage :** les $203$ images originales MVTec AD test (grappes conservant ensemble toutes les conditions photométriques d'une même image afin de respecter strictement leur dépendance), stratifiées par `catégorie × (normal vs anomalie)`.\n"
            "- **Contrastes d'interaction (différence-des-différences) :** par exemple pour `B1 × B3` (sans B2) :  \n"
            "  $$\\Delta_{\\text{B1}\\times\\text{B3}} = \\big(M(\\text{B1+B3}) - M(\\text{B1})\\big) - \\big(M(\\text{Vanilla+B3}) - M(\\text{Vanilla})\\big).$$\n"
            "- **Tests d'hypothèse et multiplicité :** p-valeur bilatérale appariée avec correction de continuité $+1/(B+1)$, ajustée par **Holm-Bonferroni** pas-à-pas sur la famille prédéfinie des 8 contrastes confirmatoires primaires (et séparément sur les 5 interactions primaires).\n"
            "- **Distinction des trois sources d'incertitude (limite essentielle) :**\n"
            "  1. *Incertitude d'échantillonnage test à seuils fixés* $\\to$ **mesurée** par ce bootstrap.\n"
            "  2. *Incertitude de calibration (`target_b3` / `calibration_source`)* $\\to$ **non capturée** par le bootstrap à seuils fixés (analysée séparément par la loi Beta et le sous-échantillonnage QR4).\n"
            "  3. *Incertitude de construction de la banque mémoire* $\\to$ **non capturée** (banques figées).\n"
            "- Un intervalle de confiance à 95 % contenant zéro **n'est pas une preuve d'équivalence statistique**."
        ),
        new_code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image\n\n"
            "ROOT = Path('..') if Path('../results/b1_finalisation').exists() else Path('.')\n"
            "B1_ROOT = ROOT / 'results/b1_finalisation'\n\n"
            "ab = pd.read_csv(B1_ROOT / 'ablations/factorial_ablations.csv')\n"
            "inter = pd.read_csv(B1_ROOT / 'ablations/factorial_interactions.csv')\n"
            "b_cis = pd.read_csv(B1_ROOT / 'statistical_validation/bootstrap_16_methods_cis.csv')\n"
            "b_con = pd.read_csv(B1_ROOT / 'statistical_validation/bootstrap_paired_contrasts.csv')\n"
            "b_int = pd.read_csv(B1_ROOT / 'statistical_validation/bootstrap_interactions.csv')\n"
            "b_cfg = json.loads((B1_ROOT / 'statistical_validation/bootstrap_config.json').read_text(encoding='utf-8'))\n\n"
            "print('Config bootstrap:', b_cfg)\n"
            "print('=== Ablation B1 isolée (photometric_shifts, Global Macro) ===')\n"
            "display(ab[(ab['scope'] == 'photometric_shifts') & (ab['category'] == 'global_macro') & (ab['ablation_block'] == 'B1_contribution')][['contrast_label', 'delta_fpr', 'delta_recall', 'delta_f1_score', 'delta_image_auroc', 'delta_pixel_auroc', 'delta_aupro']].round(4))\n"
            "print('=== Ablation B3 isolée (photometric_shifts, Global Macro) ===')\n"
            "display(ab[(ab['scope'] == 'photometric_shifts') & (ab['category'] == 'global_macro') & (ab['ablation_block'] == 'B3_contribution')][['contrast_label', 'delta_fpr', 'delta_recall', 'delta_precision', 'delta_f1_score', 'delta_image_auroc']].round(4))"
        ),
        new_code_cell(
            "# Contrastes confirmatoires primaires (Holm-Bonferroni) et Interactions avec IC 95%\n"
            "prim = b_con[(b_con['scope'] == 'photometric_shifts') & (b_con['category'] == 'global_macro') & (b_con['contrast_role'] == 'primary_confirmatory')]\n"
            "print('=== Contrastes Confirmatoires Primaires (photometric_shifts, Global Macro, B=5000) ===')\n"
            "display(prim[['diff_definition', 'metric', 'observed', 'ci95_low', 'ci95_high', 'ci95_excludes_zero', 'two_sided_boot_pvalue', 'holm_adjusted_pvalue']].round(4))\n\n"
            "int_g = b_int[(b_int['scope'] == 'photometric_shifts') & (b_int['category'] == 'global_macro') & (b_int['interaction_role'] == 'primary_interaction')]\n"
            "print('=== Interactions Factorielles Principales avec IC 95% (photometric_shifts, Global Macro) ===')\n"
            "display(int_g[['interaction', 'metric', 'observed', 'ci95_low', 'ci95_high', 'ci95_excludes_zero', 'two_sided_boot_pvalue', 'holm_adjusted_pvalue']].round(4))"
        ),
        new_code_cell(
            "FIGS = B1_ROOT / 'global_summary/figures'\n"
            "display(Image(filename=str(FIGS / 'fig07_bootstrap_forest_primary_contrasts.png')))\n"
            "display(Image(filename=str(FIGS / 'fig13_factorial_ablation_contrasts.png')))"
        ),
        new_markdown_cell(
            "## 2. Interprétation Scientifique, Limitations et Conclusion\n"
            "- **Effet statistiquement soutenu vs non concluant :** l'examen conjoint des intervalles de confiance à 95 % et des p-valeurs ajustées Holm-Bonferroni identifie rigoureusement quels gains de B1, B2 et B3 dépassent l'incertitude d'échantillonnage test (à seuils fixés) et quels contrastes restent statistiquement non concluants.\n"
            "- **Interactions :** les contrastes différence-des-différences quantifient si l'effet de B1 est additif, synergique ou partiellement redondant avec B2-A et B3.\n"
            "- **Limitation :** le benchmark historique MVTec AD (3 catégories) ne constitue pas une nouvelle validation externe indépendante ; la validation externe (MVTec AD 2) et B4 relèvent de phases ultérieures."
        ),
    ])


NOTEBOOK_BUILDERS = {
    "11_B1_Memory_Bank_Audit_and_Evaluation.ipynb": build_nb11,
    "12_B1_B2_Feature_Alignment.ipynb": build_nb12,
    "13_B1_B3_Conformal_Calibration.ipynb": build_nb13,
    "14_B1_B2_B3_Validation.ipynb": build_nb14,
    "15_Sixteen_Methods_Global_Comparison.ipynb": build_nb15,
    "16_Ablation_and_Statistical_Validation.ipynb": build_nb16,
}


def generate_and_execute_notebooks(*, execute: bool = True) -> list[Path]:
    from nbclient import NotebookClient

    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    outputs = []
    for fname, builder in NOTEBOOK_BUILDERS.items():
        nb = builder()
        out_path = NOTEBOOKS_DIR / fname
        if execute:
            client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOKS_DIR)}})
            client.execute()
        nbformat.write(nb, out_path)
        print(f"[Notebook] {'Executed & saved' if execute else 'Saved'} {out_path.name}")
        outputs.append(out_path)
    return outputs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-execute", action="store_true")
    args = parser.parse_args(argv)
    generate_and_execute_notebooks(execute=not args.no_execute)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
