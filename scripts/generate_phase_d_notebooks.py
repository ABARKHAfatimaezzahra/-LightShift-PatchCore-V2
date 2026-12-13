"""Generate and execute the 4 pedagogical Phase D notebooks (17 through 20).

All notebooks load real calculated CSV/JSON/PNG outputs from ``results/phase_d/``
and ``results/b1_finalisation/`` without re-running heavy inference.
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient

PROJECT_DIR = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_DIR / "notebooks"


def _md(text: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_markdown_cell(text.strip() + "\n")


def _code(src: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_code_cell(src.strip() + "\n")


def _build_nb17() -> nbformat.NotebookNode:
    cells = [
        _md("""# Notebook 17 — Comparaison Multi-Graines des 16 Configurations (Graines 42, 123, 456)

## Objectif & Contexte
Conformément à l'exigence scientifique de reproductibilité multi-graines (*« Implémenter B1 à budget égal, puis répéter avec trois graines et des intervalles de confiance »*), ce notebook présente l'audit des **12 nouvelles banques mémoire** construites pour les graines `123` et `456` (réutilisant la graine `42` figée en Phase C) et la comparaison complète des **16 configurations** sur `243 600` décisions appariées (`3 600` lignes graine-méthode-catégorie-condition).

## Protocole & Composantes stochastiques
- **Graines fixées a priori :** `42`, `123`, `456` (aucune sélection post-hoc).
- **Composantes variant par graine :** projection aléatoire gaussienne $384 \\times 32$ (`torch.Generator(seed)`), point de départ du coreset glouton (`np.random.default_rng(seed)`), attribution équilibrée des 10 augmentations B1 (`random.Random(seed)`), puis recalibration obligatoire des seuils source et conformes B3.
- **Invariants :** partitions, backbone ResNet18 gelé (`layer2+layer3`, 384D), budgets mémoire identiques (`7 761 / 12 073 / 2 038` patches), budgets cibles et 159 statistiques B2 `original_reference`."""),
        _code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
MS_DIR = ROOT / 'results' / 'phase_d' / 'multiseed'
STAT_DIR = ROOT / 'results' / 'phase_d' / 'statistical_validation'
FIG_DIR = ROOT / 'results' / 'phase_d' / 'global_summary' / 'figures'

audit = json.loads((MS_DIR / 'bank_audit_multiseed.json').read_text(encoding='utf-8'))
timing = json.loads((MS_DIR / 'execution_timing_multiseed.json').read_text(encoding='utf-8'))
print(f"Total banques auditées : {audit['total_banks']} (12 nouvelles), budgets égaux={audit['all_equal_memory_budget']}, distinctes={audit['all_distinct_across_seeds']}")
print(f"Temps total réel multiseed : {timing['total_wall_minutes']:.2f} min | Passes CNN exécutées : {timing['cnn_passes_total_executed']}")
df_banks = pd.DataFrame(audit['banks'])[['seed', 'category', 'bank_family', 'rows', 'dim', 'memory_mib', 'unique_rows', 'status', 'build_seconds']]
display(df_banks)"""),
        _md("## Résultats consolidés des 16 configurations sur 3 graines (`photometric_shifts`, Global Macro)\n\nFormule de l'intervalle de Student inter-graines ($K = 3, \\mathrm{ddl} = 2, t_{2, 0.975} = 4{,}303$) :\n$$\\mathrm{IC}_{95\\%}^{\\text{Student}} = \\bar{x} \\pm 4{,}303 \\cdot \\frac{s}{\\sqrt{3}}$$"),
        _code("""df_glob = pd.read_csv(STAT_DIR / 'multiseed_method_summary_global.csv')
sub = df_glob[df_glob['scope'] == 'photometric_shifts'].copy()
cols_view = [
    'method', 'fpr_seed_42', 'fpr_seed_123', 'fpr_seed_456', 'fpr_mean', 'fpr_std',
    'recall_mean', 'recall_std', 'f1_score_seed_42', 'f1_score_seed_123', 'f1_score_seed_456',
    'f1_score_mean', 'f1_score_std', 'image_auroc_mean', 'aupro_mean'
]
display(sub[cols_view].round(4))"""),
        _code("""display(Image(filename=str(FIG_DIR / 'fig_d01_multiseed_16_methods_mean_std.png'), width=950))
display(Image(filename=str(FIG_DIR / 'fig_d02_multiseed_by_category_stability.png'), width=950))"""),
        _md("""## Interprétation scientifique, Limitations & Conclusion
- Les résultats individuels des trois graines (`42`, `123`, `456`) sont présentés sans filtrage ni sélection.
- La dispersion inter-graines (`std`) reflète la sensibilité conjointe à l'échantillonnage coreset, à l'affectation des vues B1 et à la recalibration des seuils.
- **Limitation :** $K = 3$ graines implique seulement 2 degrés de liberté ($t = 4{,}303$) ; les intervalles de Student sont naturellement larges et doivent être interprétés avec prudence, en complément du bootstrap apparié au niveau des images test (Notebook 18)."""),
    ]
    return nbformat.v4.new_notebook(cells=cells)


def _build_nb18() -> nbformat.NotebookNode:
    cells = [
        _md("""# Notebook 18 — Validation Statistique Multi-Graines et Ablations Factorielles

## Objectif & Protocole
Analyser la stabilité inter-graines des contrastes factoriels (`B1`, `B2-A/B/C`, `B3` et interactions `B1×B2`, `B1×B3`, `B2×B3`, `B1×B2×B3`) et distinguer explicitement :
1. **Variabilité inter-graines** ($K = 3$ répétitions de construction de banque + recalibration, IC Student `df = 2`).
2. **Incertitude d'échantillonnage du jeu de test** (bootstrap apparié en grappes de `203` images originales, $B = 5\,000$, correction Holm-Bonferroni, appariement conservé entre graines, méthodes et conditions).
3. **Incertitude de calibration** (non mesurée simultanément par le bootstrap test à seuils fixés)."""),
        _code("""from pathlib import Path
import pandas as pd
from IPython.display import display, Image

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
ABL_DIR = ROOT / 'results' / 'phase_d' / 'ablations'
STAT_DIR = ROOT / 'results' / 'phase_d' / 'statistical_validation'
FIG_DIR = ROOT / 'results' / 'phase_d' / 'global_summary' / 'figures'

df_abl = pd.read_csv(ABL_DIR / 'multiseed_factorial_ablations.csv')
b1_abl = df_abl[(df_abl['scope'] == 'photometric_shifts') & (df_abl['category'] == 'global_macro') & (df_abl['ablation_block'] == 'B1_contribution') & (df_abl['metric'].isin(['fpr', 'recall', 'f1_score', 'image_auroc']))]
display(b1_abl[['contrast_label', 'metric', 'diff_seed_42', 'diff_seed_123', 'diff_seed_456', 'mean_diff', 'std_diff', 'stability_class']].round(4))"""),
        _code("""df_boot = pd.read_csv(STAT_DIR / 'multiseed_bootstrap_paired_contrasts.csv')
sub_b = df_boot[(df_boot['category'] == 'global_macro') & (df_boot['metric'].isin(['fpr', 'recall', 'f1_score']))]
display(sub_b[['contrast_label', 'metric', 'observed_3seed_mean_diff', 'boot_ci95_low', 'boot_ci95_high', 'two_sided_boot_pvalue', 'holm_adjusted_pvalue']].round(4))"""),
        _code("""df_int = pd.read_csv(ABL_DIR / 'multiseed_factorial_interactions.csv')
sub_i = df_int[(df_int['scope'] == 'photometric_shifts') & (df_int['category'] == 'global_macro') & (df_int['metric'].isin(['fpr', 'recall', 'f1_score']))]
display(sub_i[['interaction', 'metric', 'val_seed_42', 'val_seed_123', 'val_seed_456', 'mean', 'std', 'stability_class']].round(4))"""),
        _code("""display(Image(filename=str(FIG_DIR / 'fig_d03_multiseed_ablation_stability_forest.png'), width=950))
display(Image(filename=str(FIG_DIR / 'fig_d04_multiseed_interactions_3seeds.png'), width=950))"""),
        _md("""## Limitations & Conclusion
- Les 243 600 décisions ne sont jamais traitées comme des observations indépendantes : l'unité de rééchantillonnage reste l'image originale (`203` clusters).
- Les contrastes classés `contradictory_sign_flip` ou `seed_sensitive_weak` sont signalés ouvertement sans masquage.
- Cette analyse reste conduite sur le benchmark MVTec AD déjà consulté (pas de validation externe indépendante)."""),
    ]
    return nbformat.v4.new_notebook(cells=cells)


def _build_nb19() -> nbformat.NotebookNode:
    cells = [
        _md("""# Notebook 19 — Diagnostic Approfondi de Grid : Échecs CORAL+B3 (4,39 %), Analyse Spectrale et 12 Cas Visuels

## Objectif & Problématique scientifique
Expliquer rigoureusement pourquoi `Vanilla+B2-C+B3` atteint seulement **4,39 % de rappel** (`B1+B2-C+B3 = 4,47 %`) sur Grid (`photometric_shifts`), en combinant :
1. Analyse des faux négatifs par type de défaut (`bent`, `broken`, `glue`, `metal_contamination`, `thread`), famille et sévérité.
2. Analyse des distributions de scores (`calibration`, `test normal`, `test anomalie`), seuils et marges `score − seuil`.
3. Analyse mathématique/spectrale de CORAL (valeurs propres, conditionnement, amplification $\\sigma_{\\max}(A)$, `layer2` vs `layer3`).
4. Ablations diagnostiques **exploratoires** de régularisation `ridge` et de couches sur 3 conditions (sans jamais remplacer CORAL historique).
5. Inspection visuelle de **12 cas Grid documentés** (incluant 2 cas défavorables à B1)."""),
        _code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
GD = ROOT / 'results' / 'phase_d' / 'grid_diagnostics'
GV = ROOT / 'results' / 'phase_d' / 'grid_visual_cases'

trans = json.loads((GD / 'grid_transitions_summary.json').read_text(encoding='utf-8'))
print(json.dumps(trans, indent=2))
df_def = pd.read_csv(GD / 'grid_fn_by_defect_type.csv')
piv = df_def[(df_def['scope'] == 'photometric_shifts') & (df_def['method'].str.contains(r'\\+B3'))].pivot(index='method', columns='defect_type', values='recall') * 100
display(piv.round(2))"""),
        _code("""df_sc = pd.read_csv(GD / 'grid_score_distributions_summary.csv')
display(df_sc[df_sc['uses_b3'] == True][['method', 'cal_p95', 'cal_max', 'norm_p95', 'anom_median', 'thr_median', 'margin_anom_median', 'overlap_anom_le_norm_p95', 'recall_micro']].round(4))"""),
        _code("""df_spec = pd.read_csv(GD / 'coral_spectral_conditioning_all_categories.csv')
display(df_spec[df_spec['condition_slug'].isin(['brightness_1', 'brightness_0p5', 'directional_shading_0p8'])][['category', 'condition_slug', 'layer', 'ridge', 'src_eig_min', 'src_n_eig_lt_1e4', 'cov_rel_fro_diff', 'A_sv_max', 'A_minus_I_rms']].round(4))"""),
        _code("""df_ab = pd.read_csv(GD / 'coral_diagnostic_ablation_results.csv')
display(df_ab[df_ab['memory_bank'] == 'B1'].groupby(['variant_id', 'active_layers'], sort=False)[['A_sv_max', 'b3_threshold', 'fpr_b3', 'recall_b3', 'f1_b3', 'image_auroc', 'aupro']].mean().round(4))"""),
        _code("""for fname in [
    'fig_grid01_score_distributions_hist_box_ecdf.png',
    'fig_grid02_fn_by_defect_type_and_margins.png',
    'fig_grid03_coral_spectral_comparison.png',
    'fig_grid04_coral_diagnostic_ablations.png',
]:
    display(Image(filename=str(GD / fname), width=920))"""),
        _code("""for panel in sorted(GV.glob('panel_*.png')):
    display(Image(filename=str(panel), width=960))"""),
        _md("""## Conclusion & Prudence méthodologique
- Les ablations CORAL ci-dessus sont **strictement diagnostiques et exploratoires** : aucune variante régularisée n'est substituée à CORAL historique sur le jeu de test.
- Toute piste d'amélioration (ex. augmentation du `ridge` ou limitation à `layer2`) nécessitera une validation indépendante dédiée."""),
    ]
    return nbformat.v4.new_notebook(cells=cells)


def _build_nb20() -> nbformat.NotebookNode:
    cells = [
        _md("""# Notebook 20 — Audit de Reproductibilité, Reconstruction des Exports Bottle et Tableaux Scientifiques Automatiques

## Objectif & Protocole
Présenter de manière transparente :
1. La reconstruction isolée des exports historiques **Bottle** manquants (`results/phase_d/bottle_reconstructed_exports/`), sans modifier aucun fichier historique protégé (`1 801 / 1 801` SHA-256 intacts).
2. L'inventaire SHA-256 exhaustif des ressources historiques locales non encore versionnées (`results/b3/`, `results/b2_b3/`, `results/b3_extended/sample_size/sample_size_detailed.csv`) et la procédure de reproduction depuis un nouveau clone.
3. Le recoupement des **13 tableaux** du rapport PDF historique (`reports/LightShift_Rapport_Avancement_Final.pdf`) avec les tableaux Markdown + LaTeX (`booktabs`) générés automatiquement par `scripts/generate_scientific_tables.py`."""),
        _code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import display

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
b_man = json.loads((ROOT / 'results' / 'phase_d' / 'bottle_reconstructed_exports' / 'bottle_reconstruction_manifest.json').read_text(encoding='utf-8'))
print(f"Exports Bottle reconstruits : {b_man['reconstructed_file_count']} | Fichiers historiques modifiés : {b_man['historical_files_modified']}")
display(pd.DataFrame(b_man['files'])[['file', 'status', 'size_bytes']])"""),
        _code("""repro = json.loads((ROOT / 'results' / 'phase_d' / 'reproducibility' / 'untracked_historical_inventory_summary.json').read_text(encoding='utf-8'))
print(json.dumps(repro, indent=2, ensure_ascii=False))"""),
        _code("""t_man = json.loads((ROOT / 'results' / 'phase_d' / 'scientific_tables' / 'tables_manifest.json').read_text(encoding='utf-8'))
rec = json.loads((ROOT / 'results' / 'phase_d' / 'scientific_tables' / 'pdf_13_tables_reconciliation.json').read_text(encoding='utf-8'))
print(f"Total tableaux automatiques (MD + LaTeX booktabs) : {t_man['total_tables_generated']}")
display(pd.DataFrame(t_man['tables'])[['stem', 'scope', 'rows', 'source']])
display(pd.DataFrame(rec['reconciliation']))"""),
        _md("""## Conclusion
Tous les tableaux scientifiques sont désormais régénérables par une commande unique depuis les CSV vérifiés, sans jamais modifier le PDF historique ni fabriquer de donnée absente."""),
    ]
    return nbformat.v4.new_notebook(cells=cells)


def build_and_execute_all() -> list[dict]:
    builders = [
        ("17_Multiseed_Three_Seeds_Comparison.ipynb", _build_nb17),
        ("18_Multiseed_Statistical_Validation_and_Ablations.ipynb", _build_nb18),
        ("19_Grid_Failure_Diagnostic_and_CORAL_Analysis.ipynb", _build_nb19),
        ("20_Reproducibility_Bottle_Audit_and_Tables.ipynb", _build_nb20),
    ]
    results = []
    for fname, fn in builders:
        nb = fn()
        out_path = NOTEBOOKS_DIR / fname
        client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(PROJECT_DIR)}})
        client.execute()
        nbformat.write(nb, out_path)
        sz_kb = out_path.stat().st_size / 1024.0
        print(f"[Notebooks] Executed & saved {fname} ({sz_kb:.1f} KiB)", flush=True)
        results.append({"notebook": fname, "size_kib": round(sz_kb, 1), "executed": True})
    return results


if __name__ == "__main__":
    build_and_execute_all()
