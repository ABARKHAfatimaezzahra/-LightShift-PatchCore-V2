# Stabilisation des Ressources Historiques et Guide de Reproductibilité — LightShift-PatchCore V2

Ce document complète `results/phase_d/reproducibility/FRESH_CLONE_REPRODUCTION_GUIDE.md` et `results/phase_d/reproducibility/untracked_historical_inventory.csv` (laissés strictement intacts pour préserver les `419` empreintes SHA-256 figées de `results/phase_d/manifest.json`).

---

## 1. Inventaire exact des ressources historiques stabilisées vs exclues

L'inventaire SHA-256 complet des `1 498` fichiers historiques initialement non suivis (`3 255,12 MiB`) est conservé dans [results/phase_d/reproducibility/untracked_historical_inventory.csv](../results/phase_d/reproducibility/untracked_historical_inventory.csv) et résumé dans [untracked_historical_inventory_summary.json](../results/phase_d/reproducibility/untracked_historical_inventory_summary.json).

### 1.1. Ressources historiques versionnées (Commit 2 : `c7ec591`) — 523 fichiers (`110,89 MiB`)

Tous les fichiers individuels sont `< 6 MiB` (max `5,84 MiB` pour `results/b2_b3/global_comparison/method_predictions_long.csv`) et stockés bit-à-bit via `.gitattributes` (`-text -diff`).

| Groupe | Nb fichiers versionnés | Volume (MiB) | Extensions | Rôle scientifique et plateforme |
|---|---:|---:|---|---|
| `results/b3/` | `103` | `14,71` | `.csv`, `.json`, `.png` | Scores de calibration, seuils conformes `Vanilla+B3`, prédictions de test, métriques globales/catégorie/famille/condition/latence, configs et figures historiques servies par l'API (`/experiments`, `/calibrations`) et les notebooks. |
| `results/b2_b3/` | `419` | `90,88` | `.pt` (`159`), `.csv`, `.json`, `.png` | **`159` fichiers `alignment_stats/*.pt`** (`49,62 MiB`, réutilisés en lecture seule par `B1+B2`, Phase D multi-graines et l'inférence en ligne `src/serving/engine.py`), seuils conformes `B2+B3`, scores de calibration, prédictions de test, métriques 8 méthodes et figures historiques. |
| `results/b3_extended/sample_size/sample_size_detailed.csv` | `1` | `5,30` | `.csv` | Export détaillé de l'étude B3 Extended sur la sensibilité à la taille d'échantillon `n` (servi par `api/b3_extended.py`). |
| **Total stabilisé (Commit 2)** | **`523`** | **`110,89`** | `.pt` (`159`), `.csv` (`117`), `.json` (`42`), `.png` (`205`) | **Suffisant pour toute l'inférence, la plateforme web actuelle, les tableaux, les analyses statistiques et les tests hors reconstruction des cartes denses `.npz`.** |

### 1.2. Ressources historiques exclues de Git (conservées localement) — 975 fichiers (`3 144,24 MiB`)

Ces `975` fichiers ne sont pas versionnés afin de respecter les bonnes pratiques de stockage GitHub ; leurs chemins, tailles et empreintes SHA-256 restent intégralement tracés dans `untracked_historical_inventory.csv`.

| Catégorie exclue | Nb fichiers | Volume (MiB) | Emplacement | Rôle | Pourquoi exclu |
|---|---:|---:|---|---|---|
| Archives denses de heatmaps pixel (`*.npz`) | `300` | `3 139,15` | `results/b3/{cat}/test_maps/*.npz` (`75`, `786,21 MiB`) et `results/b2_b3/{cat}/{b2_a,b2_b,b2_c}/test_maps/*.npz` (`225`, `2 352,93 MiB`) | Cartes d'anomalie pixel `224×224` pré-calculées par condition | Ignorées par `.gitignore` (`*.npz`), très volumineuses (`~3,14 GiB`), intégralement reconstructibles. |
| Checkpoints intermédiaires de reprise | `675` | `5,09` | `results/b3/{cat}/checkpoints/*.{csv,json}` (`225`) et `results/b2_b3/{cat}/{b2_a,b2_b,b2_c}/checkpoints/*.csv` (`450`) | Sauvegardes par condition pendant l'exécution initiale | Déjà consolidés dans les CSV finaux (`test_predictions.csv`, `calibration_scores.csv`, `conformal_thresholds.csv`) et reconstructibles. |
| **Total exclu** | **`975`** | **`3 144,24`** | — | — | Conservés localement sans suppression. |

### 1.3. Distinction dans `results/b1_finalisation/historical_integrity_baseline.json` (1 801 fichiers)

Le fichier figé de Phase C `results/b1_finalisation/historical_integrity_baseline.json` (non modifié conformément aux contraintes d'immutabilité) enregistre les empreintes SHA-256 des **`1 801` fichiers historiques** présents avant la Phase C :

- **`826` fichiers versionnés dans Git** (`303` déjà suivis avant Commit 2 + **`523`** stabilisés dans Commit 2) : disponibles immédiatement depuis tout clone propre.
- **`975` fichiers locaux reconstructibles** (`300` `.npz` + `675` checkpoints) : absents d'un clone vierge tant que les commandes de reconstruction ci-dessous n'ont pas été exécutées.

En conséquence, deux profils de validation sont strictement séparés dans `tests/test_phase_d.py` :
- **Niveau 1 (`test_level1_versioned_artifacts_integrity_clean_clone`) :** exécuté systématiquement sur tout clone propre ; vérifie intégralement les `826 / 826` fichiers historiques versionnés (`523` essentiels + `303` historiques initiaux), les `523 / 523` essentiels (dont les `159` `alignment_stats/*.pt`), les `411 / 411` fichiers Phase C, les `419 / 419` fichiers Phase D et les `18 / 18` banques mémoire. Échoue immédiatement si le moindre fichier versionné manque ou diffère.
- **Niveau 2 (`test_real_historical_1801_and_phase_c_411_integrity_untouched`) :** vérifie inconditionnellement les `826 / 826` fichiers historiques versionnés et `411 / 411` fichiers Phase C, puis contrôle les `975` fichiers reconstructibles lorsqu'ils sont présents localement (validation intégrale `1 801 / 1 801`). Sur un clone vierge Niveau 1 où `0 / 975` fichiers exclus sont présents, seule la vérification de ces `975` fichiers reconstructibles est explicitement ignorée (`SKIPPED` documenté). Si un sous-ensemble partiel existe, le test échoue afin de ne jamais masquer une corruption.

### 1.4. Statut du dataset MVTec AD et ressources conservées hors Git

| Ressource | Volume | Statut de versionnement |
|---|---:|---|
| `data/mvtec_ad/` (`bottle`, `grid`, `toothbrush`, `892` fichiers) | `407,67 MiB` | **Déjà présent dans la branche `main` du dépôt** avec les fichiers officiels `license.txt` et `readme.txt` de chaque catégorie (MVTec AD, CC BY-NC-SA 4.0, usage académique non commercial uniquement). Également téléchargeable depuis le site officiel MVTec. |
| `results/b3/*/test_maps/*.npz`, `results/b2_b3/*/*/test_maps/*.npz` et checkpoints (`975` fichiers) | `3 144,24 MiB` | Exclus de Git (`*.npz` et checkpoints intermédiaires), intégralement reconstructibles et tracés par SHA-256 dans `untracked_historical_inventory.csv`. |

---

## 2. Commandes exactes de reconstruction, dépendances et coût

### Dépendances requises pour la reconstruction complète (Niveau 2)

- Python `3.11+` et dépendances `requirements.txt` (`pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt`).
- Poids pré-entraînés `ResNet18_Weights.DEFAULT` (téléchargement automatique via `torchvision`, ~45 Mo).
- Dataset MVTec AD (`bottle`, `grid`, `toothbrush`) extrait sous `data/mvtec_ad/`.

### Commandes et coût estimé (CPU)

| Étape | Commande exacte | Ressources reconstruites | Coût estimé (CPU, RAM, disque) |
|---|---|---|---|
| **1. Reconstruire `results/b3/`** | `python -m src.b3_pipeline` puis `python -m src.b3_evaluation` | `103` essentiels + `300` `.npz`/checkpoints (`~801 MiB`) | ~35–50 min CPU, < 1,5 Go RAM, ~0,8 Go disque |
| **2. Reconstruire `results/b2_b3/`** | `python -m src.b2_b3_pipeline` puis `python -m src.eight_method_evaluation` | `419` essentiels (dont `159` `.pt`) + `675` `.npz`/checkpoints (`~2 449 MiB`) | ~90–120 min CPU, < 2 Go RAM, ~2,4 Go disque |
| **3. Reconstruire Phase C (`seed 42`)** | `python -m src.b1_finalisation_runner --source-stats-mode original_reference --b2-source-threshold-mode shared_b1_source --bootstrap-reps 5000` | `results/b1_finalisation/` (`411` fichiers) + 3 banques B1 `seed 42` | ~70–90 min CPU, < 1 Go RAM, ~65 MiB disque |
| **4. Reconstruire Phase D (`seeds 42, 123, 456`)** | `python -m src.phase_d_multiseed` puis `phase_d_grid_diagnostic`, `phase_d_bottle_and_repro`, `phase_d_stats_and_ablations`, `scripts/generate_scientific_tables.py`, `scripts/generate_phase_d_notebooks.py`, `src.phase_d_manifest` | `12` nouvelles banques (`128 MiB`) + `results/phase_d/` (`419` fichiers, `271 MiB`) + `4` notebooks exécutés | **`~171 min` CPU mesurés** (`154,8 min` multiseed + `13,9 min` Grid + `1,8 min` Bottle + `<1 min` stats/tables/notebooks), RSS ~670 MiB |

---

## 3. Les 4 niveaux de reproductibilité depuis un clone propre

1. **Reproductibilité des tableaux (Niveau 1, sans MVTec AD) :** `python scripts/generate_scientific_tables.py` régénère les `19` paires `.md` + `.tex` (`booktabs`) en `< 2 s` depuis les CSV versionnés.
2. **Reproductibilité des analyses statistiques (Niveau 1, sans MVTec AD) :** `python -m src.phase_d_stats_and_ablations` recalcule les synthèses 3 graines, ablations, interactions, bootstrap $B = 5\,000$ (Holm-Bonferroni) et les 4 figures `fig_d01`–`fig_d04` en `~5 s` depuis `predictions_long_3seeds.csv` et `summary_by_seed_*.csv`.
3. **Disponibilité des artifacts d'inférence (Niveau 1 + poids ResNet18) :** toutes les `18` banques mémoire (`artifacts/` + `artifacts/multiseed/`), les `159` statistiques B2 (`results/b2_b3/*/alignment_stats/*.pt`) et tous les seuils source/conformes B3 sont versionnés et immédiatement exploitables par `src/serving/engine.py` et les scripts d'inférence dès que les poids ResNet18 sont en cache.
4. **Reproductibilité complète des expérimentations (Niveau 2, avec MVTec AD + ResNet18) :** exécution intégrale des pipelines `b3`, `b2_b3`, `b1_finalisation_runner` et `phase_d_*` ci-dessus (non relancée lors des vérifications rapides).

---

## 4. Compatibilité fins de ligne (CRLF/LF) sur Windows, Linux et macOS

- **Protection complète par `.gitattributes` :** les règles `artifacts/** -text -diff` et `results/** -text -diff` désactivent toute normalisation automatique de fins de ligne sur l'ensemble des artifacts scientifiques versionnés.
- **Correction de réindexation (259 fichiers) :** les `5` fichiers JSON de Phase C (`results/b1_finalisation/bank_audit/memory_bank_audit.json`, `results/b1_finalisation/bank_audit/scientific_provenance_and_timing.json`, `results/b1_finalisation/historical_integrity_baseline.json`, `results/b1_finalisation/latifa_retrieved_files_manifest.json`, `results/b1_finalisation/smoke_test/smoke_test_report.json`) et les `254` anciens fichiers CSV/JSON historiques (`6` dans `artifacts/`, `12` dans `results/baseline/`, `33` dans `results/lighting_shift/`, `36` dans `results/b2/`, `39` dans `results/b2b/`, `36` dans `results/b2c/`, `35` dans `results/b2_comparison/`, `14` dans `results/global_comparison/`, `43` dans `results/b3_extended/`) avaient été normalisés de CRLF vers LF lors de commits antérieurs à `.gitattributes`. Leurs octets originaux (confirmés identiques aux manifestes SHA-256) ont été réindexés sans modifier aucune valeur scientifique ni aucun manifeste.
- **Garantie sur tout clone propre :** les **`411 / 411`** fichiers Phase C, **`419 / 419`** fichiers Phase D, **`523 / 523`** essentiels historiques, **`826 / 826`** historiques versionnés et **`18 / 18`** banques mémoire conservent désormais leurs empreintes SHA-256 exactes sur Windows, Linux et macOS, même sans option spéciale de clonage.

---

## 5. Droits de redistribution MVTec AD (CC BY-NC-SA 4.0)

Les catégories MVTec AD déjà présentes sous `data/mvtec_ad/` (`892` fichiers avec `license.txt` et `readme.txt`), les artefacts numériques dérivés (banques mémoire `.pt` et statistiques d'alignement B2 `.pt`) ainsi que les figures visuelles diagnostiques contenant des images issues de MVTec AD (`results/phase_d/grid_visual_cases/panel_01..06.png`, `results/b3/*/figures/examples_*.png`, `results/b2_b3/*/test_evaluation/figures/example_*.png` et le Notebook 19) sont distribués uniquement à des fins académiques non commerciales sous licence **CC BY-NC-SA 4.0** avec attribution à **Bergmann et al. (CVPR 2019), MVTec Software GmbH**. Voir [LICENSES_AND_ATTRIBUTION.md](../LICENSES_AND_ATTRIBUTION.md).

Pour vérifier à tout moment l'intégrité et la disponibilité des ressources d'inférence (16 configurations `seed 42`) sans modifier aucun fichier :

```powershell
python scripts/prepare_artifacts.py --check
```
