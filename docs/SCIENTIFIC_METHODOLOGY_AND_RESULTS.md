# Méthodologie Scientifique, Protocoles et Synthèse des Résultats — LightShift-PatchCore V2

Ce document rassemble les spécifications scientifiques, les protocoles expérimentaux figés, les choix de modélisation et les résultats détaillés de **LightShift-PatchCore V2** (Équipe EQ06 — Aya FARMATI, Fatima Ezzahra ABARKHA, Latifa AIT ALLA — ENSA Berrechid, 2026–2027).

---

## 1. Problématique et séparation discrimination / calibration

Nous étudions la détection et la localisation d'anomalies industrielles sous variations photométriques sans réentraîner le backbone CNN. Une dérive d'éclairage (luminosité, contraste, gamma, température de couleur, ombrage directionnel) décale la distribution des caractéristiques d'images normales, ce qui provoque deux effets distincts :
1. **Dégradation du pouvoir discriminant** (séparation entre scores normaux et anormaux, mesurée par Image AUROC, Average Precision, Pixel AUROC et AUPRO).
2. **Désalignement du seuil de décision** (explosion du taux de faux positifs `FPR` lorsqu'un seuil calibré sur le domaine source est appliqué sous dérive).

Notre approche repose sur une grille factorielle $2 \times 4 \times 2 = 16$ configurations croisant :
- **Banque mémoire (`Vanilla` vs `B1`)** : banque standard vs banque enrichie par augmentations photométriques modérées à budget mémoire strictement égal.
- **Alignement des caractéristiques (`None`, `B2-A` AdaBN, `B2-B` Instance Normalization, `B2-C` CORAL)** : compensation statistique des caractéristiques `layer2+layer3`.
- **Calibration conforme (`sans B3` vs `+B3`)** : seuil source fixe (quantile 0,95) vs seuil split-conformal exact à $\alpha = 0,05$.

---

## 2. Architecture PatchCore simplifiée (ResNet18) vs configuration publiée

Notre implémentation (`src/patchcore.py`) constitue une **variante légère CPU basée sur ResNet18**, explicitement distinguée de la configuration originale de Roth et al. (CVPR 2022) :

| Paramètre | PatchCore publié (Roth et al., CVPR 2022) | LightShift-PatchCore V2 (`src/patchcore.py`) |
|---|---|---|
| Backbone gelé | WideResNet-50-2 (~68,9 M paramètres) | **ResNet18** `IMAGENET1K_V1` (~11,7 M paramètres) |
| Couches & dimension | `layer2+layer3` → pooling adaptatif **1 024D** | `layer2` (128) + `layer3` (256) → **384D** |
| Prétraitement | `Resize(256)` + `CenterCrop(224)` | `Resize((224, 224))` direct + normalisation ImageNet |
| Agrégation spatiale locale | `AvgPool2d(3, stride=1, padding=1)` (`28×28`) | `AvgPool2d(3, stride=1, padding=1)` (`28×28`) |
| Projection coreset | Aléatoire **128D**, ratios 1 % / 10 % | Aléatoire **32D**, ratio 10 % (`Vanilla`) / 5 % sur $2\times$ vues (`B1`) |
| Scoring image | FAISS + reweighting $b = 9$ voisins | `NearestNeighbors(1, algorithm='brute')` exact (1-NN max) |
| Carte d'anomalie pixel | Interpolation bilinéaire `224×224` + **flou gaussien $\sigma=4$** | Interpolation bilinéaire `224×224` **sans flou gaussien** |
| Partitionnement | Tout `train/good` dans la banque | **5 partitions disjointes anti-fuite** |

---

## 3. Partitions anti-fuite et protocole expérimental figé

Sources d'autorité : `artifacts/{bottle,grid,toothbrush}_splits.csv` (vérifiées disjointes et sans accès au répertoire `test/` lors de la calibration via `src/b1_partition_guard.py`).

| Catégorie | `train/good` | `reference` | `validation` | `calibration_source` | `target_b2` | `target_b3` | `test` (normal / anormal / total) | Budget mémoire (vecteurs × 384D / MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Bottle** | 209 | 99 | 20 | 20 | 20 | 50 | 20 / 63 / 83 | `7 761 × 384` (`11,37 MiB`) |
| **Grid** | 264 | 154 | 20 | 20 | 20 | 50 | 21 / 57 / 78 | `12 073 × 384` (`17,69 MiB`) |
| **Toothbrush** | 60 | 26 | 5 | 5 | 5 | 19 | 12 / 30 / 42 | `2 038 × 384` (`2,99 MiB`) |
| **Total** | **533** | **279** | **45** | **45** | **45** | **119** | **53 / 150 / 203** | **`32,04 MiB` par famille/graine** |

### Conditions photométriques et séparation des périmètres
- **5 familles × 5 facteurs = 25 conditions** (`src/lighting_shift.py`), générées à la volée :
  - **5 conditions neutres** (`neutral_conditions`) : `Brightness=1.0`, `Contrast=1.0`, `Gamma=1.0`, `Color Temperature=0.0`, `Directional Shading=0.0`.
  - **20 conditions perturbées** (`photometric_shifts`, périmètre principal) : 4 niveaux non neutres par famille.
  - **25 conditions complètes** (`all_conditions`) : rapportées séparément.
- **Graines aléatoires (`42`, `123`, `456`) :** font varier (1) la projection gaussienne aléatoire $384 \times 32$, (2) l'indice de départ du parcours glouton coreset et (3) l'affectation équilibrée des 10 augmentations modérées B1 (`results/phase_d/frozen_multiseed_protocol.json`). Les 18 banques mémoire (3 graines × 2 familles × 3 catégories) respectent un budget mémoire strictement identique.
- **Volume d'évaluation multi-graines :** `3` graines × `16` configurations × `3` catégories × `25` conditions = **`3 600` lignes condition** et `3 × 16 × 25 × 203` = **`243 600` décisions appariées** (évaluations répétées des 203 images originales de test).

---

## 4. Briques méthodologiques B1, B2 et B3

### B1 — Banque mémoire enrichie par augmentation photométrique (`src/b1_*.py`)
Chaque image normale de `reference` est doublée d'une vue augmentée par une perturbation photométrique modérée (affectation équilibrée sur 10 niveaux), générant $2\times$ patches candidats puis sélectionnant un coreset à ratio `5 %` (contre `10 %` sur $1\times$ vues pour Vanilla) afin de maintenir un **budget mémoire strictement égal** à Vanilla, sans aucune image cible.

### B2 — Alignement statistique des caractéristiques (`src/b2_alignment.py`)
- **B2-A (AdaBN-like) :** aligne moyenne et écart-type par canal de `target_b2` vers `reference` (les canaux de variance quasi nulle $\sigma \le 10^{-4}$ sont laissés inchangés). Budget cible : `20/20/5` images.
- **B2-B (Instance Normalization) :** normalise les caractéristiques spatialement par image puis recalibre sur les statistiques de `reference`, sans lot cible (`0/0/0`).
- **B2-C (CORAL) :** blanchiment et recoloration des matrices de covariance `layer2` (`128×128`) et `layer3` (`256×256`) en `float64`, régularisation $\text{ridge} = \max(10^{-8}, 10^{-3} \cdot \overline{\text{diag}}(\Sigma_{\text{src}}))$, troncature des valeurs propres négatives à zéro. Budget cible : `20/20/5` images.
- Les 159 fichiers d'alignement `results/b2_b3/{cat}/{b2_a,b2_b,b2_c}/alignment_stats/*.pt` (`source_stats_mode = "original_reference"`) sont partagés en lecture seule entre les variantes Vanilla et B1 afin d'isoler l'effet pur de la banque mémoire.

### B3 — Calibration conforme (`src/b3_calibration.py`)
Pour $n$ scores normaux de calibration triés $s_{(1)} \le \dots \le s_{(n)}$ et un niveau nominal $\alpha = 0,05$ :
$$k = \left\lceil (n + 1)(1 - \alpha) \right\rceil, \qquad \hat{q}_k = \begin{cases} s_{(k)} & \text{si } k \le n, \\ +\infty & \text{si } k > n. \end{cases}$$
Décision stricte : anomalie si $s(x) > \hat{q}_k$. B3 ne modifie ni les scores, ni les heatmaps, ni les métriques indépendantes du seuil (invariance vérifiée à `0.0` exact sur les 3 graines). Pour $\alpha = 0,05$, un seuil fini exige $n \ge 19$ (`k = 49` pour Bottle/Grid à $n=50$ ; `k = 19` pour Toothbrush à $n=19$).

---

## 5. Résultats consolidés sur 3 graines (`42, 123, 456`) et validation statistique

Périmètre principal : **`photometric_shifts` (20 conditions perturbées, macro-moyenne équipondérée sur les 3 catégories)**. Sources : `results/phase_d/statistical_validation/multiseed_method_summary_global.csv` et `multiseed_bootstrap_paired_contrasts.csv`.

### 5.1. Synthèse multi-graines ($K = 3, \text{df} = 2, t_{0.975,2} = 4,303$)

| Configuration | Budget cible (B/G/T) | FPR (%) moy ± std | Recall (%) moy ± std | F1 (%) moy ± std | Image AUROC (%) moy ± std | AUPRO (%) moy ± std |
|---|---:|---:|---:|---:|---:|---:|
| `Vanilla` | 0/0/0 | 50,01 ± 3,05 | 87,83 ± 1,55 | 84,44 ± 0,67 | 92,93 ± 0,25 | 84,96 ± 0,22 |
| `B1` | 0/0/0 | **41,17 ± 3,21** | 87,04 ± 1,29 | 85,08 ± 0,59 | **93,97 ± 0,10** | **86,41 ± 0,16** |
| `Vanilla+B2-A` | 20/20/5 | 38,15 ± 4,29 | 89,05 ± 2,30 | 87,21 ± 1,08 | 94,28 ± 0,18 | 86,40 ± 0,24 |
| `B1+B2-A` | 20/20/5 | 37,91 ± 2,43 | **89,89 ± 1,78** | **87,80 ± 0,94** | **94,89 ± 0,10** | **86,84 ± 0,22** |
| `Vanilla+B2-B` | 0/0/0 | 71,82 ± 1,65 | 99,17 ± 0,40 | 88,13 ± 0,08 | 89,07 ± 0,30 | 86,98 ± 0,18 |
| `B1+B2-B` | 0/0/0 | 70,10 ± 2,15 | 99,17 ± 0,17 | 88,33 ± 0,35 | 88,95 ± 0,54 | **87,45 ± 0,12** |
| `Vanilla+B2-C` | 20/20/5 | 68,34 ± 1,70 | 98,26 ± 0,48 | 88,09 ± 0,21 | 88,68 ± 0,04 | 76,95 ± 0,14 |
| `B1+B2-C` | 20/20/5 | 70,40 ± 3,63 | 98,50 ± 0,42 | 87,94 ± 0,30 | 88,84 ± 0,27 | 76,80 ± 0,05 |
| `Vanilla+B3` | 50/50/19 | 8,90 ± 0,48 | 78,47 ± 0,29 | 83,90 ± 0,27 | 92,93 ± 0,25 | 84,96 ± 0,22 |
| `B1+B3` | 50/50/19 | 8,85 ± 0,45 | 79,94 ± 0,85 | 85,06 ± 0,88 | **93,97 ± 0,10** | **86,41 ± 0,16** |
| `Vanilla+B2-A+B3` | 70/70/24 | 8,77 ± 0,95 | 82,66 ± 0,84 | 87,38 ± 0,58 | 94,28 ± 0,18 | 86,40 ± 0,24 |
| `B1+B2-A+B3` | 70/70/24 | 9,09 ± 0,78 | **83,13 ± 0,15** | **87,72 ± 0,18** | **94,89 ± 0,10** | **86,84 ± 0,22** |
| `Vanilla+B2-B+B3` | 50/50/19 | 6,97 ± 0,87 | 70,19 ± 0,53 | 75,14 ± 0,15 | 89,07 ± 0,30 | 86,98 ± 0,18 |
| `B1+B2-B+B3` | 50/50/19 | 6,12 ± 0,64 | 69,39 ± 0,84 | 75,06 ± 0,39 | 88,95 ± 0,54 | **87,45 ± 0,12** |
| `Vanilla+B2-C+B3` | 70/70/24 | 2,44 ± 0,49 | 55,42 ± 0,23 | 61,17 ± 0,19 | 88,68 ± 0,04 | 76,95 ± 0,14 |
| `B1+B2-C+B3` | 70/70/24 | 1,89 ± 0,42 | 56,06 ± 0,09 | 61,62 ± 0,08 | 88,84 ± 0,27 | 76,80 ± 0,05 |

### 5.2. Contrastes appariés clés — Bootstrap en grappes ($B = 5\,000$, 203 images, Holm-Bonferroni $m=10$)

| Contraste (`photometric_shifts`, Global Macro) | $\Delta$ FPR `[IC 95 %]` ($p_{\text{Holm}}$) | $\Delta$ Recall `[IC 95 %]` ($p_{\text{Holm}}$) | $\Delta$ F1 `[IC 95 %]` ($p_{\text{Holm}}$) |
|---|---|---|---|
| `B1 - Vanilla` | **`-8,85 pp`** `[-11,01 ; -6,69]` (`0,0040`) | `-0,79 pp` `[-1,27 ; -0,33]` (`0,0040`) | `+0,64 pp` `[+0,17 ; +1,10]` (`0,0672`) |
| `B1+B3 - Vanilla+B3` | `-0,05 pp` `[-0,88 ; +0,72]` (`1,0000`) | **`+1,47 pp`** `[+0,67 ; +2,26]` (`0,0040`) | **`+1,16 pp`** `[+0,49 ; +1,85]` (`0,0040`) |
| `B1+B2-A+B3 - Vanilla+B2-A+B3` | `+0,32 pp` `[-0,24 ; +0,91]` (`1,0000`) | `+0,47 pp` `[-0,24 ; +1,17]` (`0,3719`, NS) | `+0,34 pp` `[-0,23 ; +0,88]` (`0,8398`, NS) |
| `B1+B2-A+B3 - B1+B3` | `+0,24 pp` `[-0,95 ; +1,49]` (`1,0000`) | **`+3,18 pp`** `[+1,78 ; +4,68]` (`0,0040`) | **`+2,65 pp`** `[+1,52 ; +3,91]` (`0,0040`) |
| `B1+B3 - B1` | **`-32,32 pp`** `[-37,24 ; -27,47]` (`0,0040`) | `-7,10 pp` `[-9,54 ; -5,06]` (`0,0040`) | `-0,02 pp` `[-1,85 ; +1,52]` (`1,0000`) |

**Interprétation rigoureuse :** les intervalles inter-graines ($K=3$) capturent la variabilité de construction des banques, tandis que le bootstrap en grappes sur les 203 images mesure l'incertitude d'échantillonnage test à seuils fixés (sans inclure la variance de calibration). Comme les catégories MVTec AD constituent un benchmark historique déjà exploré, ces comparaisons ont un statut d'**analyses de robustesse / exploratoires**.

---

## 6. Études complémentaires B3 Extended (`results/b3_extended/`, notebooks 07–10)

Huit axes d'analyse ont été menés sans modifier les scores ni les banques existantes :
1. **Sensibilité à la taille de calibration $n$ (QR4) :** grille $\{0, 1, 5, 10, 19, 20, 25, 30, 40, 50\}$ sur 10 graines appariées. Preuve empirique et analytique que $n \le 18 \implies \hat{q}_k = +\infty$ à $\alpha = 0,05$.
2. **Distribution théorique Beta & Beta-Binomiale :** sous échangeabilité et scores continus (0 ex æquo vérifié sur les 300 vecteurs réels), $R(\mathcal{D}_{\text{cal}}) \sim \mathrm{Beta}(n+1-k, k)$ : pour $n=50$ ($\mathrm{Beta}(2,49)$), $\mathbb{E}[R]=0,0392$ et $\mathbb{P}(R>0,05)=27,94\%$; pour $n=19$ ($\mathrm{Beta}(1,19)$), $\mathbb{E}[R]=0,0500$ et $\mathbb{P}(R>0,05)=37,74\%$.
3. **Simulations Monte Carlo ($20\,000$ répétitions, synthétique) :** accord exact avec la loi Beta sur lois Normale, Exponentielle et Log-Normale (KS $p \in [0,055 ; 0,903]$) et conservatisme démontré sous ex æquo.
4. **Sensibilité exploratoire à $\alpha$ :** $\alpha \in \{0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20\}$ ($\alpha=0,05$ conservé comme référence).
5. **Diagnostic Toothbrush :** deux images normales test (`006.png` et `007.png`) concentrent la majorité des faux positifs (`73,9 %` pour `Vanilla+B3` et `86,0 %` pour `B2-A+B3` sous perturbations) ; un décalage significatif `train/good` vs `test/good` existe dès la condition neutre (KS $p = 0,0077$), amplifié par le pas discret $1/12 = 8,33\%$ et $n=19$.
6. **Bootstrap apparié en grappes ($B=5\,000$)** sur les 4 paires historiques Vanilla/B2 avec vs sans B3.
7. **Contamination de la calibration (simulation synthétique, sans aucune anomalie test MVTec AD) :** point de rupture exact $c_{\text{rupture}} = n+1-k$ ($c=1$ pour $n=19$, $c=2$ pour $n=50$).
8. **Dérive post-calibration ($25 \times 25$) :** calibrer en condition neutre puis évaluer sous perturbations fait monter le FPR macro de `8,57 %` à `46,54 %` pour `Vanilla+B3` (`24,44 %` pour `Vanilla+B2-A+B3`), illustrant la perte de validité de la garantie lorsque l'échangeabilité est rompue.

---

## 7. Diagnostic approfondi sur Grid (`results/phase_d/grid_diagnostics/`, notebook 19)

Sur Grid (`photometric_shifts`), `Vanilla+B2-C+B3` chute à **`4,39 %`** de rappel en `seed 42` (`4,47 ± 0,15 %` sur 3 graines) et `B1+B2-C+B3` à **`4,47 %`** en `seed 42` (`4,18 ± 0,27 %` sur 3 graines), avec une AUROC réduite à `69,7 %`.

- **Mécanisme isolé expérimentalement :**
  1. Sur `layer3` (`256×256`) estimée sur `n_target_b2 = 20` textures périodiques de Grid, 30 valeurs propres sources sont $< 10^{-4}$ avec `ridge ≈ 1,70e-5`, produisant un opérateur de blanchiment mal conditionné (`A_sv_max = 3,89–4,19` dès la condition neutre).
  2. Ce mauvais conditionnement crée une queue droite importante sur les scores normaux (`p95 normal = 3,021 > p95 anormal = 3,012`).
  3. Le seuil conforme B3 ($k = 49/50$) s'ancre dans cette queue (`3,15–3,20`), rejetant `1 013 / 1 140` détections pré-B3 pour Vanilla et `1 031 / 1 140` pour B1.
- **Ablations diagnostiques exploratoires (3 conditions historiques) :** `CORAL layer3_only` reproduit l'effondrement (`3,51 %–7,02 %` Recall B3), alors que `CORAL layer2_only` préserve `45,61 %–63,16 %` Recall B3 et que l'augmentation du `ridge` (`1e-3 → 1.0`) restaure monotonement AUROC et Recall. Ces variantes restent **strictement diagnostiques et exploratoires** (non substituées au CORAL de référence).
- **Défaut le plus difficile :** `glue` (`24,55 %` Recall même sous `B1+B2-A+B3`). Six planches visuelles (`12` cas, dont 2 cas défavorables à B1) sont archivées sous `results/phase_d/grid_visual_cases/` (CC BY-NC-SA 4.0).

---

## 8. Reconstruction isolée des exports Bottle et tableaux scientifiques automatiques

- **Exports Bottle reconstruits (`results/phase_d/bottle_reconstructed_exports/`) :** 15 fichiers historiques pré-B3 manquants ont été reconstruits dans un répertoire isolé, vérifiés par SHA-256 (`bottle_reconstruction_manifest.json`), sans modifier un seul fichier historique existant.
- **Tableaux scientifiques (`results/phase_d/scientific_tables/`) :** `python scripts/generate_scientific_tables.py` régénère automatiquement **19 paires (38 fichiers)** `.md` + `.tex` (`booktabs`) depuis les CSV versionnés, accompagnées de `tables_manifest.json` et `pdf_13_tables_reconciliation.json` (réconciliation explicite avec les 13 tableaux de `reports/LightShift_Rapport_Avancement_Final.pdf`).

---

## 9. Manifestes d'intégrité et reproductibilité

- `results/b1_finalisation/manifest.json` : 411 fichiers Phase C hachés SHA-256.
- `results/phase_d/manifest.json` : 419 fichiers Phase D hachés SHA-256 + conformité RFC 8259 de 166 JSON.
- `results/b1_finalisation/historical_integrity_baseline.json` : 1 801 empreintes historiques (826 versionnées dans Git + 975 archives `.npz` / checkpoints locaux reconstructibles documentés dans [docs/HISTORICAL_ARTIFACTS_AND_REPRODUCIBILITY.md](HISTORICAL_ARTIFACTS_AND_REPRODUCIBILITY.md)).
- `results/b3_extended/manifest.json` : inventaire complet des 8 études B3 Extended.
- Script de vérification des ressources d'inférence : `python scripts/prepare_artifacts.py --check`.
