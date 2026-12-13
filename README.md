# LightShift-PatchCore V2

**Détection d’anomalies industrielles robuste aux variations d’éclairage par augmentation photométrique, alignement des caractéristiques et calibration conforme.**

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15%2B-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker)](https://docs.docker.com/compose/)
[![MLflow](https://img.shields.io/badge/MLOps-MLflow-0194E2)](https://mlflow.org/)
[![Tests](https://img.shields.io/badge/tests-Pytest-0A9EDC?logo=pytest)](https://pytest.org/)

## Sommaire

- [Projet](#projet)
- [Objectifs et méthode](#objectifs-et-méthode)
- [Architecture](#architecture)
- [Données et protocole](#données-et-protocole)
- [Méthodes](#méthodes)
- [Résultats](#résultats)
- [Études complémentaires](#études-complémentaires)
- [Plateforme](#plateforme)
- [Installation et démarrage](#installation-et-démarrage)
- [API](#api)
- [Dépôt et notebooks](#dépôt-et-notebooks)
- [Reproductibilité et tests](#reproductibilité-et-tests)
- [Limites et perspectives](#limites-et-perspectives)
- [Références](#références)
- [Auteurs et licences](#auteurs-et-licences)

## Projet

Nous proposons un système de détection et de localisation d’anomalies industrielles conçu pour étudier la robustesse de PatchCore face aux changements d’éclairage. Une variation de luminosité, de contraste, de gamma, de température de couleur ou un ombrage directionnel peut déplacer les caractéristiques d’une image normale. Cela augmente les faux positifs, réduit le pouvoir discriminant et rend un seuil fixe moins fiable.

Nous séparons deux effets : le classement des images normales et anormales, mesuré notamment par l’AUROC, et la calibration du seuil de décision, mesurée par les faux positifs et le rappel. B1 enrichit les caractéristiques de référence; B2 aligne les caractéristiques sous changement de domaine; B3 ajuste un seuil à partir d’images normales de calibration.

Notre implémentation est une variante expérimentale simplifiée de PatchCore avec ResNet18. Elle ne prétend pas reproduire exactement la configuration originale publiée.

## Objectifs et méthode

Nous avons développé un protocole expérimental complet pour étudier l’effet des perturbations photométriques, renforcer la robustesse des représentations, réduire les fausses alertes et préserver le rappel ainsi que la localisation des défauts. Notre approche repose sur une comparaison factorielle à budget mémoire contrôlé, une séparation stricte entre images de référence, validation, calibration et test, et une validation statistique multi-graines sur trois graines (`42`, `123`, `456`). Nous avons également intégré l’ensemble des prédictions, comparaisons et analyses dans une plateforme web complète déployable via Docker Compose.

## Architecture

```mermaid
flowchart LR
  subgraph Science[Pipeline scientifique]
    A[Images normales de référence] --> B[Augmentations photométriques B1]
    B --> C[ResNet18 gelé, couches 2 et 3]
    C --> D[Banque mémoire et coreset]
    E[Image de test] --> F[Perturbation photométrique]
    F --> G[Extraction des caractéristiques]
    G --> H[Alignement B2]
    D --> I[Scoring k-NN]
    H --> I
    I --> J[Score et heatmap]
    K[Images normales de calibration] --> L[Seuil conforme B3]
    J --> M[Décision]
    L --> M
  end
  subgraph Software[Plateforme logicielle]
    N[Frontend Nginx] --> O[API FastAPI]
    P[Streamlit] --> O
    O --> Q[Moteur PatchCore et ressources versionnées]
    O --> R[SQLite]
    O --> S[MLflow]
  end
  T[Docker Compose] -. orchestre .-> N
  T -. orchestre .-> O
  T -. orchestre .-> P
  T -. orchestre .-> S
```

## Données et protocole

Les expériences utilisent trois catégories de MVTec AD. Les nombres ci-dessous décrivent le jeu de test original, avant les évaluations répétées sous perturbations.

| Catégorie | Test normal | Test anormal | Total test |
|---|---:|---:|---:|
| Bottle | 20 | 63 | 83 |
| Grid | 21 | 57 | 78 |
| Toothbrush | 12 | 30 | 42 |
| **Total** | **53** | **150** | **203** |

Cinq familles photométriques sont couvertes : Brightness, Contrast, Gamma, Color Temperature et Directional Shading. Chaque famille comprend cinq niveaux, soit 25 conditions au total : cinq conditions neutres et 20 perturbées. Les niveaux sont définis dans les exports versionnés et le code d’évaluation.

Les partitions `reference`, `validation`, `calibration_source`, `target_b2`, `target_b3` et `test` isolent respectivement la construction des banques, le choix des paramètres, les seuils source, l’ajustement des statistiques cibles, les seuils conformes cibles et l’évaluation finale. Les graines sont 42, 123 et 456. Les 243 600 décisions rapportées sont des évaluations répétées de 203 images originales sur conditions, méthodes et graines; elles ne représentent pas autant d’images distinctes.

## Méthodes

### PatchCore de référence

Nous utilisons un ResNet18 préentraîné et gelé, les couches intermédiaires `layer2` et `layer3`, des représentations concaténées de dimension 384, une banque mémoire de caractéristiques normales et une sélection de coreset. Le plus proche voisin fournit le score de patch; l’agrégation spatiale produit le score image et la heatmap. Les artefacts versionnés fixent le budget de mémoire employé dans les comparaisons.

### B1 — Banque mémoire enrichie

Nous augmentons les images normales de référence avec Brightness, Contrast, Gamma, Color Temperature et Directional Shading afin d’enrichir la banque mémoire sans image cible. Le budget reste égal à celui de Vanilla.

| Catégorie | Vecteurs | Dimension | Mémoire approximative |
|---|---:|---:|---:|
| Bottle | 7 761 | 384 | 11,37 Mio |
| Grid | 12 073 | 384 | 17,69 Mio |
| Toothbrush | 2 038 | 384 | 2,99 Mio |

### B2 — Alignement des caractéristiques

- **B2-A, AdaBN :** aligne les moyennes et écarts-types cibles sur les statistiques de référence; le protocole utilise 20 images cibles pour Bottle, 20 pour Grid et 5 pour Toothbrush.
- **B2-B, Instance Normalization :** normalise les caractéristiques à partir de chaque image, sans lot cible additionnel.
- **B2-C, CORAL :** aligne les covariances source et cible; cette estimation dépend du budget cible et peut être sensible au conditionnement des caractéristiques.

Les variantes ont des contraintes d’estimation différentes et leurs résultats varient selon la catégorie. Elles ne sont donc pas interchangeables.

### B3 — Calibration conforme

Pour `n` scores normaux de calibration triés par ordre croissant, le rang est `k = ceil((n + 1) × (1 − alpha))`. Le seuil est le score de rang `k`; si `k > n`, il est infini. Une image est déclarée anormale si son score dépasse strictement le seuil. L’alpha principal est 5 %, avec des seuils par catégorie et condition, calibrés sur des images normales.

B3 modifie la décision, pas le score ni la heatmap. Sa garantie est marginale sous l’hypothèse d’échangeabilité; elle ne garantit pas un FPR empirique inférieur à 5 % dans chaque condition, particulièrement sous dérive.

### Grille factorielle

Les 16 configurations croisent huit méthodes de score et l’activation de B3 :

| Sans B3 | Avec B3 |
|---|---|
| Vanilla | Vanilla+B3 |
| B2-A | B2-A+B3 |
| B2-B | B2-B+B3 |
| B2-C | B2-C+B3 |
| B1 | B1+B3 |
| B1+B2-A | B1+B2-A+B3 |
| B1+B2-B | B1+B2-B+B3 |
| B1+B2-C | B1+B2-C+B3 |

Cette grille permet d’étudier les effets principaux et les interactions de B1, B2 et B3.

## Résultats

Le tableau présente les moyennes des graines 42, 123 et 456 sur les 20 conditions perturbées. Les valeurs proviennent de `results/phase_d/multiseed/summary_by_seed_global.csv`; elles sont agrégées sur les catégories et les conditions selon le protocole versionné.

| Configuration | FPR (%) ↓ | Recall (%) ↑ | F1 (%) ↑ | AUROC image (%) ↑ | AP (%) ↑ | Pixel AUROC (%) ↑ | AUPRO (%) ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 50,01 | 87,83 | 84,44 | 92,93 | 97,01 | 96,09 | 84,96 |
| B1 | 41,17 | 87,04 | 85,08 | 93,97 | 97,47 | 96,54 | 86,41 |
| B2-A | 38,15 | 89,05 | 87,21 | 94,28 | 97,43 | 96,34 | 86,40 |
| B1+B2-A | 37,91 | 89,89 | 87,80 | 94,89 | 97,80 | 96,48 | 86,84 |
| B2-B | 71,82 | 99,17 | 88,13 | 89,07 | 95,87 | 96,49 | 86,98 |
| B1+B2-B | 70,10 | 99,17 | 88,33 | 88,95 | 95,82 | 96,64 | 87,45 |
| B2-C | 68,34 | 98,26 | 88,09 | 88,68 | 93,51 | 93,14 | 76,95 |
| B1+B2-C | 70,40 | 98,50 | 87,94 | 88,84 | 93,60 | 93,10 | 76,80 |
| Vanilla+B3 | 8,90 | 78,47 | 83,90 | 92,93 | 97,01 | 96,09 | 84,96 |
| B1+B3 | 8,85 | 79,94 | 85,06 | 93,97 | 97,47 | 96,54 | 86,41 |
| B2-A+B3 | 8,77 | 82,66 | 87,38 | 94,28 | 97,43 | 96,34 | 86,40 |
| B1+B2-A+B3 | 9,09 | 83,13 | 87,72 | 94,89 | 97,80 | 96,48 | 86,84 |
| B2-B+B3 | 6,97 | 70,19 | 75,14 | 89,07 | 95,87 | 96,49 | 86,98 |
| B1+B2-B+B3 | 6,12 | 69,39 | 75,06 | 88,95 | 95,82 | 96,64 | 87,45 |
| B2-C+B3 | 2,44 | 55,42 | 61,17 | 88,68 | 93,51 | 93,14 | 76,95 |
| B1+B2-C+B3 | 1,89 | 56,06 | 61,62 | 88,84 | 93,60 | 93,10 | 76,80 |

Nos expérimentations montrent que B1 seul réduit le FPR moyen de Vanilla de `50,01 %` (`± 3,05 pp`) à `41,17 %` (`± 3,21 pp`, `-8,85 pp`, bootstrap `[-11,01 ; -6,69 pp]`, $p_{\text{Holm}} = 0,0040$) et améliore l’AUROC de `92,93 %` à `93,97 %` ainsi que l’AUPRO de `84,96 %` à `86,41 %`, à budget mémoire strictement égal (au prix d’un léger recul moyen du rappel de `87,83 %` à `87,04 %`). Nos résultats mettent en évidence que B3 réduit fortement les faux positifs dans toutes les configurations, avec une baisse du rappel variable selon la méthode. Associé à B3, `B1+B3` améliore significativement le rappel (`+1,47 pp`, $p_{\text{Holm}} = 0,0040$) et le F1 (`+1,16 pp`, $p_{\text{Holm}} = 0,0040$) par rapport à `Vanilla+B3` à FPR équivalent (`8,85 %` vs `8,90 %`). `B1+B2-A+B3` obtient le rappel moyen le plus élevé parmi les configurations avec B3 (`83,13 ± 0,15 %`), avec un FPR de `9,09 ± 0,78 %` et la meilleure AUROC image (`94,89 ± 0,10 %`), mais son écart marginal de rappel vis-à-vis de `Vanilla+B2-A+B3` (`+0,47 pp`, bootstrap `[-0,24 ; +1,17 pp]`, $p_{\text{Holm}} = 0,3719$) n’est pas statistiquement significatif selon l’analyse appariée en grappes ($B = 5\,000$ réplicats sur les 203 images, correction Holm-Bonferroni ; intervalles Student inter-graines $K = 3, \text{df} = 2, t = 4,303$). `CORAL+B3` réduit fortement le FPR, mais dégrade sévèrement le rappel. Aucune méthode ne domine simultanément tous les critères.

Les détails statistiques complets (intervalles de confiance Student et bootstrap, ablations factorielles et synthèses méthodologiques) sont présentés dans [docs/SCIENTIFIC_METHODOLOGY_AND_RESULTS.md](docs/SCIENTIFIC_METHODOLOGY_AND_RESULTS.md), [les exports Phase D](results/phase_d/multiseed/) et [les exports des 16 méthodes](results/b1_finalisation/sixteen_methods/). Les figures versionnées incluent [la synthèse des 16 méthodes](results/b1_finalisation/global_summary/figures/fig01_global_16_methods_overview.png), [le compromis FPR-rappel](results/b1_finalisation/global_summary/figures/fig02_fpr_recall_tradeoff_16_methods.png), [les résultats par catégorie](results/b1_finalisation/global_summary/figures/fig03_by_category_16_methods.png), [les contrastes bootstrap](results/b1_finalisation/global_summary/figures/fig07_bootstrap_forest_primary_contrasts.png) et [les ablations factorielles](results/b1_finalisation/global_summary/figures/fig13_factorial_ablation_contrasts.png).

## Études complémentaires

Les exports B3 Extended comprennent la sensibilité à la taille de calibration et à alpha, l’analyse du rang conforme, la distribution théorique du risque conditionnel et ses simulations Monte Carlo, les validations bootstrap, la contamination et la dérive des conditions. Les simulations synthétiques sont identifiées séparément des évaluations sur images MVTec AD dans les exports et notebooks. Les résultats et figures disponibles sont répertoriés dans `results/b3_extended/` et les notebooks 07 à 10.

### Diagnostic Grid

Le notebook [19 — Diagnostic Grid et analyse CORAL](notebooks/19_Grid_Failure_Diagnostic_and_CORAL_Analysis.ipynb) documente les faux négatifs persistants, les distributions et marges de scores, le spectre et le conditionnement des covariances, la régularisation ridge et les analyses séparées de `layer2` et `layer3`. CORAL+B3 atteint 4,39 % de rappel sur Grid pour la graine 42 dans le périmètre perturbé. Les variantes CORAL exploratoires et les planches de cas servent au diagnostic; elles ne sont pas présentées comme des méthodes validées.

## Plateforme

La plateforme comprend sept pages :

1. **Overview** — état global et synthèse.
2. **Visual Inspection** — inférence réelle, upload, classification et heatmap.
3. **Model Comparison** — comparaison sur une même image des 16 méthodes.
4. **Conformal Calibration** — calibration B3 et études associées.
5. **Monitoring & Drift** — suivi des scores et diagnostics de dérive.
6. **Experiments & Results** — résultats multiseed, ablations, filtres et diagnostic Grid.
7. **Inspection History** — historique persistant et traçabilité.

Les captures réelles des sept pages proviennent de la validation Docker :

| Overview | Inspection visuelle | Comparaison |
|---|---|---|
| ![Overview](docs/platform/screenshots/b1_multiseed_docker_validation/overview_desktop.png) | ![Inspection visuelle](docs/platform/screenshots/b1_multiseed_docker_validation/inspection_desktop.png) | ![Comparaison](docs/platform/screenshots/b1_multiseed_docker_validation/comparison_desktop.png) |

| Calibration conforme | Monitoring | Expériences |
|---|---|---|
| ![Calibration](docs/platform/screenshots/b1_multiseed_docker_validation/calibration_desktop.png) | ![Monitoring](docs/platform/screenshots/b1_multiseed_docker_validation/monitoring_desktop.png) | ![Résultats](docs/platform/screenshots/b1_multiseed_docker_validation/experiments_desktop.png) |

| Historique |
|---|
| ![Historique](docs/platform/screenshots/b1_multiseed_docker_validation/history_desktop.png) |

La validation Docker a couvert les quatre services healthy, les 16 configurations en inférence, la persistance SQLite après redémarrage, l’import idempotent MLflow de 210 runs historiques et les sept pages sur desktop, tablette et mobile. Le rapport détaillé est [ici](PLATFORM_B1_MULTISEED_INTEGRATION_REPORT.md).

## Technologies

| Domaine | Technologies utilisées |
|---|---|
| Deep learning | PyTorch, Torchvision, ResNet18 |
| Images et analyse | OpenCV, Pillow, NumPy, Pandas, SciPy, scikit-learn |
| API et interface | FastAPI, Uvicorn, Nginx, HTML, CSS, JavaScript, Chart.js, Streamlit |
| Persistance et suivi | SQLite, MLflow |
| Déploiement | Docker Compose |
| Recherche et validation | Jupyter, Pytest, Playwright |

## Installation et démarrage

### Prérequis

Python 3.11, Git et, pour la plateforme complète, Docker Desktop avec Docker Compose. L’inférence requiert les 18 banques mémoire et seuils versionnés sous `artifacts/`, les 159 statistiques d’alignement B2 sous `results/b2_b3/` et les poids officiels ResNet18 (`torchvision`). Les trois catégories MVTec AD (`bottle`, `grid`, `toothbrush` — `892` fichiers avec leurs fichiers officiels `license.txt` et `readme.txt`) sont déjà présentes sous `data/mvtec_ad/` dans la branche `main` (distribution académique non commerciale sous CC BY-NC-SA 4.0 ; source officielle : [site MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)).

```powershell
git clone --branch main https://github.com/ABARKHAfatimaezzahra/-LightShift-PatchCore-V2.git
Set-Location .\-LightShift-PatchCore-V2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-platform.txt
```

Télécharger les poids officiels du ResNet18 préentraîné dans le cache Torch :

```powershell
python -c "from torchvision.models import resnet18, ResNet18_Weights; resnet18(weights=ResNet18_Weights.DEFAULT)"
```

Pour Compose, créer `.env` à partir de `.env.example` et ajuster `TORCH_CACHE_DIR` vers le dossier contenant `torch/hub/checkpoints/resnet18-f37072fd.pth`. Les ports par défaut sont 8000 (API), 8501 (Nginx), 8502 (Streamlit) et 5000 (MLflow). Ils se configurent avec `LIGHTSHIFT_API_PORT`, `LIGHTSHIFT_FRONTEND_PORT`, `LIGHTSHIFT_STREAMLIT_PORT` et `LIGHTSHIFT_MLFLOW_PORT`.

```powershell
docker compose config -q
docker compose up --build -d
docker compose ps
```

Accès : [interface web](http://localhost:8501), [documentation API](http://localhost:8000/docs), [Streamlit](http://localhost:8502), [MLflow](http://localhost:5000). Si le port 5000 est pris, définir `LIGHTSHIFT_MLFLOW_PORT=15000` dans `.env`.

Les ports peuvent être renseignés dans `.env`, par exemple `LIGHTSHIFT_MLFLOW_PORT=15000`. Les volumes Compose conservent SQLite et MLflow. Les montages `artifacts/` et `results/` sont en lecture seule pour l’API.

## API

La documentation OpenAPI interactive est disponible sur `/docs`. Les principaux endpoints sont :

| Endpoint | Rôle |
|---|---|
| `GET /health`, `GET /metadata` | Santé et méthodes/artéfacts disponibles |
| `POST /predict`, `POST /compare` | Prédiction et comparaison sur image |
| `POST /calibrate`, `GET /calibrations` | Calibration de déploiement et versions |
| `GET /metrics`, `GET /monitoring/drift` | Métriques et diagnostics de dérive |
| `GET /history` | Historique des inspections |
| `GET /experiments` | Résultats scientifiques filtrés et paginés |
| `GET /tracking` | État et liens MLflow |
| `GET /scientific/resources`, `GET /scientific/files/{resource_id}` | Inventaire autorisé et téléchargement scientifique |

Les contrats exacts et paramètres sont consultables dans OpenAPI et dans [la documentation d’intégration scientifique](docs/platform/API_SCIENTIFIC_INTEGRATION.md). Exemple de santé : `curl http://localhost:8000/health`. La prédiction et la comparaison acceptent les images multipart et les champs de méthode décrits par OpenAPI.

## Dépôt et notebooks

| Dossier | Rôle |
|---|---|
| `src/` | PatchCore, B1/B2/B3, statistiques, diagnostic et service |
| `artifacts/` | Banques, seuils et paramètres versionnés requis pour l’inférence |
| `results/` | Exports expérimentaux, manifestes et figures |
| `notebooks/` | Analyses exploratoires et validation scientifique |
| `api/`, `frontend/` | API REST et interface web |
| `tests/` | Tests unitaires, API, intégrité et plateforme |
| `scripts/` | Import MLflow, génération des tableaux et démarrage local |
| `docs/` | Architecture, reproductibilité, API et captures d’écran |

Les notebooks sont organisés par catégorie (`bottle/`, `grid/`, `toothbrush/`), puis par étude globale : [05 — évaluation B3](notebooks/05_B3_Global_Evaluation.ipynb), [06 — comparaison B2/B3](notebooks/06_B2_B3_Global_Comparison.ipynb), [07–10 — études B3 Extended](notebooks/07_B3_SampleSize_and_Alpha_Sensitivity.ipynb), [11 — audit B1](notebooks/11_B1_Memory_Bank_Audit_and_Evaluation.ipynb), [12 — alignement B1/B2](notebooks/12_B1_B2_Feature_Alignment.ipynb), [13 — calibration B1/B3](notebooks/13_B1_B3_Conformal_Calibration.ipynb), [14–15 — validation et 16 méthodes](notebooks/14_B1_B2_B3_Validation.ipynb), [16 — ablations et statistiques](notebooks/16_Ablation_and_Statistical_Validation.ipynb), [17–18 — multiseed](notebooks/17_Multiseed_Three_Seeds_Comparison.ipynb), [19 — diagnostic Grid](notebooks/19_Grid_Failure_Diagnostic_and_CORAL_Analysis.ipynb) et [20 — reproductibilité](notebooks/20_Reproducibility_Bottle_Audit_and_Tables.ipynb).

## Reproductibilité et tests

**Niveau 1 — exports versionnés.** Les manifestes SHA-256 permettent de vérifier les ressources et les 38 tableaux Markdown/LaTeX sont régénérables. Les analyses statistiques, banques et seuils versionnés sont réutilisables. Le niveau 1 a été validé depuis un clone indépendant; voir le [guide d’artefacts historiques](docs/HISTORICAL_ARTIFACTS_AND_REPRODUCIBILITY.md).

**Niveau 2 — réexécution complète.** Il nécessite le téléchargement officiel du dataset et des poids, puis la construction des banques, extraction des caractéristiques, calibration et évaluation. La réexécution exhaustive n’a pas été revendiquée lors de la validation de la plateforme.

Commandes usuelles :

```powershell
python scripts/prepare_artifacts.py --check
python -m pytest -q
python scripts/generate_scientific_tables.py --phase-d
```

Le contrôle de ce dépôt a donné **110 passed, 3 skipped, 1 xfailed, 41 subtests passed**; le cas xfailed est documenté et les trois tests ignorés dépendent d’artefacts opt-in. La validation dédiée après Docker a aussi réussi les deux tests d’intégrité Level 1/2. Le rapport détaille les tests API, inférence réelle, persistance, navigation et vues responsives; les tests ignorés ne sont pas présentés comme réussis.

## Limites et perspectives

Notre étude couvre trois catégories et des variations photométriques synthétiques, avec trois graines, des effectifs de calibration limités pour Toothbrush et des budgets cibles différents selon B2. Le backbone ResNet18 est une variante simplifiée de PatchCore. CORAL est sensible à certaines textures et l’échangeabilité peut être compromise par une dérive réelle. Les décisions répétées sur les mêmes images ne remplacent pas une validation sur un benchmark indépendant.

Nous souhaitons étudier les corruptions non photométriques, les couches et tailles de coreset, les familles d’augmentation individuellement, la sensibilité du budget cible, d’autres méthodes de détection et une validation externe sur MVTec AD 2. Un adaptateur léger appris (B4) reste une perspective; il n’est pas implémenté dans cette version.

## Références

1. Karsten Roth, Latha Pemula, Joaquin Zepeda, Bernhard Schölkopf, Thomas Brox et Peter Gehler. “[Towards Total Recall in Industrial Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html)”. CVPR, 2022.
2. Paul Bergmann, Michael Fauser, David Sattlegger et Carsten Steger. “[MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)”. CVPR, 2019.
3. Yanghao Li, Naiyan Wang, Jianping Shi, Jiaying Liu et Xiaodi Hou. “[Revisiting Batch Normalization for Practical Domain Adaptation](https://arxiv.org/abs/1603.04779)”. ICLR, 2017.
4. Baochen Sun et Kate Saenko. “[Deep CORAL: Correlation Alignment for Deep Domain Adaptation](https://doi.org/10.1007/978-3-319-49409-8_35)”. ECCV, 2016.
5. Dmitry Ulyanov, Andrea Vedaldi et Victor Lempitsky. “[Instance Normalization: The Missing Ingredient for Fast Stylization](https://arxiv.org/abs/1607.08022)”. arXiv:1607.08022, 2016.
6. Anastasios N. Angelopoulos et Stephen Bates. “[A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511)”. arXiv:2107.07511, 2021.
7. Lars Heckler-Kram, Jan-Hendrik Neudeck, Ulla Scheler, Rebecca König et Carsten Steger. “[The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection](https://doi.org/10.1007/s11263-026-02743-0)”. International Journal of Computer Vision, 134(4), 2026.

## Auteurs et licences

Projet réalisé par l’**Équipe EQ06** — **Aya FARMATI**, **Fatima Ezzahra ABARKHA** et **Latifa AIT ALLA** — École Nationale des Sciences Appliquées de Berrechid (ENSA Berrechid), filière Ingénierie des Systèmes d’Information et Big Data, année universitaire 2026–2027.

MVTec AD (`data/mvtec_ad/{bottle,grid,toothbrush}/`, incluant `license.txt` et `readme.txt`) ainsi que les artefacts numériques et visuels dérivés des images MVTec AD (banques mémoire `.pt`, statistiques d’alignement B2 `.pt`, planches visuelles diagnostiques et captures illustrant une inspection réelle) sont distribués **strictement à des fins académiques et de recherche non commerciales** sous licence [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), avec attribution obligatoire à **Bergmann et al. (CVPR 2019), MVTec Software GmbH** et partage dans les mêmes conditions. Les conditions détaillées d’attribution et de licence des composants tiers (Torchvision ResNet18, Chart.js, Lucide) sont documentées dans [LICENSES_AND_ATTRIBUTION.md](LICENSES_AND_ATTRIBUTION.md). Le code original de l’équipe n’est pas associé ici à une licence commerciale globale ajoutée arbitrairement.
