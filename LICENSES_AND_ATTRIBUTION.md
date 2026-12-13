# Licences, Attributions et Conditions d'Utilisation — LightShift-PatchCore V2

Ce dépôt rassemble un projet de recherche académique non commercial réalisé à l'**École Nationale des Sciences Appliquées de Berrechid (ENSA Berrechid)**, filière **Ingénierie des Systèmes d'Information et Big Data**, année universitaire **2026–2027**, par l'**Équipe EQ06** (**Aya FARMATI**, **Fatima Ezzahra ABARKHA**, **Latifa AIT ALLA**).

---

## 1. Dataset MVTec AD et artefacts dérivés — Licence CC BY-NC-SA 4.0

### 1.1. Matériel source présent dans le dépôt
Les trois catégories **Bottle**, **Grid** et **Toothbrush** du dataset **MVTec AD** (`data/mvtec_ad/`, 892 fichiers, incluant les fichiers officiels `license.txt` et `readme.txt` dans chaque sous-dossier de catégorie) sont distribuées par **MVTec Software GmbH** sous licence **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** :

- **Copyright :** `Copyright 2019 MVTec Software GmbH`
- **Citation obligatoire :**
  > Paul Bergmann, Michael Fauser, David Sattlegger et Carsten Steger, *« MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection »*, IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019.
- **Site officiel :** <https://www.mvtec.com/research-teaching/datasets/mvtec-ad>
- **Texte intégral de la licence :** <https://creativecommons.org/licenses/by-nc-sa/4.0/> (également présent dans `data/mvtec_ad/{bottle,grid,toothbrush}/license.txt`).
- **Clause de non-garantie (Section 5 CC BY-NC-SA 4.0) :** le matériel sous licence et ses adaptations sont fournis « en l'état » (*as-is* et *as-available*), sans aucune garantie d'aucune sorte.

### 1.2. Artefacts dérivés de MVTec AD distribués dans ce dépôt
Conformément aux sections 2(a)(1) et 3(a)–(b) de la licence **CC BY-NC-SA 4.0**, la reproduction et le partage du matériel et de ses adaptations (*Adapted Material*) sont autorisés **exclusivement à des fins non commerciales**, sous réserve d'attribution, d'indication des transformations appliquées et de partage dans les mêmes conditions (*ShareAlike*).

Par prudence juridique et en pleine conformité avec ces obligations, les ressources suivantes — obtenues par extraction de caractéristiques, alignement statistique ou visualisation à partir d'images MVTec AD — sont distribuées **uniquement à des fins académiques et de recherche non commerciales sous licence CC BY-NC-SA 4.0** :

1. **Banques mémoire PatchCore (18 fichiers `.pt`) :**
   - 3 banques Vanilla (`seed 42`) : `artifacts/{bottle,grid,toothbrush}_memory_bank.pt`
   - 3 banques B1 enrichies photométriquement (`seed 42`) : `artifacts/{bottle,grid,toothbrush}_memory_bank_b1.pt`
   - 12 banques multi-graines (`seeds 123, 456`) : `artifacts/multiseed/seed_{123,456}/{bottle,grid,toothbrush}_memory_bank_{vanilla,b1}.pt`
2. **Statistiques d'alignement B2 (165 fichiers `.pt`) :**
   - 6 fichiers historiques : `artifacts/{bottle,grid,toothbrush}_{b2,b2c}_stats.pt`
   - 159 fichiers opérationnels : `results/b2_b3/{bottle,grid,toothbrush}/{b2_a,b2_b,b2_c}/alignment_stats/*.pt` (9 `source_stats.pt`, 75 `target_b2_*.pt` AdaBN, 75 `target_b2_*.pt` CORAL)
3. **Figures diagnostiques et captures d'écran contenant des images MVTec AD :**
   - Planches de cas visuels Grid : `results/phase_d/grid_visual_cases/panel_01..06.png` et leurs sorties dans `notebooks/19_Grid_Failure_Diagnostic_and_CORAL_Analysis.ipynb`
   - Exemples visuels B3 et B2+B3 : `results/b3/*/figures/examples_*.png`, `results/b2_b3/*/test_evaluation/figures/example_*.png`
   - Captures d'écran de la plateforme web illustrant une inspection réelle MVTec AD sous `docs/platform/screenshots/`

**Modifications effectuées sur les images sources :** redimensionnement `224×224`, normalisation ImageNet, perturbations photométriques synthétiques à la volée (Brightness, Contrast, Gamma, Color Temperature, Directional Shading), extraction de représentations `layer2+layer3` via ResNet18 gelé, sous-échantillonnage coreset et superposition de cartes d'anomalie à des fins d'analyse scientifique.

**Restriction d'usage :** toute utilisation commerciale du dataset MVTec AD ou de ses artefacts dérivés est **strictement interdite** sans autorisation écrite préalable de MVTec Software GmbH. Toute redistribution d'adaptations doit conserver l'attribution ci-dessus et s'effectuer sous licence **CC BY-NC-SA 4.0**.

---

## 2. Poids pré-entraînés ResNet18 (Torchvision)

Les poids `ResNet18_Weights.DEFAULT` (`IMAGENET1K_V1`, `resnet18-f37072fd.pth`) ne sont **pas** inclus dans ce dépôt. Ils sont téléchargés directement par l'utilisateur via `torchvision` selon les conditions de licence de PyTorch / Torchvision (BSD 3-Clause).

---

## 3. Dépendances frontend embarquées

L'interface web embarque localement deux bibliothèques tierces dont les textes de licence originaux sont conservés dans `frontend/assets/` :
- **Chart.js 4.4.7** — licence MIT (`frontend/assets/chart.umd.min.js`).
- **Lucide 0.468.0** — licence ISC (`frontend/assets/lucide.min.js`).

---

## 4. Code, analyses et documentation propres au projet

Le code source original (`src/`, `api/`, `frontend/`, `scripts/`, `tests/`), les tableaux statistiques agrégés, les manifestes SHA-256 et la documentation sont des créations de l'Équipe EQ06 (ENSA Berrechid). Aucune licence commerciale globale n'est ajoutée arbitrairement à ces fichiers ; les composants dérivés de MVTec AD restent soumis aux conditions CC BY-NC-SA 4.0 décrites en Section 1.
