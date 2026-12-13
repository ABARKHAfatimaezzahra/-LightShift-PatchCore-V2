# Guide de Reproduction Complète depuis un Nouveau Clone — LightShift-PatchCore V2

Généré le `2026-12-12T23:34:56.455286+00:00`.

## 1. Prérequis externes (non versionnés dans Git)
1. **Dataset MVTec AD** (licence CC BY-NC-SA 4.0, non redistribué dans le dépôt) :
   - Télécharger `bottle`, `grid`, `toothbrush` depuis le site officiel MVTec AD et extraire sous :
     - `data/mvtec_ad/bottle/`
     - `data/mvtec_ad/grid/`
     - `data/mvtec_ad/toothbrush/`
2. **Environnement Python et poids ResNet18 ImageNet :**
   ```powershell
   python -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   # Pré-télécharger le poids ResNet18 torchvision dans le cache torch local
   .venv\Scripts\python -c "from torchvision import models; models.resnet18(weights=models.ResNet18_Weights.DEFAULT)"
   ```

## 2. Ressources historiques actuellement locales uniquement (inventaire SHA-256)
| Groupe | Fichiers totaux | Fichiers essentiels (CSV/JSON/stats `.pt`) | Taille essentielle | Checkpoints / `.npz` reconstructibles |
|---|---:|---:|---:|---:|
| `results/b3/` | 403 | 103 | 14.71 MiB | 300 (786.21 MiB) |
| `results/b2_b3/` | 1094 | 419 | 90.88 MiB | 675 (2358.02 MiB) |
| `results/b3_extended/sample_size/sample_size_detailed.csv` | 1 | 1 | 5.30 MiB | 0 (0.00 MiB) |

Total essentiel à stabiliser (hors `.npz` et checkpoints) : **523 fichiers (110.89 MiB)**.
Inventaire SHA-256 complet : `results/phase_d/reproducibility/untracked_historical_inventory.csv`.

## 3. Reconstruction depuis zéro si les dossiers locaux historiques sont absents
```powershell
# Étape 1 : Reconstruire Vanilla+B3 (results/b3/)
python -m src.b3_pipeline
python -m src.b3_evaluation

# Étape 2 : Reconstruire B2+B3 et les 159 statistiques alignment_stats/*.pt (results/b2_b3/)
python -m src.b2_b3_pipeline
python -m src.eight_method_evaluation

# Étape 3 : Reconstruire Phase C (B1 + 16 configurations, seed 42)
python -m src.b1_finalisation_runner --source-stats-mode original_reference --b2-source-threshold-mode shared_b1_source --bootstrap-reps 5000

# Étape 4 : Reconstruire Phase D (3 graines 42/123/456, diagnostic Grid, Bottle, tableaux)
python -m src.phase_d_multiseed
python -m src.phase_d_grid_diagnostic
python -m src.phase_d_bottle_and_repro
python -m src.phase_d_stats_and_ablations
python scripts/generate_scientific_tables.py --phase-d

# Étape 5 : Vérifier l'intégrité et exécuter la suite de tests
python -m pytest tests/ -v
```
