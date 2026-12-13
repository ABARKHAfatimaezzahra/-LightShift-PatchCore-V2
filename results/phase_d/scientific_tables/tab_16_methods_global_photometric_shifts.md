# 16 configurations (seed 42) — 20 conditions perturbées (périmètre principal)

- **Périmètre :** `photometric_shifts`
- **Agrégation :** `macro_equal_category_then_condition (3 catégories)`
- **Source CSV :** `results/b1_finalisation/sixteen_methods/summary_global_16_methods.csv`

| Méthode | Banque | B2 | B3 | FPR (%) | Recall (%) | Precision (%) | F1 (%) | Img AUROC (%) | AP (%) | Pix AUROC (%) | AUPRO (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Vanilla | Vanilla | nan | False | 47.35 | 87.13 | 85.85 | 84.42 | 92.68 | 96.91 | 96.07 | 84.72 |
| Vanilla+B2-A | Vanilla | B2-A | False | 33.48 | 87.70 | 89.40 | 87.04 | 94.24 | 97.41 | 96.35 | 86.12 |
| Vanilla+B2-B | Vanilla | B2-B | False | 70.06 | 98.72 | 80.08 | 88.14 | 88.99 | 95.91 | 96.43 | 86.77 |
| Vanilla+B2-C | Vanilla | B2-C | False | 66.61 | 97.75 | 80.50 | 88.06 | 88.72 | 93.52 | 93.10 | 76.81 |
| Vanilla+B3 | Vanilla | nan | True | 8.57 | 78.19 | 96.11 | 83.59 | 92.68 | 96.91 | 96.07 | 84.72 |
| Vanilla+B2-A+B3 | Vanilla | B2-A | True | 8.39 | 82.10 | 96.27 | 86.89 | 94.24 | 97.41 | 96.35 | 86.12 |
| Vanilla+B2-B+B3 | Vanilla | B2-B | True | 7.56 | 70.68 | 97.06 | 75.31 | 88.99 | 95.91 | 96.43 | 86.77 |
| Vanilla+B2-C+B3 | Vanilla | B2-C | True | 2.10 | 55.30 | 93.29 | 61.10 | 88.72 | 93.52 | 93.10 | 76.81 |
| B1 | B1 | nan | False | 38.94 | 86.06 | 87.82 | 84.72 | 93.89 | 97.46 | 96.49 | 86.26 |
| B1+B2-A | B1 | B2-A | False | 35.50 | 88.50 | 88.78 | 87.23 | 94.89 | 97.83 | 96.45 | 86.60 |
| B1+B2-B | B1 | B2-B | False | 67.86 | 99.16 | 80.60 | 88.66 | 89.44 | 95.97 | 96.62 | 87.32 |
| B1+B2-C | B1 | B2-C | False | 70.11 | 98.30 | 79.76 | 87.87 | 88.80 | 93.76 | 93.10 | 76.81 |
| B1+B3 | B1 | nan | True | 9.29 | 79.34 | 96.09 | 84.28 | 93.89 | 97.46 | 96.49 | 86.26 |
| B1+B2-A+B3 | B1 | B2-A | True | 9.84 | 83.26 | 95.89 | 87.65 | 94.89 | 97.83 | 96.45 | 86.60 |
| B1+B2-B+B3 | B1 | B2-B | True | 6.39 | 70.18 | 97.44 | 75.50 | 89.44 | 95.97 | 96.62 | 87.32 |
| B1+B2-C+B3 | B1 | B2-C | True | 2.35 | 56.16 | 93.07 | 61.71 | 88.80 | 93.76 | 93.10 | 76.81 |
