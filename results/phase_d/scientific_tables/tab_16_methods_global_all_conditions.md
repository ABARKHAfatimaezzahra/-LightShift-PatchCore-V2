# 16 configurations (seed 42) — 25 conditions complètes

- **Périmètre :** `all_conditions`
- **Agrégation :** `macro_equal_category_then_condition (3 catégories)`
- **Source CSV :** `results/b1_finalisation/sixteen_methods/summary_global_16_methods.csv`

| Méthode | Banque | B2 | B3 | FPR (%) | Recall (%) | Precision (%) | F1 (%) | Img AUROC (%) | AP (%) | Pix AUROC (%) | AUPRO (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Vanilla | Vanilla | nan | False | 39.64 | 85.75 | 87.89 | 84.61 | 93.04 | 97.05 | 96.32 | 85.39 |
| Vanilla+B2-A | Vanilla | B2-A | False | 28.54 | 87.02 | 90.78 | 87.39 | 94.48 | 97.51 | 96.48 | 86.41 |
| Vanilla+B2-B | Vanilla | B2-B | False | 66.93 | 98.53 | 80.84 | 88.50 | 89.20 | 96.05 | 96.52 | 87.03 |
| Vanilla+B2-C | Vanilla | B2-C | False | 63.78 | 97.73 | 81.25 | 88.45 | 88.79 | 93.61 | 93.15 | 76.98 |
| Vanilla+B3 | Vanilla | nan | True | 8.28 | 80.47 | 96.29 | 85.43 | 93.04 | 97.05 | 96.32 | 85.39 |
| Vanilla+B2-A+B3 | Vanilla | B2-A | True | 8.14 | 82.78 | 96.39 | 87.51 | 94.48 | 97.51 | 96.48 | 86.41 |
| Vanilla+B2-B+B3 | Vanilla | B2-B | True | 7.71 | 70.95 | 97.00 | 75.51 | 89.20 | 96.05 | 96.52 | 87.03 |
| Vanilla+B2-C+B3 | Vanilla | B2-C | True | 1.68 | 55.36 | 94.63 | 61.17 | 88.79 | 93.61 | 93.15 | 76.98 |
| B1 | B1 | nan | False | 34.80 | 84.78 | 88.87 | 84.43 | 94.11 | 97.54 | 96.66 | 86.64 |
| B1+B2-A | B1 | B2-A | False | 32.61 | 87.67 | 89.51 | 87.15 | 95.06 | 97.89 | 96.56 | 86.83 |
| B1+B2-B | B1 | B2-B | False | 64.96 | 99.11 | 81.33 | 89.07 | 89.71 | 96.10 | 96.68 | 87.46 |
| B1+B2-C | B1 | B2-C | False | 67.93 | 98.29 | 80.28 | 88.17 | 88.99 | 93.88 | 93.15 | 76.95 |
| B1+B3 | B1 | nan | True | 9.42 | 80.92 | 96.06 | 85.57 | 94.11 | 97.54 | 96.66 | 86.64 |
| B1+B2-A+B3 | B1 | B2-A | True | 10.41 | 84.18 | 95.72 | 88.25 | 95.06 | 97.89 | 96.56 | 86.83 |
| B1+B2-B+B3 | B1 | B2-B | True | 6.22 | 69.89 | 97.46 | 75.39 | 89.71 | 96.10 | 96.68 | 87.46 |
| B1+B2-C+B3 | B1 | B2-C | True | 2.22 | 56.49 | 94.35 | 61.92 | 88.99 | 93.88 | 93.15 | 76.95 |
