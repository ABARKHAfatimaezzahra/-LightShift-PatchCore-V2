# 16 configurations (seed 42) — 5 conditions neutres

- **Périmètre :** `neutral_conditions`
- **Agrégation :** `macro_equal_category_then_condition (3 catégories)`
- **Source CSV :** `results/b1_finalisation/sixteen_methods/summary_global_16_methods.csv`

| Méthode | Banque | B2 | B3 | FPR (%) | Recall (%) | Precision (%) | F1 (%) | Img AUROC (%) | AP (%) | Pix AUROC (%) | AUPRO (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Vanilla | Vanilla | nan | False | 8.81 | 80.23 | 96.07 | 85.36 | 94.51 | 97.61 | 97.31 | 88.04 |
| Vanilla+B2-A | Vanilla | B2-A | False | 8.81 | 84.33 | 96.30 | 88.82 | 95.42 | 97.90 | 96.97 | 87.56 |
| Vanilla+B2-B | Vanilla | B2-B | False | 54.44 | 97.78 | 83.84 | 89.94 | 90.08 | 96.59 | 96.87 | 88.05 |
| Vanilla+B2-C | Vanilla | B2-C | False | 52.46 | 97.66 | 84.23 | 90.05 | 89.09 | 93.97 | 93.35 | 77.63 |
| Vanilla+B3 | Vanilla | nan | True | 7.14 | 89.59 | 97.02 | 92.83 | 94.51 | 97.61 | 97.31 | 88.04 |
| Vanilla+B2-A+B3 | Vanilla | B2-A | True | 7.14 | 85.50 | 96.88 | 89.98 | 95.42 | 97.90 | 96.97 | 87.56 |
| Vanilla+B2-B+B3 | Vanilla | B2-B | True | 8.33 | 72.05 | 96.77 | 76.32 | 90.08 | 96.59 | 96.87 | 88.05 |
| Vanilla+B2-C+B3 | Vanilla | B2-C | True | 0.00 | 55.61 | 100.00 | 61.44 | 89.09 | 93.97 | 93.35 | 77.63 |
| B1 | B1 | nan | False | 18.25 | 79.65 | 93.09 | 83.30 | 94.99 | 97.84 | 97.32 | 88.14 |
| B1+B2-A | B1 | B2-A | False | 21.03 | 84.33 | 92.43 | 86.81 | 95.72 | 98.16 | 97.00 | 87.75 |
| B1+B2-B | B1 | B2-B | False | 53.33 | 98.89 | 84.29 | 90.70 | 90.79 | 96.66 | 96.89 | 88.01 |
| B1+B2-C | B1 | B2-C | False | 59.21 | 98.25 | 82.37 | 89.35 | 89.72 | 94.35 | 93.33 | 77.50 |
| B1+B3 | B1 | nan | True | 9.92 | 87.25 | 95.94 | 90.74 | 94.99 | 97.84 | 97.32 | 88.14 |
| B1+B2-A+B3 | B1 | B2-A | True | 12.70 | 87.84 | 95.02 | 90.65 | 95.72 | 98.16 | 97.00 | 87.75 |
| B1+B2-B+B3 | B1 | B2-B | True | 5.56 | 68.71 | 97.53 | 74.95 | 90.79 | 96.66 | 96.89 | 88.01 |
| B1+B2-C+B3 | B1 | B2-C | True | 1.67 | 57.84 | 99.48 | 62.78 | 89.72 | 94.35 | 93.33 | 77.50 |
