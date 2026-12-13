# Phase D — Ablations diagnostiques exploratoires CORAL sur Grid (B1, moy. 3 conditions)

- **Périmètre :** `exploratory_3_conditions: brightness_1, brightness_0p5, directional_shading_0p8`
- **Agrégation :** `mean_over_3_diagnostic_conditions (exploratory only)`
- **Source CSV :** `results/phase_d/grid_diagnostics/coral_diagnostic_ablation_results.csv`

| Variante diagnostique (exploratoire) | Couches | Seuil B3 | FPR (%) | Recall (%) | F1 (%) | AUROC (%) | AUPRO (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none_baseline | none | 1.841 | 3.17 | 57.31 | 71.14 | 89.84 | 77.82 |
| adabn_b2_a | layer2+layer3 | 1.930 | 4.76 | 58.48 | 71.69 | 89.11 | 77.33 |
| instancenorm_b2_b | layer2+layer3 | 2.566 | 0.00 | 23.98 | 38.65 | 74.71 | 79.08 |
| coral_ridge_1e-4_l2l3 | layer2+layer3 | 3.035 | 4.76 | 5.85 | 10.81 | 71.48 | 52.78 |
| coral_ridge_1e-3_l2l3_historical | layer2+layer3 | 3.025 | 4.76 | 5.85 | 10.81 | 71.60 | 52.90 |
| coral_ridge_1e-2_l2l3 | layer2+layer3 | 2.954 | 4.76 | 7.60 | 13.64 | 72.29 | 53.98 |
| coral_ridge_1e-1_l2l3 | layer2+layer3 | 2.606 | 4.76 | 15.79 | 25.82 | 75.30 | 59.53 |
| coral_ridge_1p0_l2l3 | layer2+layer3 | 2.005 | 9.52 | 47.37 | 62.07 | 85.27 | 74.26 |
| coral_ridge_1e-3_layer2_only | layer2 | 2.029 | 7.94 | 56.14 | 70.30 | 87.00 | 77.50 |
| coral_ridge_1e-3_layer3_only | layer3 | 2.859 | 3.17 | 5.26 | 9.86 | 69.87 | 56.51 |
| coral_ridge_1e-1_layer2_only | layer2 | 1.956 | 7.94 | 59.65 | 72.72 | 88.30 | 78.37 |
| coral_ridge_1e-1_layer3_only | layer3 | 2.444 | 4.76 | 18.13 | 28.98 | 75.63 | 64.39 |
