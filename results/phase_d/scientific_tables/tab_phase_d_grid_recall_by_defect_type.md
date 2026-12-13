# Phase D — Diagnostic Grid : Recall (%) par type de défaut (8 méthodes B3, photometric_shifts)

- **Périmètre :** `photometric_shifts (grid, 57 anomalies × 20 conditions)`
- **Agrégation :** `exact_recall_per_defect_type`
- **Source CSV :** `results/phase_d/grid_diagnostics/grid_fn_by_defect_type.csv`

| Méthode B3 | bent | broken | glue | metal_contamination | thread |
| --- | --- | --- | --- | --- | --- |
| Vanilla+B3 | 46.25 | 62.08 | 16.36 | 62.73 | 49.55 |
| Vanilla+B2-A+B3 | 56.67 | 67.50 | 19.55 | 67.73 | 55.45 |
| Vanilla+B2-B+B3 | 12.92 | 18.75 | 0.91 | 48.64 | 27.27 |
| Vanilla+B2-C+B3 | 0.00 | 7.92 | 10.45 | 1.82 | 1.82 |
| B1+B3 | 45.42 | 62.92 | 17.73 | 61.82 | 55.00 |
| B1+B2-A+B3 | 59.17 | 72.50 | 24.55 | 70.91 | 58.64 |
| B1+B2-B+B3 | 15.00 | 17.92 | 4.09 | 49.09 | 27.73 |
| B1+B2-C+B3 | 0.00 | 8.33 | 10.00 | 1.82 | 2.27 |
