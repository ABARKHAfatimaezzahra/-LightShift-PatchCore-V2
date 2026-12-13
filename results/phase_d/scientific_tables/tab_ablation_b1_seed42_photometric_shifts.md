# Ablation B1 à budget égal (seed 42, photometric_shifts, Global Macro)

- **Périmètre :** `photometric_shifts`
- **Agrégation :** `paired_factorial_difference_global_macro`
- **Source CSV :** `results/b1_finalisation/ablations/factorial_ablations.csv`

| Contraste B1 | dFPR (pp) | dRecall (pp) | dF1 (pp) | dAUROC (pp) | dAUPRO (pp) |
| --- | --- | --- | --- | --- | --- |
| B1 - Vanilla | -8.42 | -1.06 | +0.30 | +1.22 | +1.54 |
| B1+B3 - Vanilla+B3 | +0.73 | +1.16 | +0.69 | +1.22 | +1.54 |
| B1+B2-A - Vanilla+B2-A | +2.03 | +0.81 | +0.20 | +0.65 | +0.48 |
| B1+B2-A+B3 - Vanilla+B2-A+B3 | +1.45 | +1.17 | +0.77 | +0.65 | +0.48 |
| B1+B2-B - Vanilla+B2-B | -2.19 | +0.44 | +0.52 | +0.45 | +0.54 |
| B1+B2-B+B3 - Vanilla+B2-B+B3 | -1.17 | -0.50 | +0.19 | +0.45 | +0.54 |
| B1+B2-C - Vanilla+B2-C | +3.50 | +0.56 | -0.18 | +0.08 | -0.00 |
| B1+B2-C+B3 - Vanilla+B2-C+B3 | +0.25 | +0.86 | +0.61 | +0.08 | -0.00 |
