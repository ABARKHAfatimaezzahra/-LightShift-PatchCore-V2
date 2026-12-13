# Phase D — Stabilité inter-graines des ablations B1 (photometric_shifts, Global Macro)

- **Périmètre :** `photometric_shifts`
- **Agrégation :** `paired_per_seed_difference_K3`
- **Source CSV :** `results/phase_d/ablations/multiseed_factorial_ablations.csv`

| Contraste B1 | Métrique | s42 (pp) | s123 (pp) | s456 (pp) | Moy (pp) | SD (pp) | Stabilité |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 - Vanilla | fpr | -8.42 | -4.50 | -13.63 | -8.85 | 4.58 | stable_negative |
| B1 - Vanilla | recall | -1.06 | +1.75 | -3.04 | -0.79 | 2.41 | contradictory_sign_flip |
| B1 - Vanilla | f1_score | +0.30 | +1.99 | -0.35 | +0.64 | 1.21 | contradictory_sign_flip |
| B1 - Vanilla | image_auroc | +1.22 | +0.76 | +1.15 | +1.04 | 0.24 | stable_positive |
| B1+B2-A - Vanilla+B2-A | fpr | +2.03 | +1.27 | -4.04 | -0.25 | 3.31 | contradictory_sign_flip |
| B1+B2-A - Vanilla+B2-A | recall | +0.81 | +4.15 | -2.43 | +0.84 | 3.29 | contradictory_sign_flip |
| B1+B2-A - Vanilla+B2-A | f1_score | +0.20 | +2.66 | -1.10 | +0.59 | 1.91 | contradictory_sign_flip |
| B1+B2-A - Vanilla+B2-A | image_auroc | +0.65 | +0.32 | +0.87 | +0.61 | 0.28 | stable_positive |
| B1+B2-B - Vanilla+B2-B | fpr | -2.19 | +0.06 | -3.03 | -1.72 | 1.59 | seed_sensitive_weak |
| B1+B2-B - Vanilla+B2-B | recall | +0.44 | -0.28 | -0.17 | -0.00 | 0.39 | contradictory_sign_flip |
| B1+B2-B - Vanilla+B2-B | f1_score | +0.52 | -0.23 | +0.32 | +0.20 | 0.39 | seed_sensitive_weak |
| B1+B2-B - Vanilla+B2-B | image_auroc | +0.45 | -0.36 | -0.44 | -0.12 | 0.49 | contradictory_sign_flip |
| B1+B2-C - Vanilla+B2-C | fpr | +3.50 | +4.16 | -1.45 | +2.07 | 3.07 | contradictory_sign_flip |
| B1+B2-C - Vanilla+B2-C | recall | +0.56 | +0.67 | -0.50 | +0.24 | 0.64 | contradictory_sign_flip |
| B1+B2-C - Vanilla+B2-C | f1_score | -0.18 | -0.23 | -0.06 | -0.16 | 0.09 | near_zero_inconclusive |
| B1+B2-C - Vanilla+B2-C | image_auroc | +0.08 | -0.09 | +0.49 | +0.16 | 0.30 | seed_sensitive_weak |
| B1+B3 - Vanilla+B3 | fpr | +0.73 | +0.19 | -1.06 | -0.05 | 0.92 | contradictory_sign_flip |
| B1+B3 - Vanilla+B3 | recall | +1.16 | +2.45 | +0.80 | +1.47 | 0.87 | stable_positive |
| B1+B3 - Vanilla+B3 | f1_score | +0.69 | +1.99 | +0.81 | +1.16 | 0.71 | stable_positive |
| B1+B3 - Vanilla+B3 | image_auroc | +1.22 | +0.76 | +1.15 | +1.04 | 0.24 | stable_positive |
| B1+B2-A+B3 - Vanilla+B2-A+B3 | fpr | +1.45 | +0.21 | -0.71 | +0.32 | 1.08 | contradictory_sign_flip |
| B1+B2-A+B3 - Vanilla+B2-A+B3 | recall | +1.17 | +0.91 | -0.66 | +0.47 | 0.99 | contradictory_sign_flip |
| B1+B2-A+B3 - Vanilla+B2-A+B3 | f1_score | +0.77 | +0.70 | -0.45 | +0.34 | 0.68 | contradictory_sign_flip |
| B1+B2-A+B3 - Vanilla+B2-A+B3 | image_auroc | +0.65 | +0.32 | +0.87 | +0.61 | 0.28 | stable_positive |
| B1+B2-B+B3 - Vanilla+B2-B+B3 | fpr | -1.17 | +0.61 | -2.00 | -0.85 | 1.33 | contradictory_sign_flip |
| B1+B2-B+B3 - Vanilla+B2-B+B3 | recall | -0.50 | -0.13 | -1.76 | -0.80 | 0.85 | seed_sensitive_weak |
| B1+B2-B+B3 - Vanilla+B2-B+B3 | f1_score | +0.19 | -0.20 | -0.24 | -0.08 | 0.24 | near_zero_inconclusive |
| B1+B2-B+B3 - Vanilla+B2-B+B3 | image_auroc | +0.45 | -0.36 | -0.44 | -0.12 | 0.49 | contradictory_sign_flip |
| B1+B2-C+B3 - Vanilla+B2-C+B3 | fpr | +0.25 | -0.41 | -1.48 | -0.55 | 0.87 | contradictory_sign_flip |
| B1+B2-C+B3 - Vanilla+B2-C+B3 | recall | +0.86 | +0.30 | +0.77 | +0.64 | 0.30 | stable_positive |
| B1+B2-C+B3 - Vanilla+B2-C+B3 | f1_score | +0.61 | +0.21 | +0.54 | +0.45 | 0.22 | seed_sensitive_weak |
| B1+B2-C+B3 - Vanilla+B2-C+B3 | image_auroc | +0.08 | -0.09 | +0.49 | +0.16 | 0.30 | seed_sensitive_weak |
