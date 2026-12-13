# Phase D — Bootstrap apparié en grappes d'images sur la moyenne des 3 graines (B = 5 000, Holm-Bonferroni)

- **Périmètre :** `photometric_shifts`
- **Agrégation :** `paired_original_image_clustered_bootstrap_3seeds_B5000`
- **Source CSV :** `results/phase_d/statistical_validation/multiseed_bootstrap_paired_contrasts.csv`

| Contraste | Métrique | Delta 3-graines (pp) | IC95 bas (pp) | IC95 haut (pp) | p_boot | p_Holm |
| --- | --- | --- | --- | --- | --- | --- |
| B1 - Vanilla | fpr | -8.85 | -11.01 | -6.69 | 0.0004 | 0.0040 |
| B1+B3 - Vanilla+B3 | fpr | -0.05 | -0.88 | +0.72 | 0.8994 | 1.0000 |
| B1+B2-A - Vanilla+B2-A | fpr | -0.25 | -2.44 | +2.22 | 0.7898 | 1.0000 |
| B1+B2-A+B3 - Vanilla+B2-A+B3 | fpr | +0.32 | -0.24 | +0.91 | 0.3031 | 1.0000 |
| B1+B2-B+B3 - Vanilla+B2-B+B3 | fpr | -0.85 | -1.92 | +0.15 | 0.0996 | 0.5975 |
| B1+B2-C+B3 - Vanilla+B2-C+B3 | fpr | -0.55 | -1.27 | +0.04 | 0.0792 | 0.5543 |
| B1+B3 - B1 | fpr | -32.32 | -37.24 | -27.47 | 0.0004 | 0.0040 |
| B1+B2-A+B3 - B1+B2-A | fpr | -28.82 | -34.50 | -23.20 | 0.0004 | 0.0040 |
| B1+B2-A+B3 - B1+B3 | fpr | +0.24 | -0.95 | +1.49 | 0.7107 | 1.0000 |
| B1+B3 - Vanilla+B2-A+B3 | fpr | +0.08 | -1.13 | +1.21 | 0.8954 | 1.0000 |
| B1 - Vanilla | recall | -0.79 | -1.27 | -0.33 | 0.0004 | 0.0040 |
| B1+B3 - Vanilla+B3 | recall | +1.47 | +0.67 | +2.26 | 0.0004 | 0.0040 |
| B1+B2-A - Vanilla+B2-A | recall | +0.84 | +0.27 | +1.46 | 0.0016 | 0.0064 |
| B1+B2-A+B3 - Vanilla+B2-A+B3 | recall | +0.47 | -0.24 | +1.17 | 0.1860 | 0.3719 |
| B1+B2-B+B3 - Vanilla+B2-B+B3 | recall | -0.80 | -2.30 | +0.40 | 0.2280 | 0.3719 |
| B1+B2-C+B3 - Vanilla+B2-C+B3 | recall | +0.64 | +0.20 | +1.15 | 0.0020 | 0.0064 |
| B1+B3 - B1 | recall | -7.10 | -9.54 | -5.06 | 0.0004 | 0.0040 |
| B1+B2-A+B3 - B1+B2-A | recall | -6.76 | -9.56 | -4.44 | 0.0004 | 0.0040 |
| B1+B2-A+B3 - B1+B3 | recall | +3.18 | +1.78 | +4.68 | 0.0004 | 0.0040 |
| B1+B3 - Vanilla+B2-A+B3 | recall | -2.71 | -4.25 | -1.23 | 0.0004 | 0.0040 |
| B1 - Vanilla | f1_score | +0.64 | +0.17 | +1.10 | 0.0096 | 0.0672 |
| B1+B3 - Vanilla+B3 | f1_score | +1.16 | +0.49 | +1.85 | 0.0004 | 0.0040 |
| B1+B2-A - Vanilla+B2-A | f1_score | +0.59 | +0.05 | +1.17 | 0.0308 | 0.1540 |
| B1+B2-A+B3 - Vanilla+B2-A+B3 | f1_score | +0.34 | -0.23 | +0.88 | 0.2100 | 0.8398 |
| B1+B2-B+B3 - Vanilla+B2-B+B3 | f1_score | -0.08 | -1.10 | +0.76 | 0.8830 | 1.0000 |
| B1+B2-C+B3 - Vanilla+B2-C+B3 | f1_score | +0.45 | +0.06 | +0.95 | 0.0224 | 0.1344 |
| B1+B3 - B1 | f1_score | -0.02 | -1.85 | +1.52 | 0.9542 | 1.0000 |
| B1+B2-A+B3 - B1+B2-A | f1_score | -0.08 | -2.22 | +1.73 | 0.9194 | 1.0000 |
| B1+B2-A+B3 - B1+B3 | f1_score | +2.65 | +1.52 | +3.91 | 0.0004 | 0.0040 |
| B1+B3 - Vanilla+B2-A+B3 | f1_score | -2.32 | -3.59 | -1.13 | 0.0004 | 0.0040 |
