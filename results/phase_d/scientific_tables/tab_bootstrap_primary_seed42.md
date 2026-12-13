# Bootstrap apparié (seed 42, B = 5 000, Holm-Bonferroni)

- **Périmètre :** `photometric_shifts`
- **Agrégation :** `paired_clustered_stratified_bootstrap_B5000_fixed_thresholds`
- **Source CSV :** `results/b1_finalisation/statistical_validation/bootstrap_paired_contrasts.csv`

| Contraste | Métrique | Delta (pp) | IC95 bas (pp) | IC95 haut (pp) | p_boot | p_Holm |
| --- | --- | --- | --- | --- | --- | --- |
| B1 - Vanilla | fpr | -8.42 | -11.11 | -5.72 | 0.0004 | 0.0032 |
| B1+B3 - Vanilla+B3 | fpr | +0.73 | -1.55 | +2.92 | 0.5103 | 1.0000 |
| B1+B2-A - Vanilla+B2-A | fpr | +2.03 | -1.09 | +5.69 | 0.2336 | 0.9342 |
| B1+B2-A+B3 - Vanilla+B2-A+B3 | fpr | +1.45 | -0.04 | +3.31 | 0.0600 | 0.2999 |
| B1+B3 - B1 | fpr | -29.64 | -34.29 | -24.83 | 0.0004 | 0.0032 |
| B1+B2-A+B3 - B1+B2-A | fpr | -25.67 | -31.29 | -20.08 | 0.0004 | 0.0032 |
| B1+B2-A+B3 - B1+B3 | fpr | +0.54 | -0.64 | +1.83 | 0.4011 | 1.0000 |
| B1+B3 - Vanilla+B2-A+B3 | fpr | +0.90 | -0.93 | +2.86 | 0.3463 | 1.0000 |
| B1 - Vanilla | recall | -1.06 | -1.82 | -0.35 | 0.0036 | 0.0128 |
| B1+B3 - Vanilla+B3 | recall | +1.16 | +0.11 | +2.18 | 0.0328 | 0.0328 |
| B1+B2-A - Vanilla+B2-A | recall | +0.81 | +0.14 | +1.53 | 0.0152 | 0.0304 |
| B1+B2-A+B3 - Vanilla+B2-A+B3 | recall | +1.17 | +0.37 | +1.96 | 0.0032 | 0.0128 |
| B1+B3 - B1 | recall | -6.72 | -9.13 | -4.63 | 0.0004 | 0.0032 |
| B1+B2-A+B3 - B1+B2-A | recall | -5.24 | -7.82 | -3.06 | 0.0004 | 0.0032 |
| B1+B2-A+B3 - B1+B3 | recall | +3.92 | +2.43 | +5.51 | 0.0004 | 0.0032 |
| B1+B3 - Vanilla+B2-A+B3 | recall | -2.75 | -4.45 | -1.12 | 0.0008 | 0.0040 |
| B1 - Vanilla | f1_score | +0.30 | -0.47 | +0.96 | 0.4111 | 1.0000 |
| B1+B3 - Vanilla+B3 | f1_score | +0.69 | -0.20 | +1.59 | 0.1228 | 0.6139 |
| B1+B2-A - Vanilla+B2-A | f1_score | +0.20 | -0.52 | +0.93 | 0.5783 | 1.0000 |
| B1+B2-A+B3 - Vanilla+B2-A+B3 | f1_score | +0.77 | +0.10 | +1.46 | 0.0268 | 0.1608 |
| B1+B3 - B1 | f1_score | -0.44 | -2.26 | +1.05 | 0.5939 | 1.0000 |
| B1+B2-A+B3 - B1+B2-A | f1_score | +0.42 | -1.50 | +2.09 | 0.6795 | 1.0000 |
| B1+B2-A+B3 - B1+B3 | f1_score | +3.38 | +2.18 | +4.74 | 0.0004 | 0.0032 |
| B1+B3 - Vanilla+B2-A+B3 | f1_score | -2.61 | -4.03 | -1.30 | 0.0004 | 0.0032 |
