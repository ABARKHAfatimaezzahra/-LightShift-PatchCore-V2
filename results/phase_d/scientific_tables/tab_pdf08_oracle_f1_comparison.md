# Reconstruction Tableau 8 PDF — F1 initial, F1 oracle et gain (exports globaux historiques)

- **Périmètre :** `historical_pre_b3_global_comparison`
- **Agrégation :** `as_recorded_in_oracle_comparison_csv`
- **Source CSV :** `results/global_comparison/oracle_comparison.csv`

| transformation | factor | oracle_threshold | initial_f1 | oracle_f1 | f1_gain | category | method | f1_score | image_auroc | neutral |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Brightness | 0.5000 | 1.8518 | 0.8630 | 1.0000 | 0.1370 | bottle | Baseline | 0.8630 | 1.0000 | False |
| Brightness | 0.7000 | 1.7958 | 0.8750 | 1.0000 | 0.1250 | bottle | Baseline | 0.8750 | 1.0000 | False |
| Brightness | 1.0000 | 1.7570 | 0.9921 | 1.0000 | 0.0079 | bottle | Baseline | 0.9921 | 1.0000 | True |
| Brightness | 1.3000 | 1.7276 | 0.9403 | 1.0000 | 0.0597 | bottle | Baseline | 0.9403 | 1.0000 | False |
| Brightness | 1.5000 | 1.7613 | 0.9265 | 1.0000 | 0.0735 | bottle | Baseline | 0.9265 | 1.0000 | False |
| Contrast | 0.5000 | 1.8479 | 0.8936 | 1.0000 | 0.1064 | bottle | Baseline | 0.8936 | 1.0000 | False |
| Contrast | 0.7000 | 1.8529 | 0.9767 | 1.0000 | 0.0233 | bottle | Baseline | 0.9767 | 1.0000 | False |
| Contrast | 1.0000 | 1.7570 | 0.9921 | 1.0000 | 0.0079 | bottle | Baseline | 0.9921 | 1.0000 | True |
| Contrast | 1.3000 | 1.8517 | 0.9545 | 1.0000 | 0.0455 | bottle | Baseline | 0.9545 | 1.0000 | False |
| Contrast | 1.5000 | 1.9397 | 0.8630 | 0.9921 | 0.1291 | bottle | Baseline | 0.8630 | 0.9984 | False |
| Gamma | 0.5000 | 1.8986 | 0.9403 | 1.0000 | 0.0597 | bottle | Baseline | 0.9403 | 1.0000 | False |
| Gamma | 0.7000 | 1.7939 | 0.9618 | 1.0000 | 0.0382 | bottle | Baseline | 0.9618 | 1.0000 | False |
| Gamma | 1.0000 | 1.7570 | 0.9921 | 1.0000 | 0.0079 | bottle | Baseline | 0.9921 | 1.0000 | True |
| Gamma | 1.5000 | 1.8029 | 0.9692 | 1.0000 | 0.0308 | bottle | Baseline | 0.9692 | 1.0000 | False |
| Gamma | 2.0000 | 1.9477 | 0.8630 | 1.0000 | 0.1370 | bottle | Baseline | 0.8630 | 1.0000 | False |
| Color Temperature | -0.3000 | 1.9292 | 0.8811 | 1.0000 | 0.1189 | bottle | Baseline | 0.8811 | 1.0000 | False |
| Color Temperature | -0.1500 | 1.8296 | 0.9692 | 1.0000 | 0.0308 | bottle | Baseline | 0.9692 | 1.0000 | False |
| Color Temperature | 0.0000 | 1.7570 | 0.9921 | 1.0000 | 0.0079 | bottle | Baseline | 0.9921 | 1.0000 | True |
| Color Temperature | 0.1500 | 1.7612 | 0.9618 | 1.0000 | 0.0382 | bottle | Baseline | 0.9618 | 1.0000 | False |
| Color Temperature | 0.3000 | 1.7864 | 0.8630 | 1.0000 | 0.1370 | bottle | Baseline | 0.8630 | 1.0000 | False |
| Directional Shading | 0.0000 | 1.7570 | 0.9921 | 1.0000 | 0.0079 | bottle | Baseline | 0.9921 | 1.0000 | True |
| Directional Shading | 0.2000 | 1.7463 | 0.8630 | 1.0000 | 0.1370 | bottle | Baseline | 0.8630 | 1.0000 | False |
| Directional Shading | 0.4000 | 2.6792 | 0.8630 | 0.9322 | 0.0692 | bottle | Baseline | 0.8630 | 0.9333 | False |
| Directional Shading | 0.6000 | 2.7550 | 0.8630 | 0.9244 | 0.0614 | bottle | Baseline | 0.8630 | 0.9317 | False |
| Directional Shading | 0.8000 | 3.0819 | 0.8630 | 0.8872 | 0.0242 | bottle | Baseline | 0.8630 | 0.8810 | False |
| Brightness | 0.5000 | 1.8503 | 0.9403 | 1.0000 | 0.0597 | bottle | B2-A | 0.9403 | 1.0000 | False |
| Brightness | 0.7000 | 1.8151 | 0.9692 | 1.0000 | 0.0308 | bottle | B2-A | 0.9692 | 1.0000 | False |
| Brightness | 1.0000 | 1.7566 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-A | 0.9921 | 1.0000 | True |
| Brightness | 1.3000 | 1.7305 | 0.9618 | 1.0000 | 0.0382 | bottle | B2-A | 0.9618 | 1.0000 | False |
| Brightness | 1.5000 | 1.7638 | 0.9403 | 1.0000 | 0.0597 | bottle | B2-A | 0.9403 | 1.0000 | False |
| Contrast | 0.5000 | 1.7769 | 0.9692 | 1.0000 | 0.0308 | bottle | B2-A | 0.9692 | 1.0000 | False |
| Contrast | 0.7000 | 1.8085 | 0.9767 | 1.0000 | 0.0233 | bottle | B2-A | 0.9767 | 1.0000 | False |
| Contrast | 1.0000 | 1.7566 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-A | 0.9921 | 1.0000 | True |
| Contrast | 1.3000 | 1.8141 | 0.9692 | 1.0000 | 0.0308 | bottle | B2-A | 0.9692 | 1.0000 | False |
| Contrast | 1.5000 | 1.8703 | 0.9474 | 0.9921 | 0.0448 | bottle | B2-A | 0.9474 | 0.9992 | False |
| Gamma | 0.5000 | 1.7960 | 0.9767 | 1.0000 | 0.0233 | bottle | B2-A | 0.9767 | 1.0000 | False |
| Gamma | 0.7000 | 1.7667 | 0.9844 | 1.0000 | 0.0156 | bottle | B2-A | 0.9844 | 1.0000 | False |
| Gamma | 1.0000 | 1.7566 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-A | 0.9921 | 1.0000 | True |
| Gamma | 1.5000 | 1.7723 | 0.9767 | 1.0000 | 0.0233 | bottle | B2-A | 0.9767 | 1.0000 | False |
| Gamma | 2.0000 | 1.8455 | 0.9618 | 1.0000 | 0.0382 | bottle | B2-A | 0.9618 | 1.0000 | False |
| Color Temperature | -0.3000 | 1.9387 | 0.9403 | 1.0000 | 0.0597 | bottle | B2-A | 0.9403 | 1.0000 | False |
| Color Temperature | -0.1500 | 1.7981 | 0.9767 | 1.0000 | 0.0233 | bottle | B2-A | 0.9767 | 1.0000 | False |
| Color Temperature | 0.0000 | 1.7566 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-A | 0.9921 | 1.0000 | True |
| Color Temperature | 0.1500 | 1.8088 | 0.9618 | 1.0000 | 0.0382 | bottle | B2-A | 0.9618 | 1.0000 | False |
| Color Temperature | 0.3000 | 1.8389 | 0.9333 | 1.0000 | 0.0667 | bottle | B2-A | 0.9333 | 1.0000 | False |
| Directional Shading | 0.0000 | 1.7566 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-A | 0.9921 | 1.0000 | True |
| Directional Shading | 0.2000 | 1.7476 | 0.9618 | 1.0000 | 0.0382 | bottle | B2-A | 0.9618 | 1.0000 | False |
| Directional Shading | 0.4000 | 2.0056 | 0.8630 | 0.9920 | 0.1290 | bottle | B2-A | 0.8630 | 0.9865 | False |
| Directional Shading | 0.6000 | 2.0629 | 0.8630 | 0.9839 | 0.1209 | bottle | B2-A | 0.8630 | 0.9857 | False |
| Directional Shading | 0.8000 | 2.2350 | 0.8630 | 0.9839 | 0.1209 | bottle | B2-A | 0.8630 | 0.9817 | False |
| Brightness | 0.5000 | 1.7128 | 0.9474 | 1.0000 | 0.0526 | bottle | B2-B | 0.9474 | 1.0000 | False |
| Brightness | 0.7000 | 1.6894 | 0.9844 | 1.0000 | 0.0156 | bottle | B2-B | 0.9844 | 1.0000 | False |
| Brightness | 1.0000 | 1.6285 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-B | 0.9921 | 1.0000 | True |
| Brightness | 1.3000 | 1.5930 | 0.9767 | 1.0000 | 0.0233 | bottle | B2-B | 0.9767 | 1.0000 | False |
| Brightness | 1.5000 | 1.6189 | 0.9545 | 1.0000 | 0.0455 | bottle | B2-B | 0.9545 | 1.0000 | False |
| Contrast | 0.5000 | 1.6925 | 0.9692 | 1.0000 | 0.0308 | bottle | B2-B | 0.9692 | 1.0000 | False |
| Contrast | 0.7000 | 1.7070 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-B | 0.9921 | 1.0000 | False |
| Contrast | 1.0000 | 1.6285 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-B | 0.9921 | 1.0000 | True |
| Contrast | 1.3000 | 1.6822 | 0.9767 | 1.0000 | 0.0233 | bottle | B2-B | 0.9767 | 1.0000 | False |
| Contrast | 1.5000 | 1.7497 | 0.9545 | 0.9921 | 0.0376 | bottle | B2-B | 0.9545 | 0.9968 | False |
| Gamma | 0.5000 | 1.6780 | 0.9844 | 1.0000 | 0.0156 | bottle | B2-B | 0.9844 | 1.0000 | False |
| Gamma | 0.7000 | 1.6425 | 0.9844 | 1.0000 | 0.0156 | bottle | B2-B | 0.9844 | 1.0000 | False |
| Gamma | 1.0000 | 1.6285 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-B | 0.9921 | 1.0000 | True |
| Gamma | 1.5000 | 1.6750 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-B | 0.9921 | 1.0000 | False |
| Gamma | 2.0000 | 1.7035 | 0.9767 | 1.0000 | 0.0233 | bottle | B2-B | 0.9767 | 1.0000 | False |
| Color Temperature | -0.3000 | 1.7726 | 0.9474 | 1.0000 | 0.0526 | bottle | B2-B | 0.9474 | 1.0000 | False |
| Color Temperature | -0.1500 | 1.7026 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-B | 0.9921 | 1.0000 | False |
| Color Temperature | 0.0000 | 1.6285 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-B | 0.9921 | 1.0000 | True |
| Color Temperature | 0.1500 | 1.6523 | 0.9767 | 1.0000 | 0.0233 | bottle | B2-B | 0.9767 | 1.0000 | False |
| Color Temperature | 0.3000 | 1.6839 | 0.9618 | 1.0000 | 0.0382 | bottle | B2-B | 0.9618 | 1.0000 | False |
| Directional Shading | 0.0000 | 1.6285 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-B | 0.9921 | 1.0000 | True |
| Directional Shading | 0.2000 | 1.6039 | 0.9403 | 1.0000 | 0.0597 | bottle | B2-B | 0.9403 | 1.0000 | False |
| Directional Shading | 0.4000 | 1.8701 | 0.8630 | 0.9760 | 0.1130 | bottle | B2-B | 0.8630 | 0.9873 | False |
| Directional Shading | 0.6000 | 2.0682 | 0.8630 | 0.9756 | 0.1126 | bottle | B2-B | 0.8630 | 0.9841 | False |
| Directional Shading | 0.8000 | 2.2326 | 0.8630 | 0.9587 | 0.0957 | bottle | B2-B | 0.8630 | 0.9587 | False |
| Brightness | 0.5000 | 2.2665 | 0.8873 | 1.0000 | 0.1127 | bottle | B2-C | 0.8873 | 1.0000 | False |
| Brightness | 0.7000 | 2.2234 | 0.9474 | 1.0000 | 0.0526 | bottle | B2-C | 0.9474 | 1.0000 | False |
| Brightness | 1.0000 | 1.7829 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-C | 0.9921 | 1.0000 | True |
| Brightness | 1.3000 | 1.7641 | 0.9403 | 1.0000 | 0.0597 | bottle | B2-C | 0.9403 | 1.0000 | False |
| Brightness | 1.5000 | 1.8110 | 0.9197 | 1.0000 | 0.0803 | bottle | B2-C | 0.9197 | 1.0000 | False |
| Contrast | 0.5000 | 2.0294 | 0.9130 | 1.0000 | 0.0870 | bottle | B2-C | 0.9130 | 1.0000 | False |
| Contrast | 0.7000 | 1.9010 | 0.9545 | 1.0000 | 0.0455 | bottle | B2-C | 0.9545 | 1.0000 | False |
| Contrast | 1.0000 | 1.7829 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-C | 0.9921 | 1.0000 | True |
| Contrast | 1.3000 | 1.8603 | 0.9474 | 1.0000 | 0.0526 | bottle | B2-C | 0.9474 | 1.0000 | False |
| Contrast | 1.5000 | 1.9602 | 0.9333 | 0.9921 | 0.0588 | bottle | B2-C | 0.9333 | 0.9992 | False |
| Gamma | 0.5000 | 1.8911 | 0.9474 | 1.0000 | 0.0526 | bottle | B2-C | 0.9474 | 1.0000 | False |
| Gamma | 0.7000 | 1.8153 | 0.9618 | 1.0000 | 0.0382 | bottle | B2-C | 0.9618 | 1.0000 | False |
| Gamma | 1.0000 | 1.7829 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-C | 0.9921 | 1.0000 | True |
| Gamma | 1.5000 | 1.8404 | 0.9545 | 1.0000 | 0.0455 | bottle | B2-C | 0.9545 | 1.0000 | False |
| Gamma | 2.0000 | 1.8883 | 0.9403 | 0.9921 | 0.0518 | bottle | B2-C | 0.9403 | 0.9984 | False |
| Color Temperature | -0.3000 | 2.1180 | 0.9130 | 1.0000 | 0.0870 | bottle | B2-C | 0.9130 | 1.0000 | False |
| Color Temperature | -0.1500 | 1.9358 | 0.9474 | 1.0000 | 0.0526 | bottle | B2-C | 0.9474 | 1.0000 | False |
| Color Temperature | 0.0000 | 1.7829 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-C | 0.9921 | 1.0000 | True |
| Color Temperature | 0.1500 | 1.8912 | 0.9403 | 1.0000 | 0.0597 | bottle | B2-C | 0.9403 | 1.0000 | False |
| Color Temperature | 0.3000 | 2.0930 | 0.9130 | 1.0000 | 0.0870 | bottle | B2-C | 0.9130 | 1.0000 | False |
| Directional Shading | 0.0000 | 1.7829 | 0.9921 | 1.0000 | 0.0079 | bottle | B2-C | 0.9921 | 1.0000 | True |
| Directional Shading | 0.2000 | 1.8730 | 0.9474 | 1.0000 | 0.0526 | bottle | B2-C | 0.9474 | 1.0000 | False |
| Directional Shading | 0.4000 | 1.9072 | 0.9403 | 1.0000 | 0.0597 | bottle | B2-C | 0.9403 | 1.0000 | False |
| Directional Shading | 0.6000 | 1.9371 | 0.8630 | 1.0000 | 0.1370 | bottle | B2-C | 0.8630 | 1.0000 | False |
| Directional Shading | 0.8000 | 2.0247 | 0.8630 | 1.0000 | 0.1370 | bottle | B2-C | 0.8630 | 1.0000 | False |
| Brightness | 0.5000 | 1.5647 | 0.6353 | 0.8696 | 0.2343 | grid | Baseline | 0.6353 | 0.8304 | False |
| Brightness | 0.7000 | 1.5308 | 0.6353 | 0.8947 | 0.2594 | grid | Baseline | 0.6353 | 0.8688 | False |
| Brightness | 1.0000 | 1.4230 | 0.6353 | 0.9180 | 0.2827 | grid | Baseline | 0.6353 | 0.9215 | True |
| Brightness | 1.3000 | 1.5959 | 0.7959 | 0.9322 | 0.1363 | grid | Baseline | 0.7959 | 0.8814 | False |
| Brightness | 1.5000 | 1.6975 | 0.8696 | 0.9000 | 0.0304 | grid | Baseline | 0.8696 | 0.8229 | False |
| Contrast | 0.5000 | 1.4688 | 0.6512 | 0.8943 | 0.2431 | grid | Baseline | 0.6512 | 0.8580 | False |
| Contrast | 0.7000 | 1.4644 | 0.6190 | 0.9153 | 0.2962 | grid | Baseline | 0.6190 | 0.8964 | False |
| Contrast | 1.0000 | 1.4230 | 0.6353 | 0.9180 | 0.2827 | grid | Baseline | 0.6353 | 0.9215 | True |
| Contrast | 1.3000 | 1.6271 | 0.7391 | 0.9286 | 0.1894 | grid | Baseline | 0.7391 | 0.9298 | False |
| Contrast | 1.5000 | 1.5662 | 0.8762 | 0.9032 | 0.0270 | grid | Baseline | 0.8762 | 0.9064 | False |
| Gamma | 0.5000 | 1.5447 | 0.6818 | 0.9138 | 0.2320 | grid | Baseline | 0.6818 | 0.9114 | False |
| Gamma | 0.7000 | 1.4224 | 0.6190 | 0.9180 | 0.2990 | grid | Baseline | 0.6190 | 0.9240 | False |
| Gamma | 1.0000 | 1.4230 | 0.6353 | 0.9180 | 0.2827 | grid | Baseline | 0.6353 | 0.9215 | True |
| Gamma | 1.5000 | 1.5976 | 0.6818 | 0.9298 | 0.2480 | grid | Baseline | 0.6818 | 0.9048 | False |
| Gamma | 2.0000 | 1.6587 | 0.7368 | 0.8929 | 0.1560 | grid | Baseline | 0.7368 | 0.8563 | False |
| Color Temperature | -0.3000 | 1.7480 | 0.8269 | 0.8889 | 0.0620 | grid | Baseline | 0.8269 | 0.8312 | False |
| Color Temperature | -0.1500 | 1.6104 | 0.7527 | 0.9167 | 0.1640 | grid | Baseline | 0.7527 | 0.8964 | False |
| Color Temperature | 0.0000 | 1.4230 | 0.6353 | 0.9180 | 0.2827 | grid | Baseline | 0.6353 | 0.9215 | True |
| Color Temperature | 0.1500 | 1.7399 | 0.8571 | 0.9027 | 0.0455 | grid | Baseline | 0.8571 | 0.8872 | False |
| Color Temperature | 0.3000 | 1.8411 | 0.8871 | 0.9016 | 0.0145 | grid | Baseline | 0.8871 | 0.8129 | False |
| Directional Shading | 0.0000 | 1.4230 | 0.6353 | 0.9180 | 0.2827 | grid | Baseline | 0.6353 | 0.9215 | True |
| Directional Shading | 0.2000 | 1.5447 | 0.6512 | 0.9217 | 0.2706 | grid | Baseline | 0.6512 | 0.9173 | False |
| Directional Shading | 0.4000 | 1.5711 | 0.7234 | 0.8943 | 0.1709 | grid | Baseline | 0.7234 | 0.8388 | False |
| Directional Shading | 0.6000 | 1.7412 | 0.8113 | 0.9076 | 0.0962 | grid | Baseline | 0.8113 | 0.8145 | False |
| Directional Shading | 0.8000 | 1.7889 | 0.8500 | 0.8819 | 0.0319 | grid | Baseline | 0.8500 | 0.8162 | False |
| Brightness | 0.5000 | 1.6705 | 0.7391 | 0.9298 | 0.1907 | grid | B2-A | 0.7391 | 0.9039 | False |
| Brightness | 0.7000 | 1.6240 | 0.7660 | 0.9153 | 0.1493 | grid | B2-A | 0.7660 | 0.9056 | False |
| Brightness | 1.0000 | 1.6318 | 0.7391 | 0.9464 | 0.2073 | grid | B2-A | 0.7391 | 0.9348 | True |
| Brightness | 1.3000 | 1.6383 | 0.7527 | 0.9217 | 0.1691 | grid | B2-A | 0.7527 | 0.9098 | False |
| Brightness | 1.5000 | 1.6735 | 0.7959 | 0.9244 | 0.1285 | grid | B2-A | 0.7959 | 0.8822 | False |
| Contrast | 0.5000 | 1.6539 | 0.7391 | 0.9123 | 0.1732 | grid | B2-A | 0.7391 | 0.9098 | False |
| Contrast | 0.7000 | 1.6184 | 0.7660 | 0.9310 | 0.1651 | grid | B2-A | 0.7660 | 0.9165 | False |
| Contrast | 1.0000 | 1.6318 | 0.7391 | 0.9464 | 0.2073 | grid | B2-A | 0.7391 | 0.9348 | True |
| Contrast | 1.3000 | 1.6487 | 0.7527 | 0.9565 | 0.2038 | grid | B2-A | 0.7527 | 0.9415 | False |
| Contrast | 1.5000 | 1.6776 | 0.8041 | 0.9391 | 0.1350 | grid | B2-A | 0.8041 | 0.9290 | False |
| Gamma | 0.5000 | 1.6364 | 0.7527 | 0.9474 | 0.1947 | grid | B2-A | 0.7527 | 0.9181 | False |
| Gamma | 0.7000 | 1.6060 | 0.7660 | 0.9558 | 0.1898 | grid | B2-A | 0.7660 | 0.9256 | False |
| Gamma | 1.0000 | 1.6318 | 0.7391 | 0.9464 | 0.2073 | grid | B2-A | 0.7391 | 0.9348 | True |
| Gamma | 1.5000 | 1.6672 | 0.7391 | 0.9565 | 0.2174 | grid | B2-A | 0.7391 | 0.9348 | False |
| Gamma | 2.0000 | 1.7035 | 0.7789 | 0.9391 | 0.1602 | grid | B2-A | 0.7789 | 0.9089 | False |
| Color Temperature | -0.3000 | 1.6181 | 0.7312 | 0.9106 | 0.1794 | grid | B2-A | 0.7312 | 0.8789 | False |
| Color Temperature | -0.1500 | 1.6449 | 0.7253 | 0.9298 | 0.2045 | grid | B2-A | 0.7253 | 0.9023 | False |
| Color Temperature | 0.0000 | 1.6318 | 0.7391 | 0.9464 | 0.2073 | grid | B2-A | 0.7391 | 0.9348 | True |
| Color Temperature | 0.1500 | 1.6770 | 0.7917 | 0.9298 | 0.1382 | grid | B2-A | 0.7917 | 0.9131 | False |
| Color Temperature | 0.3000 | 1.6971 | 0.8283 | 0.9138 | 0.0855 | grid | B2-A | 0.8283 | 0.8897 | False |
| Directional Shading | 0.0000 | 1.6318 | 0.7391 | 0.9464 | 0.2073 | grid | B2-A | 0.7391 | 0.9348 | True |
| Directional Shading | 0.2000 | 1.6632 | 0.7391 | 0.9381 | 0.1989 | grid | B2-A | 0.7391 | 0.9190 | False |
| Directional Shading | 0.4000 | 1.6584 | 0.7551 | 0.9167 | 0.1616 | grid | B2-A | 0.7551 | 0.8546 | False |
| Directional Shading | 0.6000 | 1.7298 | 0.8224 | 0.8943 | 0.0719 | grid | B2-A | 0.8224 | 0.8137 | False |
| Directional Shading | 0.8000 | 1.7277 | 0.8500 | 0.8769 | 0.0269 | grid | B2-A | 0.8500 | 0.7886 | False |
| Brightness | 0.5000 | 1.8778 | 0.8444 | 0.8444 | -0.0000 | grid | B2-B | 0.8444 | 0.6750 | False |
| Brightness | 0.7000 | 1.8603 | 0.8444 | 0.8444 | -0.0000 | grid | B2-B | 0.8444 | 0.7385 | False |
| Brightness | 1.0000 | 1.9363 | 0.8444 | 0.8507 | 0.0063 | grid | B2-B | 0.8444 | 0.8162 | True |
| Brightness | 1.3000 | 2.0373 | 0.8444 | 0.8710 | 0.0265 | grid | B2-B | 0.8444 | 0.8338 | False |
| Brightness | 1.5000 | 2.1055 | 0.8444 | 0.8696 | 0.0251 | grid | B2-B | 0.8444 | 0.8195 | False |
| Contrast | 0.5000 | 1.9198 | 0.8444 | 0.8444 | -0.0000 | grid | B2-B | 0.8444 | 0.6742 | False |
| Contrast | 0.7000 | 1.9318 | 0.8444 | 0.8444 | -0.0000 | grid | B2-B | 0.8444 | 0.7602 | False |
| Contrast | 1.0000 | 1.9363 | 0.8444 | 0.8507 | 0.0063 | grid | B2-B | 0.8444 | 0.8162 | True |
| Contrast | 1.3000 | 2.0244 | 0.8444 | 0.8525 | 0.0080 | grid | B2-B | 0.8444 | 0.8296 | False |
| Contrast | 1.5000 | 2.0646 | 0.8444 | 0.8500 | 0.0056 | grid | B2-B | 0.8444 | 0.8187 | False |
| Gamma | 0.5000 | 2.1395 | 0.8444 | 0.8624 | 0.0179 | grid | B2-B | 0.8444 | 0.8204 | False |
| Gamma | 0.7000 | 2.1054 | 0.8444 | 0.8545 | 0.0101 | grid | B2-B | 0.8444 | 0.8237 | False |
| Gamma | 1.0000 | 1.9363 | 0.8444 | 0.8507 | 0.0063 | grid | B2-B | 0.8444 | 0.8162 | True |
| Gamma | 1.5000 | 2.0188 | 0.8444 | 0.8504 | 0.0059 | grid | B2-B | 0.8444 | 0.7544 | False |
| Gamma | 2.0000 | 1.8342 | 0.8444 | 0.8444 | -0.0000 | grid | B2-B | 0.8444 | 0.6892 | False |
| Color Temperature | -0.3000 | 2.0833 | 0.8444 | 0.8571 | 0.0127 | grid | B2-B | 0.8444 | 0.7377 | False |
| Color Temperature | -0.1500 | 2.0016 | 0.8444 | 0.8462 | 0.0017 | grid | B2-B | 0.8444 | 0.7619 | False |
| Color Temperature | 0.0000 | 1.9363 | 0.8444 | 0.8507 | 0.0063 | grid | B2-B | 0.8444 | 0.8162 | True |
| Color Temperature | 0.1500 | 2.0047 | 0.8444 | 0.8504 | 0.0059 | grid | B2-B | 0.8444 | 0.8037 | False |
| Color Temperature | 0.3000 | 2.0162 | 0.8444 | 0.8527 | 0.0083 | grid | B2-B | 0.8444 | 0.7878 | False |
| Directional Shading | 0.0000 | 1.9363 | 0.8444 | 0.8507 | 0.0063 | grid | B2-B | 0.8444 | 0.8162 | True |
| Directional Shading | 0.2000 | 2.0273 | 0.8444 | 0.8455 | 0.0011 | grid | B2-B | 0.8444 | 0.8237 | False |
| Directional Shading | 0.4000 | 2.0454 | 0.8444 | 0.8504 | 0.0059 | grid | B2-B | 0.8444 | 0.7769 | False |
| Directional Shading | 0.6000 | 2.0995 | 0.8444 | 0.8550 | 0.0105 | grid | B2-B | 0.8444 | 0.7519 | False |
| Directional Shading | 0.8000 | 2.0955 | 0.8444 | 0.8636 | 0.0192 | grid | B2-B | 0.8444 | 0.7093 | False |
| Brightness | 0.5000 | 1.7435 | 0.8833 | 0.8960 | 0.0127 | grid | B2-C | 0.8833 | 0.7343 | False |
| Brightness | 0.7000 | 1.7495 | 0.8833 | 0.9106 | 0.0272 | grid | B2-C | 0.8833 | 0.7210 | False |
| Brightness | 1.0000 | 1.7164 | 0.8760 | 0.8960 | 0.0200 | grid | B2-C | 0.8760 | 0.7143 | True |
| Brightness | 1.3000 | 1.8583 | 0.8871 | 0.8943 | 0.0072 | grid | B2-C | 0.8871 | 0.6775 | False |
| Brightness | 1.5000 | 1.7646 | 0.8640 | 0.8750 | 0.0110 | grid | B2-C | 0.8640 | 0.5848 | False |
| Contrast | 0.5000 | 1.7122 | 0.8644 | 0.9106 | 0.0462 | grid | B2-C | 0.8644 | 0.7444 | False |
| Contrast | 0.7000 | 1.7210 | 0.8644 | 0.9032 | 0.0388 | grid | B2-C | 0.8644 | 0.7193 | False |
| Contrast | 1.0000 | 1.7164 | 0.8760 | 0.8960 | 0.0200 | grid | B2-C | 0.8760 | 0.7143 | True |
| Contrast | 1.3000 | 1.7685 | 0.8760 | 0.9032 | 0.0272 | grid | B2-C | 0.8760 | 0.7034 | False |
| Contrast | 1.5000 | 1.7736 | 0.8871 | 0.8960 | 0.0089 | grid | B2-C | 0.8871 | 0.6884 | False |
| Gamma | 0.5000 | 1.8139 | 0.9016 | 0.9106 | 0.0089 | grid | B2-C | 0.9016 | 0.7176 | False |
| Gamma | 0.7000 | 1.7911 | 0.8739 | 0.9106 | 0.0366 | grid | B2-C | 0.8739 | 0.7093 | False |
| Gamma | 1.0000 | 1.7164 | 0.8760 | 0.8960 | 0.0200 | grid | B2-C | 0.8760 | 0.7143 | True |
| Gamma | 1.5000 | 1.7899 | 0.8908 | 0.9016 | 0.0109 | grid | B2-C | 0.8908 | 0.7285 | False |
| Gamma | 2.0000 | 1.7716 | 0.8833 | 0.9032 | 0.0199 | grid | B2-C | 0.8833 | 0.7360 | False |
| Color Temperature | -0.3000 | 1.8545 | 0.8852 | 0.8926 | 0.0073 | grid | B2-C | 0.8852 | 0.6533 | False |
| Color Temperature | -0.1500 | 1.7531 | 0.8760 | 0.8889 | 0.0129 | grid | B2-C | 0.8760 | 0.6759 | False |
| Color Temperature | 0.0000 | 1.7164 | 0.8760 | 0.8960 | 0.0200 | grid | B2-C | 0.8760 | 0.7143 | True |
| Color Temperature | 0.1500 | 1.7467 | 0.8926 | 0.9032 | 0.0107 | grid | B2-C | 0.8926 | 0.6834 | False |
| Color Temperature | 0.3000 | 1.8549 | 0.8943 | 0.8943 | 0.0000 | grid | B2-C | 0.8943 | 0.6834 | False |
| Directional Shading | 0.0000 | 1.7164 | 0.8760 | 0.8960 | 0.0200 | grid | B2-C | 0.8760 | 0.7143 | True |
| Directional Shading | 0.2000 | 1.7309 | 0.8644 | 0.9032 | 0.0388 | grid | B2-C | 0.8644 | 0.7126 | False |
| Directional Shading | 0.4000 | 1.7553 | 0.8644 | 0.8960 | 0.0316 | grid | B2-C | 0.8644 | 0.7093 | False |
| Directional Shading | 0.6000 | 1.7398 | 0.8618 | 0.8906 | 0.0288 | grid | B2-C | 0.8618 | 0.6909 | False |
| Directional Shading | 0.8000 | 1.7914 | 0.8710 | 0.8819 | 0.0109 | grid | B2-C | 0.8710 | 0.6784 | False |
| Brightness | 0.5000 | 1.8651 | 0.8406 | 0.9355 | 0.0949 | toothbrush | Baseline | 0.8406 | 0.9472 | False |
| Brightness | 0.7000 | 1.7364 | 0.9355 | 0.9508 | 0.0153 | toothbrush | Baseline | 0.9355 | 0.9222 | False |
| Brightness | 1.0000 | 1.8643 | 0.9333 | 0.9333 | -0.0000 | toothbrush | Baseline | 0.9333 | 0.9139 | True |
| Brightness | 1.3000 | 1.9158 | 0.8529 | 0.9333 | 0.0804 | toothbrush | Baseline | 0.8529 | 0.9000 | False |
| Brightness | 1.5000 | 2.0062 | 0.8333 | 0.9032 | 0.0699 | toothbrush | Baseline | 0.8333 | 0.8778 | False |
| Contrast | 0.5000 | 1.8278 | 0.9206 | 0.9508 | 0.0302 | toothbrush | Baseline | 0.9206 | 0.9528 | False |
| Contrast | 0.7000 | 1.6879 | 0.9333 | 0.9508 | 0.0175 | toothbrush | Baseline | 0.9333 | 0.9333 | False |
| Contrast | 1.0000 | 1.8643 | 0.9333 | 0.9333 | -0.0000 | toothbrush | Baseline | 0.9333 | 0.9139 | True |
| Contrast | 1.3000 | 1.9129 | 0.8529 | 0.9333 | 0.0804 | toothbrush | Baseline | 0.8529 | 0.9083 | False |
| Contrast | 1.5000 | 1.9590 | 0.8451 | 0.9180 | 0.0730 | toothbrush | Baseline | 0.8451 | 0.9111 | False |
| Gamma | 0.5000 | 1.7892 | 0.8696 | 0.9231 | 0.0535 | toothbrush | Baseline | 0.8696 | 0.8861 | False |
| Gamma | 0.7000 | 1.7257 | 0.9206 | 0.9206 | -0.0000 | toothbrush | Baseline | 0.9206 | 0.9028 | False |
| Gamma | 1.0000 | 1.8643 | 0.9333 | 0.9333 | -0.0000 | toothbrush | Baseline | 0.9333 | 0.9139 | True |
| Gamma | 1.5000 | 1.9323 | 0.8615 | 0.9655 | 0.1040 | toothbrush | Baseline | 0.8615 | 0.9528 | False |
| Gamma | 2.0000 | 1.9562 | 0.8333 | 0.9333 | 0.1000 | toothbrush | Baseline | 0.8333 | 0.9500 | False |
| Color Temperature | -0.3000 | 2.1766 | 0.8333 | 0.9310 | 0.0977 | toothbrush | Baseline | 0.8333 | 0.9444 | False |
| Color Temperature | -0.1500 | 1.8675 | 0.8696 | 0.9508 | 0.0813 | toothbrush | Baseline | 0.8696 | 0.9417 | False |
| Color Temperature | 0.0000 | 1.8643 | 0.9333 | 0.9333 | -0.0000 | toothbrush | Baseline | 0.9333 | 0.9139 | True |
| Color Temperature | 0.1500 | 1.8786 | 0.8571 | 0.9355 | 0.0783 | toothbrush | Baseline | 0.8571 | 0.9194 | False |
| Color Temperature | 0.3000 | 2.2072 | 0.8333 | 0.9180 | 0.0847 | toothbrush | Baseline | 0.8333 | 0.9139 | False |
| Directional Shading | 0.0000 | 1.8643 | 0.9333 | 0.9333 | -0.0000 | toothbrush | Baseline | 0.9333 | 0.9139 | True |
| Directional Shading | 0.2000 | 1.6793 | 0.9333 | 0.9355 | 0.0022 | toothbrush | Baseline | 0.9333 | 0.9250 | False |
| Directional Shading | 0.4000 | 1.6860 | 0.9180 | 0.9355 | 0.0175 | toothbrush | Baseline | 0.9180 | 0.9194 | False |
| Directional Shading | 0.6000 | 1.7000 | 0.9180 | 0.9355 | 0.0175 | toothbrush | Baseline | 0.9180 | 0.9222 | False |
| Directional Shading | 0.8000 | 1.7244 | 0.9355 | 0.9355 | -0.0000 | toothbrush | Baseline | 0.9355 | 0.9250 | False |
| Brightness | 0.5000 | 1.8814 | 0.8955 | 0.9508 | 0.0553 | toothbrush | B2-A | 0.8955 | 0.9444 | False |
| Brightness | 0.7000 | 1.7815 | 0.9355 | 0.9508 | 0.0153 | toothbrush | B2-A | 0.9355 | 0.9417 | False |
| Brightness | 1.0000 | 1.7069 | 0.9333 | 0.9508 | 0.0175 | toothbrush | B2-A | 0.9333 | 0.9278 | True |
| Brightness | 1.3000 | 1.7462 | 0.8657 | 0.9355 | 0.0698 | toothbrush | B2-A | 0.8657 | 0.9222 | False |
| Brightness | 1.5000 | 1.9803 | 0.8169 | 0.9333 | 0.1164 | toothbrush | B2-A | 0.8169 | 0.9028 | False |
| Contrast | 0.5000 | 1.7672 | 0.9231 | 0.9524 | 0.0293 | toothbrush | B2-A | 0.9231 | 0.9583 | False |
| Contrast | 0.7000 | 1.7245 | 0.9677 | 0.9677 | -0.0000 | toothbrush | B2-A | 0.9677 | 0.9444 | False |
| Contrast | 1.0000 | 1.7069 | 0.9333 | 0.9508 | 0.0175 | toothbrush | B2-A | 0.9333 | 0.9278 | True |
| Contrast | 1.3000 | 1.9163 | 0.8889 | 0.9333 | 0.0444 | toothbrush | B2-A | 0.8889 | 0.9083 | False |
| Contrast | 1.5000 | 1.9492 | 0.8788 | 0.9333 | 0.0545 | toothbrush | B2-A | 0.8788 | 0.9222 | False |
| Gamma | 0.5000 | 1.8820 | 0.8824 | 0.9508 | 0.0685 | toothbrush | B2-A | 0.8824 | 0.9222 | False |
| Gamma | 0.7000 | 1.6883 | 0.9206 | 0.9375 | 0.0169 | toothbrush | B2-A | 0.9206 | 0.9250 | False |
| Gamma | 1.0000 | 1.7069 | 0.9333 | 0.9508 | 0.0175 | toothbrush | B2-A | 0.9333 | 0.9278 | True |
| Gamma | 1.5000 | 1.7816 | 0.8696 | 0.9667 | 0.0971 | toothbrush | B2-A | 0.8696 | 0.9639 | False |
| Gamma | 2.0000 | 1.9251 | 0.8333 | 0.9508 | 0.1175 | toothbrush | B2-A | 0.8333 | 0.9694 | False |
| Color Temperature | -0.3000 | 1.9999 | 0.8333 | 0.9206 | 0.0873 | toothbrush | B2-A | 0.8333 | 0.9417 | False |
| Color Temperature | -0.1500 | 1.7969 | 0.9091 | 0.9524 | 0.0433 | toothbrush | B2-A | 0.9091 | 0.9417 | False |
| Color Temperature | 0.0000 | 1.7069 | 0.9333 | 0.9508 | 0.0175 | toothbrush | B2-A | 0.9333 | 0.9278 | True |
| Color Temperature | 0.1500 | 1.7863 | 0.8955 | 0.9355 | 0.0400 | toothbrush | B2-A | 0.8955 | 0.9250 | False |
| Color Temperature | 0.3000 | 2.0676 | 0.8333 | 0.9153 | 0.0819 | toothbrush | B2-A | 0.8333 | 0.9056 | False |
| Directional Shading | 0.0000 | 1.7069 | 0.9333 | 0.9508 | 0.0175 | toothbrush | B2-A | 0.9333 | 0.9278 | True |
| Directional Shading | 0.2000 | 1.7140 | 0.9333 | 0.9508 | 0.0175 | toothbrush | B2-A | 0.9333 | 0.9306 | False |
| Directional Shading | 0.4000 | 1.7214 | 0.9355 | 0.9355 | -0.0000 | toothbrush | B2-A | 0.9355 | 0.9250 | False |
| Directional Shading | 0.6000 | 1.7183 | 0.9355 | 0.9355 | -0.0000 | toothbrush | B2-A | 0.9355 | 0.9278 | False |
| Directional Shading | 0.8000 | 1.7212 | 0.9355 | 0.9355 | -0.0000 | toothbrush | B2-A | 0.9355 | 0.9250 | False |
| Brightness | 0.5000 | 1.8232 | 0.8571 | 0.9355 | 0.0783 | toothbrush | B2-B | 0.8571 | 0.9528 | False |
| Brightness | 0.7000 | 1.8714 | 0.8750 | 0.9333 | 0.0583 | toothbrush | B2-B | 0.8750 | 0.9083 | False |
| Brightness | 1.0000 | 1.8660 | 0.8615 | 0.9180 | 0.0565 | toothbrush | B2-B | 0.8615 | 0.8861 | True |
| Brightness | 1.3000 | 1.9175 | 0.8406 | 0.9180 | 0.0775 | toothbrush | B2-B | 0.8406 | 0.8972 | False |
| Brightness | 1.5000 | 2.0207 | 0.8169 | 0.9153 | 0.0984 | toothbrush | B2-B | 0.8169 | 0.8833 | False |
| Contrast | 0.5000 | 1.8841 | 0.8955 | 0.9333 | 0.0378 | toothbrush | B2-B | 0.8955 | 0.9528 | False |
| Contrast | 0.7000 | 1.8794 | 0.8889 | 0.9333 | 0.0444 | toothbrush | B2-B | 0.8889 | 0.9056 | False |
| Contrast | 1.0000 | 1.8660 | 0.8615 | 0.9180 | 0.0565 | toothbrush | B2-B | 0.8615 | 0.8861 | True |
| Contrast | 1.3000 | 1.9059 | 0.8406 | 0.9180 | 0.0775 | toothbrush | B2-B | 0.8406 | 0.8917 | False |
| Contrast | 1.5000 | 1.8897 | 0.8116 | 0.9180 | 0.1064 | toothbrush | B2-B | 0.8116 | 0.8944 | False |
| Gamma | 0.5000 | 1.9568 | 0.8286 | 0.9333 | 0.1048 | toothbrush | B2-B | 0.8286 | 0.8833 | False |
| Gamma | 0.7000 | 1.8999 | 0.8750 | 0.9333 | 0.0583 | toothbrush | B2-B | 0.8750 | 0.8778 | False |
| Gamma | 1.0000 | 1.8660 | 0.8615 | 0.9180 | 0.0565 | toothbrush | B2-B | 0.8615 | 0.8861 | True |
| Gamma | 1.5000 | 1.8783 | 0.8406 | 0.9333 | 0.0928 | toothbrush | B2-B | 0.8406 | 0.9333 | False |
| Gamma | 2.0000 | 2.0196 | 0.8333 | 0.9655 | 0.1322 | toothbrush | B2-B | 0.8333 | 0.9556 | False |
| Color Temperature | -0.3000 | 2.0747 | 0.8333 | 0.9153 | 0.0819 | toothbrush | B2-B | 0.8333 | 0.9194 | False |
| Color Temperature | -0.1500 | 1.9267 | 0.8286 | 0.9333 | 0.1048 | toothbrush | B2-B | 0.8286 | 0.9000 | False |
| Color Temperature | 0.0000 | 1.8660 | 0.8615 | 0.9180 | 0.0565 | toothbrush | B2-B | 0.8615 | 0.8861 | True |
| Color Temperature | 0.1500 | 1.8887 | 0.8286 | 0.9333 | 0.1048 | toothbrush | B2-B | 0.8286 | 0.8889 | False |
| Color Temperature | 0.3000 | 1.8981 | 0.8333 | 0.9091 | 0.0758 | toothbrush | B2-B | 0.8333 | 0.8972 | False |
| Directional Shading | 0.0000 | 1.8660 | 0.8615 | 0.9180 | 0.0565 | toothbrush | B2-B | 0.8615 | 0.8861 | True |
| Directional Shading | 0.2000 | 1.8802 | 0.8485 | 0.9333 | 0.0848 | toothbrush | B2-B | 0.8485 | 0.8833 | False |
| Directional Shading | 0.4000 | 1.8936 | 0.8485 | 0.9333 | 0.0848 | toothbrush | B2-B | 0.8485 | 0.8833 | False |
| Directional Shading | 0.6000 | 1.8980 | 0.8358 | 0.9333 | 0.0975 | toothbrush | B2-B | 0.8358 | 0.8833 | False |
| Directional Shading | 0.8000 | 1.8987 | 0.8358 | 0.9333 | 0.0975 | toothbrush | B2-B | 0.8358 | 0.8833 | False |
| Brightness | 0.5000 | 2.4490 | 0.8333 | 0.9655 | 0.1322 | toothbrush | B2-C | 0.8333 | 0.9833 | False |
| Brightness | 0.7000 | 2.2396 | 0.8333 | 0.9508 | 0.1175 | toothbrush | B2-C | 0.8333 | 0.9722 | False |
| Brightness | 1.0000 | 2.2314 | 0.8333 | 0.9508 | 0.1175 | toothbrush | B2-C | 0.8333 | 0.9583 | True |
| Brightness | 1.3000 | 2.1738 | 0.8333 | 0.9524 | 0.1190 | toothbrush | B2-C | 0.8333 | 0.9750 | False |
| Brightness | 1.5000 | 2.5394 | 0.8333 | 0.9655 | 0.1322 | toothbrush | B2-C | 0.8333 | 0.9778 | False |
| Contrast | 0.5000 | 2.2417 | 0.8333 | 0.9524 | 0.1190 | toothbrush | B2-C | 0.8333 | 0.9778 | False |
| Contrast | 0.7000 | 2.1818 | 0.8333 | 0.9524 | 0.1190 | toothbrush | B2-C | 0.8333 | 0.9722 | False |
| Contrast | 1.0000 | 2.2314 | 0.8333 | 0.9508 | 0.1175 | toothbrush | B2-C | 0.8333 | 0.9583 | True |
| Contrast | 1.3000 | 2.2277 | 0.8333 | 0.9677 | 0.1344 | toothbrush | B2-C | 0.8333 | 0.9722 | False |
| Contrast | 1.5000 | 2.3109 | 0.8333 | 0.9677 | 0.1344 | toothbrush | B2-C | 0.8333 | 0.9722 | False |
| Gamma | 0.5000 | 2.2214 | 0.8451 | 0.9375 | 0.0924 | toothbrush | B2-C | 0.8451 | 0.9417 | False |
| Gamma | 0.7000 | 2.1865 | 0.8451 | 0.9508 | 0.1057 | toothbrush | B2-C | 0.8451 | 0.9556 | False |
| Gamma | 1.0000 | 2.2314 | 0.8333 | 0.9508 | 0.1175 | toothbrush | B2-C | 0.8333 | 0.9583 | True |
| Gamma | 1.5000 | 2.3790 | 0.8333 | 0.9836 | 0.1503 | toothbrush | B2-C | 0.8333 | 0.9944 | False |
| Gamma | 2.0000 | 2.6149 | 0.8333 | 0.9836 | 0.1503 | toothbrush | B2-C | 0.8333 | 0.9944 | False |
| Color Temperature | -0.3000 | 2.4122 | 0.8333 | 0.9310 | 0.0977 | toothbrush | B2-C | 0.8333 | 0.9556 | False |
| Color Temperature | -0.1500 | 2.1708 | 0.8333 | 0.9524 | 0.1190 | toothbrush | B2-C | 0.8333 | 0.9694 | False |
| Color Temperature | 0.0000 | 2.2314 | 0.8333 | 0.9508 | 0.1175 | toothbrush | B2-C | 0.8333 | 0.9583 | True |
| Color Temperature | 0.1500 | 2.1580 | 0.8333 | 0.9231 | 0.0897 | toothbrush | B2-C | 0.8333 | 0.9333 | False |
| Color Temperature | 0.3000 | 2.3303 | 0.8333 | 0.9677 | 0.1344 | toothbrush | B2-C | 0.8333 | 0.9500 | False |
| Directional Shading | 0.0000 | 2.2314 | 0.8333 | 0.9508 | 0.1175 | toothbrush | B2-C | 0.8333 | 0.9583 | True |
| Directional Shading | 0.2000 | 2.1823 | 0.8333 | 0.9508 | 0.1175 | toothbrush | B2-C | 0.8333 | 0.9611 | False |
| Directional Shading | 0.4000 | 2.1182 | 0.8333 | 0.9375 | 0.1042 | toothbrush | B2-C | 0.8333 | 0.9556 | False |
| Directional Shading | 0.6000 | 2.1216 | 0.8333 | 0.9375 | 0.1042 | toothbrush | B2-C | 0.8333 | 0.9417 | False |
| Directional Shading | 0.8000 | 2.1236 | 0.8333 | 0.9375 | 0.1042 | toothbrush | B2-C | 0.8333 | 0.9278 | False |
