# B3 Extended integration evidence

Captured from the running local Docker Compose application with Playwright on 2026-12-12. These are screenshots of rendered source data and real MVTec predictions, not mockups.

## Scientific views

- `overview_desktop.png` and `overview_mobile.png`
- `calibration_studio.png`, `beta_distribution.png`, `monte_carlo_validation.png`, `bootstrap_validation.png`
- `calibration_sample_size.png`, `alpha_sensitivity.png`
- `toothbrush_diagnostic.png`, `calibration_contamination.png`, `post_calibration_drift_heatmap.png`
- `calibration_history.png`, `experiments_results_b3_extended.png`, `monitoring_historical_drift.png`
- `visual_inspection_real_prediction.png`, `model_comparison_real_prediction.png`

## Responsive page views

`overview_desktop.png`, `inspection_desktop.png`, `comparison_desktop.png`, `calibration_desktop.png`, `monitoring_desktop.png`, `experiments_desktop.png` and `history_desktop.png` show the original seven-page navigation at 1920×1080. `overview_mobile.png`, `inspection_mobile.png`, `calibration_mobile.png`, `experiments_mobile.png` and `monitoring_mobile.png` show representative 390×844 layouts.

The runner also visited every original page at 1366×768 and every page at the three requested viewport widths, checking for horizontal overflow. It visited all five Conformal Calibration tabs and waited for data-backed charts and tables before capture. The run created 26 PNGs in this directory.

## End-to-end checks

The Playwright run used a real Bottle MVTec anomaly for inspection and compared two methods on the same image. It staged one normal image at alpha 0.05; the resulting infinite threshold remained inactive and the API rejected activation with HTTP 409. The runner verified the SQLite history response, API health, MLflow tracking, all eight study cards, the published figure download, the 25×25 drift matrix, no JavaScript exceptions, and no failed browser requests.

Docker project: `lightshift-b3-extended-validation`. Host ports: 18501 Nginx, 18000 FastAPI, 18502 Streamlit, 15000 MLflow. The project uses its own named data volumes so this smoke run does not write to the regular local platform database.
