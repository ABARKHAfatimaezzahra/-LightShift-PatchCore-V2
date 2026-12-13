# Verified screenshots

Captured with Playwright against the running local services on 2026-12-09. These PNGs are browser captures of the application and services; they are not mockups.

- `overview.png` — live overview plus the repository-backed eight-method summary.
- `anomaly_detection.png` — inspection controls.
- `anomaly_detection_real_prediction.png` — real API inference for dataset sample `bottle/test/broken_large/000.png`, with its dataset ground-truth mask.
- `model_comparison.png` — same-image method comparison controls.
- `conformal_calibration.png` — calibration controls, finite-sample warning and history.
- `monitoring_drift.png` — production telemetry and drift controls.
- `experiments_results.png` — experimental result filters.
- `inspection_history.png` — history filters and verified-label controls.
- `swagger.png` — FastAPI OpenAPI interface.
- `mlflow.png` — Docker MLflow tracking interface with the imported historical experiment.

The real prediction was tagged `demo`; it is excluded from production metrics and was not used to calibrate or select any method.

All PNGs were refreshed with Playwright against Docker Compose on 2026-12-09. Host port 15000 was used for Docker MLflow because port 5000 was already occupied; its screenshot shows the historical LightShift experiment runs.
