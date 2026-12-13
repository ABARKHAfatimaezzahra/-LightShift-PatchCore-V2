# Docker Compose B1/multiseed validation captures

Captured with Playwright from the running isolated Compose project `lightshift-b1-validation` at 1920×1080. They show the actual Nginx/FastAPI deployment after its API, database, model artifacts, result exports, and MLflow dependencies were healthy.

Files: `overview_desktop.png`, `inspection_desktop.png`, `comparison_desktop.png`, `calibration_desktop.png`, `monitoring_desktop.png`, `experiments_desktop.png`, and `history_desktop.png`.

The Playwright pass also opened all seven pages at 1366×768 and 390×844, checked selectors and filters, and downloaded a manifest through the Nginx/API proxy. The real Bottle image predictions and 16-method API comparison are described in `PLATFORM_B1_MULTISEED_INTEGRATION_REPORT.md`. The staged calibration remained inactive. These are local verification captures, not scientific result exports.
