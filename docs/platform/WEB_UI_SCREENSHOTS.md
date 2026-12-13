# Web UI screenshots and browser verification

Captured with Playwright against the running Docker Compose stack on 2026-12-11. These are real browser screenshots of the application pages.

| File | Page or flow |
|---|---|
| `screenshots/overview_web.png` | Operational overview and live service status |
| `screenshots/visual_inspection_web.png` | Visual Inspection configuration |
| `screenshots/visual_inspection_real_prediction.png` | Real Bottle dataset prediction with original/analyzed image, heatmap and overlay |
| `screenshots/model_comparison_web.png` | Same-image Vanilla vs Vanilla+B3 results |
| `screenshots/conformal_calibration_web.png` | Staged, inactive deployment calibration and score distribution |
| `screenshots/monitoring_drift_web.png` | Production monitoring and drift controls |
| `screenshots/experiments_results_web.png` | Historical results, source provenance and method chart |
| `screenshots/inspection_history_web.png` | Searchable inspection table and label/detail actions |
| `screenshots/overview_web_mobile.png` | 390 px responsive layout |
| `screenshots/history_export_smoke.csv` | CSV export downloaded through the history UI |

The Playwright run visited all seven pages, executed a real inference for `bottle/test/broken_large/000.png`, compared Vanilla and Vanilla+B3 on that same image, and staged two equivalent two-image deployment smoke calibrations at n=2 / alpha 0.05 (rank 3, infinite threshold, both left inactive). It also added the known anomaly label to the demo prediction, exported history CSV, and checked for JavaScript exceptions and horizontal overflow at 390 px. The demo request is tagged `demo` and does not enter production metrics. These smoke checks do not alter scientific results or artifacts.

## B3 Extended integration, 2026-12-12

`screenshots/b3_extended_integration/` contains the follow-up real-data evidence: all seven pages at desktop, five representative mobile pages, five calibration tabs, eight-study cards, historical drift, a 25×25 matrix, real inspection and same-image comparison. The exact capture list and protocol are in [the B3 screenshot README](screenshots/b3_extended_integration/README.md).

The full Playwright run visited all seven pages at 1920×1080, 1366×768 and 390×844, with no horizontal overflow. It inspected a real Bottle image, compared two methods, staged a one-image alpha=0.05 calibration and verified the API rejected activation (409), checked SQLite history and MLflow health, downloaded a published figure, and found zero JavaScript exceptions and zero failed browser requests. Screenshots were saved only after the page rendered published result tables/charts or a real model prediction.
