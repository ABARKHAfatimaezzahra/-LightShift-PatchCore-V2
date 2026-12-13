# LightShift — Industrial Vision Inspection

The platform serves the existing LightShift-PatchCore implementation. The primary operator UI is a seven-page HTML/CSS/JavaScript application under `frontend/`, served by Nginx. The existing Streamlit application remains available as a compatibility view. Both call the same FastAPI service. The model loads the frozen Torchvision ResNet-18, 384-dimensional Layer2/Layer3 patch embeddings, category memory banks, 1-nearest-neighbour indexes, B2 alignment statistics and precomputed B3 thresholds. It never rebuilds the scientific memory banks.

## Prerequisites

- Python 3.11 and the existing repository `.venv`.
- Existing `artifacts/`, `results/`, MVTec AD files for the selected categories, and the verified `resnet18-f37072fd.pth` in Torch's cache.
- Docker Desktop for Compose.
- The platform packages in `requirements-platform.txt` (separate from the scientific notebook environment).

## Local Windows startup

```powershell
python -m pip install -r requirements-platform.txt
$env:TORCH_HOME = "$env:USERPROFILE\.cache\torch"
.\scripts\start-local.ps1
```

The script starts the existing local API, Streamlit and MLflow services. It checks ports 8000, 8501 and 5000 before launch and waits for health endpoints. Logs and the SQLite database are stored under `data/platform/`.

Open the Streamlit compatibility UI at <http://127.0.0.1:8501>, Swagger at <http://127.0.0.1:8000/docs>, and MLflow at <http://127.0.0.1:5000>. Use Docker Compose for the Nginx web UI and same-origin API proxy.

## Docker Compose

Copy `.env.example` to `.env`, set `TORCH_CACHE_DIR` to the host directory containing `hub/checkpoints/resnet18-f37072fd.pth`, then:

```powershell
$env:TORCH_CACHE_DIR = "$env:USERPROFILE\.cache\torch"
docker compose config -q
docker compose up --build -d
docker compose ps
```

With the default Compose configuration the integrated deployment binds only to localhost: FastAPI `127.0.0.1:8000`, Nginx web UI `127.0.0.1:8501`, Streamlit `127.0.0.1:8502`, and MLflow `127.0.0.1:5000`. If port 5000 is occupied, set `$env:LIGHTSHIFT_MLFLOW_PORT = '15000'` before `docker compose up` and open MLflow at `http://127.0.0.1:15000`.

Compose mounts the scientific `artifacts/`, `results/`, dataset, and Torch cache read-only. Nginx serves the web application on host port 8501 and reverse-proxies `/api/*` to FastAPI over the Compose network. The retained Streamlit UI uses port 8502. Monitoring/calibration data and MLflow use separate named volumes. It does not copy the dataset into the images.

If port 5000 is already in use, set `$env:LIGHTSHIFT_MLFLOW_PORT = '15000'` before starting Compose. Defaults: 8000 FastAPI, 8501 web UI, 8502 Streamlit, 5000 MLflow. Override with `LIGHTSHIFT_API_PORT`, `LIGHTSHIFT_FRONTEND_PORT`, `LIGHTSHIFT_STREAMLIT_PORT` and `LIGHTSHIFT_MLFLOW_PORT`. MLflow serves artifacts through its tracking endpoint into the persistent MLflow volume.

The vanilla-JavaScript app uses ES modules, a central `frontend/js/api.js` client, local Chart.js 4.4.7 and Lucide 0.468.0 bundles. Their MIT and ISC license texts are in `frontend/assets/`. Pages are Overview, Visual Inspection, Model Comparison, Conformal Calibration, Monitoring & Drift, Experiments & Results, and Inspection History. Nginx is the supported launcher because its `/api/` route proxies same-origin calls to FastAPI. See [web screenshots and Playwright checks](WEB_UI_SCREENSHOTS.md).

## Inspection and methods

The Visual Inspection page accepts PNG/JPG/JPEG images, selects one of Bottle, Grid or Toothbrush, and calls `POST /predict`. The eight method names are those in `src/eight_method_evaluation.py`: Vanilla; B2-A/B/C; B3; and each B2+B3 pair. The five transforms and their accepted factors come from `src/lighting_shift.py`. For images already captured under target lighting, choose `acquired_shift`; the API rejects an additional synthetic transform.

An anomaly score is a nearest-neighbour distance, not a probability. Decisions use strict `score > threshold`. The backend returns the model, threshold, heatmap, overlay and timing. Demo and production requests are separate in SQLite, and uploaded pixels are not stored.

## Conformal calibration

`POST /calibrate` computes the existing exact split-conformal order statistic and stages it under `data/platform/calibrations/`; the historical scientific files stay untouched. A user explicitly activates the staged version. Small samples can produce `+infinity`. The finite-sample guarantee assumes exchangeable normal calibration and future samples under the same fixed condition; it does not guarantee coverage under continuous drift.

The deployment endpoint supports Vanilla+B3, B2-B+B3, and B2-A/C+B3. B2-A/C require at least two distinct target-condition images in a separate alignment lot, disjoint by decoded pixel content from B3 calibration images. B2-B uses the existing per-image alignment rule and does not take a B2 lot. The new statistics, scores, threshold and version are staged separately; activation switches only that deployment scope. Existing scientific calibrations remain unchanged.

## Monitoring, results and history

SQLite contains inspections, labels, calibration versions, periodic metrics, system events and drift alerts. It stores scores/metadata, not uploaded image bytes. Drift compares at least five production Vanilla scores against the category's normal `calibration_scores.csv` reference using a two-sample KS test and Wasserstein distance; thresholds are KS p<0.01 and absolute mean change >0.5 source standard deviations. These are operational alert rules, not a guarantee of causal shift. Other methods are not compared to an incompatible baseline.

Experimental pages load repository CSVs and cite their source. Historical imports into MLflow are idempotent and tagged `historical_not_new_execution=true` in `LightShift-PatchCore`. Deployment calibrations are logged as separate staged runs in `LightShift-PatchCore-Deployments`; its artifacts use MLflow's proxied storage in Compose.

## Tests

```powershell
python -m pytest tests/platform -q
python -m pytest tests -q
```

The platform tests cover schema validation, conformal edge cases, SQLite separation, and API contracts. Tests requiring real inference need the existing model weights and memory-bank artifacts. Long scientific evaluations and test-set experiments are not run by platform tests.

## B3 Extended integration

The eight B3 Extended scientific studies are integrated into the platform and exposed as read-only, manifest-allowlisted resources under `/api/b3-extended`:

- `GET /manifest`, `/summary`, `/studies`, `/studies/{study_id}`
- `GET /studies/{study_id}/table` for strict category/method/scope/alpha/sample-size filters and pagination
- `GET /beta-curve?n=…&alpha=…` for the published Beta shape and derived density/CDF; an infinite-threshold configuration is explicitly unavailable for the finite-threshold Beta law
- `GET /files?study_id=…&file=…` and `/figures` for allowlisted published CSVs and figures

See the [B3 Extended API reference](API_B3_EXTENDED.md) for parameter rules and examples.

The eight studies are QR4 sample size, analytical Beta risk, synthetic Monte-Carlo, alpha sensitivity, Toothbrush diagnostics, image-paired bootstrap, synthetic contamination, and post-calibration drift. Result tables are loaded on demand from `results/b3_extended/`; the frontend does not download every detail CSV. The scope filters retain 20 perturbed, 25 total and 5 neutral conditions. Figures and table values derive from the source exports/configuration, not JavaScript constants.

Conformal Calibration contains five tabs. Operational Calibration Studio remains separate from research evidence. Finite-sample rank and score distributions are shown for uploaded calibration scores; `+Infinity` thresholds cannot be activated by frontend or backend. Statistical Validation displays the analytical Beta law, explicitly synthetic Monte-Carlo results, and 5,000-replicate paired bootstrap intervals. Sensitivity Analysis separates B2 and B3 budgets and flags exploratory alpha values. Robustness & Diagnostics separates saved MVTec Toothbrush/drift data from synthetic contamination. Calibration History distinguishes SQLite deployment records from scientific files. Experiments & Results has eight source-driven study cards; Monitoring describes historical drift without presenting it as live production FPR or triggering recalibration.

Scientific cautions shown in the UI include exchangeability and continuous-score assumptions for the Beta law, fixed bootstrap thresholds and image-level pairing, synthetic provenance for simulation studies, the limited scope of the current drift study (B3 threshold only, with B2 statistics matched to evaluation), and the small Toothbrush evaluation counts. No model, memory bank, partition or historical threshold was changed; no scientific experiment was rerun.

### B3 browser verification and screenshots

Run the browser evidence against a started Nginx service with:

```powershell
$env:LIGHTSHIFT_UI_URL = 'http://127.0.0.1:8501'
python scripts/capture_b3_extended_integration.py
```

The runner visits all seven pages at 1920×1080, 1366×768 and 390×844, captures the five calibration tabs and study views, performs real MVTec inspection/comparison, stages a one-image alpha=0.05 calibration and verifies API activation returns 409, then checks SQLite history and MLflow. Captures are in `docs/platform/screenshots/b3_extended_integration/`. The 2026-12-12 run produced 26 screenshots with no browser errors, no failed requests and no horizontal overflow. It used an isolated Docker Compose project and named volumes. Its staged one-image calibration was left inactive.

### Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest tests/test_b3_extended_api.py -q
git diff --check
docker compose config -q
```

The B3 Extended integration suite covers 21 API tests alongside the platform and scientific tests, with zero JavaScript exceptions and zero failed browser requests in Playwright. Docker validation verified all four services healthy under an isolated Compose project (`18000` API, `18501` Nginx, `18502` Streamlit, `15000` MLflow). See [architecture](ARCHITECTURE.md) for data flow and [docs/SCIENTIFIC_METHODOLOGY_AND_RESULTS.md](../SCIENTIFIC_METHODOLOGY_AND_RESULTS.md) for the complete scientific synthesis.

## B1 and multiseed integration

The serving engine supports all 16 Vanilla/B1 × B2 × B3 configurations and lazily loads the relevant memory bank. Operational inference uses seed 42; seeds 123 and 456 remain available as scientific evidence only. The 243,600-row decision export is read in chunks, filtered, and paginated. API details and query contracts are in [API_SCIENTIFIC_INTEGRATION.md](API_SCIENTIFIC_INTEGRATION.md); the integration record is [PLATFORM_B1_MULTISEED_INTEGRATION_REPORT.md](../../PLATFORM_B1_MULTISEED_INTEGRATION_REPORT.md).

Scientific result files and memory banks are read-only. The API returns explicit JSON-safe representations for infinite thresholds and serves scientific resources through an allowlist. Historical B3 severity is reconstructed from the existing condition table in memory. Grid CORAL variants are exploratory diagnostics, not registered operational methods. Historical B3 drift stays separate from current production monitoring and is not a real-world FPR estimate.

Docker Compose remains the integrated four-service deployment. When Docker is unavailable, local API and static frontend checks can validate routes and browser behavior but do not verify container health. The dated integration report records the environment used for the latest checks.
