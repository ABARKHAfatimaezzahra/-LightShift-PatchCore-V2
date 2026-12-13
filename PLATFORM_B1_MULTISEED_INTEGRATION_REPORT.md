# B1, 16-method, and multiseed platform integration report

Date: 2026-12-13

## Summary

The complete scientific framework (B1, B2-A/B/C, B3, B3 Extended, 16 configurations, 3 seeds, Grid diagnostics, Bottle reconstruction) is integrated into the web and API platform. The platform performs real inference with all 16 canonical configurations using seed 42 artifacts, serves the published multiseed evidence as filtered read-only tables, and keeps the operational and scientific data paths distinct. No benchmark, training run, or scientific export was regenerated during integration.

## Scientific integrity

- All scientific commits (Phase C 16-method evaluation, Phase D 3-seed validation and Grid diagnostics, historical-resource stabilization, and reproducibility hash preservation) are preserved intact.
- Scientific volume checks: 16 configurations, 3 seeds (42/123/456), 18 memory banks, 243,600 image-condition-method-seed decisions, and 3,600 condition-method-category-seed aggregates.
- Integrity verification confirmed all 826/826 versioned historical files, 523/523 essential historical resources (including 159 B2 alignment statistics), 411/411 Phase C files, 419/419 Phase D files, and 18/18 memory banks. No figures, banks, thresholds, partitions, or scientific CSV/JSON data were altered by platform integration.

## Backend changes

`src/serving/engine.py` now owns a centralized 16-method registry. It lazily loads category/bank-family pairs, reuses the frozen feature extractor, uses B1 source and conformal threshold artifacts with B1 banks, and resolves existing B2 statistics from the original-reference artifacts. Seed 42 is explicit for operational calls; 123/456 are analytical evidence only. Prediction responses expose bank, bank hash/shape, seed, alignment, B3 use, source/conformal threshold protocol, and deployment calibration information.

`api/main.py` extends `/metadata`, `/predict`, `/compare`, `/calibrate`, `/calibrations`, `/experiments`, `/monitoring/drift`, and history endpoints. The new `/scientific/resources` and `/scientific/files/{resource_id}` routes provide allow-listed downloads. Large decision-level tables are read in chunks, filtered server-side, and returned in pages capped at 1,000 rows. RFC 8259 JSON serialization excludes nonstandard NaN/Infinity values; infinite thresholds have an explicit representation.

B3 severity summaries are reconstructed transiently from `metrics_by_condition.csv` and its published severity ordering. The absent historical `metrics_by_severity.csv` is not created. Grid CORAL layer/ridge variants are marked exploratory and are excluded from the production registry. The post-calibration drift view names its historical B3 threshold and matched-B2 scope; it is not presented as current operational FPR.

SQLite schema and existing rows were preserved. `src/monitoring/store.py` derives bank, seed, alignment, and infinite-threshold metadata when reading history, so old rows are neither rewritten nor assigned invented metadata.

## Frontend

The existing seven-page HTML/CSS/JavaScript app remains the interface:

- **Overview:** distinguishes operational telemetry from scientific evidence and reports the 16/3/18/243,600 scope with source-backed multiseed results and trade-offs.
- **Visual Inspection:** selects all 16 real inference methods and shows bank, seed, B2/B3, threshold, and calibration metadata.
- **Model Comparison:** runs selected methods on the same image and exposes per-result alignment/bank/seed metadata.
- **Conformal Calibration:** offers all eight B3-enabled scoring methods (the four Vanilla and four B1 variants) while keeping all five tabs and existing B3 Extended research.
- **Monitoring & Drift:** reports method-specific reference provenance and labels historical post-calibration drift separately from operational monitoring.
- **Experiments & Results:** provides scope, category, method, condition, seed, severity and family filters; multiseed, ablation, interaction, bootstrap, Grid diagnostic, Bottle reconstruction and reproducibility views; and paginated predictions/downloads.
- **Inspection History:** filters and displays memory bank and seed without a database migration.

Rendered screenshots of the seven updated pages and a same-image comparison of the eight B1 variants are in `docs/platform/screenshots/b1_multiseed_integration/`. MVTec images are dataset material under CC BY-NC-SA 4.0; the screenshots are local evidence, not marketing images or new evaluation exports.

## MLOps, persistence, and deployment

The MLflow importer is fingerprint-idempotent and now imports the published seed-42 16-method summary and multiseed summary, tagging these as historical imports rather than fresh executions. Three-seed means are tagged as analytical, never operational. Existing measured times are preserved when the source provides them; the importer does not invent latency.

The importer was exercised against isolated MLflow tracking stores. In the Docker validation stack, the first pass imported 210 historical runs, the second imported zero, and a query confirmed 210 `historical_import` runs: 48 Phase C rows and 48 multiseed summary rows are explicitly tagged. The deployment calibration appeared as one separate `deployment_calibration` run. Existing `data/platform` and both pre-existing Compose MLflow volumes were untouched. The earlier untracked project-root `mlruns/` directory was left in place and excluded from all commits.

Supported startup commands remain:

```powershell
python -m pip install -r requirements-platform.txt
$env:TORCH_HOME = "$env:USERPROFILE\.cache\torch"
.\scripts\start-local.ps1
```

or with Compose:

```powershell
$env:TORCH_CACHE_DIR = "$env:USERPROFILE\.cache\torch"
docker compose config -q
docker compose up --build -d
```

Default Compose URLs are UI `http://127.0.0.1:8501`, API `http://127.0.0.1:8000/docs`, Streamlit `http://127.0.0.1:8502`, and MLflow `http://127.0.0.1:5000` (override MLflow with `LIGHTSHIFT_MLFLOW_PORT`). Scientific `artifacts/` and `results/` mounts remain read-only.

## Validation

- Full suite: `110 passed, 3 skipped, 1 xfailed, 41 subtests passed`; one existing Starlette/httpx deprecation warning. The expected failure is the documented Latifa case. Three artifact-backed cases are opt-in in the default suite.
- Real artifact-backed suite: `LIGHTSHIFT_RUN_ARTIFACT_TESTS=1` run, `3 passed`; it checked the actual real-image B1 predictions for all eight B1 methods against the published seed-42 prediction export and B3 invariance.
- Python compilation, API/store/core/scientific targeted tests, and `git diff --check` passed in the integration workflow.
- Playwright: seven pages opened at 1920×1080, 1366×768, and 390×844; all 21 layout checks found no horizontal overflow. A direct image upload of `bottle/test/broken_large/000.png` completed real `B1+B3` inference (score 3.3116, threshold 1.5164, 163 ms in that run). The real same-image comparison returned all eight B1 method cards. Calibration controls expose all eight B3-enabled methods, including four B1 variants. The verified flows had no JavaScript exceptions or failed requests. All seven desktop screenshots and the B1 comparison were refreshed after layout changes; the Overview capture waits for published metrics and the operational empty state.
- Integrity check after integration: dedicated Level 1 and Level 2 integrity tests passed. All 826/826 versioned historical files, 523/523 essential resources, 411/411 Phase C files, 419/419 Phase D files, 18/18 memory banks, and all 1,801/1,801 historical entries including the 975 local reconstructible resources passed. The 523 essential resources had also been independently SHA-256 checked before merge and restored/verified after merge. The requested 159 B2 alignment statistics were preserved; the results tree contains 168 tracked alignment-stat files when source/control artifacts are counted as well.
- Docker Desktop initially reported stopped; it was started with `docker desktop start`, after which Docker Engine became healthy. Full Compose validation was performed in project `lightshift-b1-validation`. Two existing projects were already bound to 8000/8501/8502/5000 and 18000/18501/18502/15000, so the isolated project used API 19000, Nginx 19001, Streamlit 19002, and MLflow 19003. All four containers reached healthy status. The pre-existing projects `lightshift-patchcore-v2` and `lightshift-b3-extended-validation` remained running and healthy. The validation stack has its own `lightshift-b1-validation_platform-data` and `lightshift-b1-validation_mlflow-data` volumes and remains running; no volume removal or `down -v` was used.
- The API registry reported all 16 methods for all three categories, seed 42 operational default, 123/456 analytical-only, and the Vanilla/B1 banks. Real Bottle `bottle/test/broken_large/000.png` predictions for B1, B1+B3 and B1+B2-A+B3 returned HTTP 200 with B1/seed-42 provenance. `POST /compare` returned all 16 methods on that same image, including the eight B1 methods; score outputs stayed invariant when only B3 was toggled. A five-image B1+B3 deployment calibration (Bottle training normals, Brightness 1.0, alpha 0.25) staged with n=5, rank=5, finite threshold 1.26684 and was not activated.
- The first calibration probe sent lowercase `brightness` and received HTTP 422 from the documented family allowlist. Retrying with the metadata-exact `Brightness` key succeeded; no code change was needed.
- After an API-container restart, its dedicated SQLite volume retained all three Demo predictions and the staged calibration. The `platform-data` mount is a named writable volume; `artifacts/`, `results/`, `data/mvtec_ad/` and the Torch cache were confirmed read-only in the container. The MLflow database and artifacts use the new project’s separate writable volume.
- Container-backed science routes returned 48 multiseed global rows; a Bottle/B1+B3/seed-123 prediction query returned its 25-row page from 2,075 matching rows; factorial contrasts returned 25/336; Grid CORAL diagnostics returned 25/72 with `exploratory_diagnostic_only`; B3 Bottle severity returned five rows reconstructed from `metrics_by_condition.csv`. The allow-listed `phase_c_manifest` download succeeded through Nginx (166,757 bytes). `/metrics`, method-specific drift endpoints, `/tracking`, and the health endpoints returned successfully; production drift correctly said `insufficient_data` because this validation run logged only Demo inspections.
- Docker Playwright covered all seven pages at 1920×1080, 1366×768, and 390×844: 21 page/viewport checks, no horizontal overflow. The UI exposed 16 comparison choices, eight B3 calibration choices and five calibration tabs; multiseed and Grid filters, the Demo history filter and scientific manifest download all worked. There were zero JavaScript exceptions or unexpected failed requests. The browser marks the successful file download navigation `ERR_ABORTED`, expected for an attachment response. Seven rendered desktop captures are in `docs/platform/screenshots/b1_multiseed_docker_validation/`.
- Post-Docker Level 1/2 integrity tests passed again (`2 passed`): 826/826 versioned historical files, 523/523 essential files, 411/411 Phase C files, 419/419 Phase D files, 18/18 banks, and 1,801/1,801 when the local 975 reconstructible files are included. Compose logs showed no application traceback or service error. MLflow emits warnings that Git metadata is unavailable inside the API image and that its local-development CORS configuration uses a wildcard; the tracking and health checks stayed healthy.

Recreate this isolated validation stack from PowerShell with:

```powershell
$env:TORCH_CACHE_DIR = "$env:USERPROFILE/.cache/torch"
$env:LIGHTSHIFT_API_PORT = '19000'
$env:LIGHTSHIFT_FRONTEND_PORT = '19001'
$env:LIGHTSHIFT_STREAMLIT_PORT = '19002'
$env:LIGHTSHIFT_MLFLOW_PORT = '19003'
docker compose -p lightshift-b1-validation config -q
docker compose -p lightshift-b1-validation up --build -d
docker compose -p lightshift-b1-validation ps
```

While the stack is running, open UI `http://127.0.0.1:19001`, API docs `http://127.0.0.1:19000/docs`, Streamlit `http://127.0.0.1:19002`, and MLflow `http://127.0.0.1:19003`.
- Historical severity aggregation, JSON-safe output, allow-listed resource downloads, scope handling, B1 drift reference semantics, and multiseed filters/pagination are covered by the automated suite.

## Known limits

- Operations use seed 42. Seeds 123 and 456 are viewable as published evidence, not selectable inference models.
- The 243,600 image-level rows are repeated experimental decisions, not 243,600 distinct industrial images or inspections.
- Existing B3 Extended scopes are retained. MVTec AD 2 and external production cameras were not evaluated. B4 is not implemented.
- Grid CORAL diagnostics remain exploratory. No automatic recalibration or production FPR inference without labels is added.
- The Docker validation stack is isolated from the existing operating stacks and currently remains running on ports 19000–19003. Its data represents only this smoke validation; it is separate from production persistence.

## Publication status

All platform, API, frontend, Docker, and scientific verification checks were completed prior to publication on `main`.
