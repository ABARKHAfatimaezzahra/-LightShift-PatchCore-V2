# LightShift platform architecture

```mermaid
flowchart LR
  U[Operator / HTML CSS JavaScript via Nginx] -->|same-origin /api reverse proxy| A[FastAPI]
  S[Streamlit compatibility UI] -->|HTTP + multipart image| A
  A --> E[Cached serving engine]
  E --> R[Frozen Torchvision ResNet-18<br/>Layer2 + Layer3]
  E --> B[Existing category memory bank<br/>+ sklearn 1-NN]
  E --> S[Existing B2-A/B/C alignment statistics]
  E --> T[Existing Vanilla / B3 / B2+B3 thresholds]
  A --> DB[(SQLite monitoring<br/>history, labels, calibrations, drift)]
  A --> M[Repository results and experiments]
  M --> B3[Read-only B3 Extended API<br/>manifest, filtered tables, allowlisted files]
  B3 --> RES
  A --> ML[MLflow experiment tracking]
  ML --> MLDB[(MLflow SQLite + artifacts)]
  ART[artifacts/ read-only] --> E
  RES[results/ read-only] --> E
  DATA[data/mvtec_ad/ read-only] --> U
```

Production uploads and demo requests are tagged separately. Uploaded image pixels are not persisted. Scientific artifacts are opened read-only; deployment calibrations are staged under `data/platform/` and do not overwrite scientific thresholds.

The B3 Extended UI calls a dedicated, read-only FastAPI router. It validates study IDs and filters, caches published tables, and serves only manifest-listed files. The research views lazy-load a single source table per query. Calibration activation remains an operational endpoint with a finite-threshold guard. Scientific drift is rendered as historical evidence and does not feed the production monitor or trigger recalibration.

## Execution inventory

- **Implemented and verified locally:** FastAPI routes, Streamlit views, the seven-page HTML/CSS/JavaScript UI with five Conformal Calibration tabs, SQLite telemetry, MLflow experiment tracking/import, Docker Compose services, the PowerShell start script, tests and this architecture record. B3 Extended evidence and route details are documented in `README.md` and `API_B3_EXTENDED.md`.
- **Docker Compose:** FastAPI, Streamlit and MLflow containers build and reach healthy status. The MLflow service proxies artifact uploads into its named volume so remote clients do not need access to container-local paths. On the verification host, port 5000 was occupied, so MLflow was published on 15000 for this run.
- **Data boundary:** experiment views load existing `results/` exports. Production metrics use only rows tagged `production`; alert rate is not called FPR.
