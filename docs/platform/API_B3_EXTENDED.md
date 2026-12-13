# B3 Extended API reference

The UI accesses these read-only routes through Nginx at `/api/b3-extended`. FastAPI's direct path is `/b3-extended`. The routes serve only paths listed in `results/b3_extended/manifest.json`.

| Route | Response |
|---|---|
| `GET /manifest` | Published manifest and file inventory |
| `GET /summary` | Executive findings and study status CSV |
| `GET /studies` | Ordered list of the eight studies, provenance, status and limitations |
| `GET /studies/{study_id}` | Manifest metadata and JSON study configuration |
| `GET /studies/{study_id}/table` | One CSV table after strict filtering and pagination |
| `GET /beta-curve?n={n}&alpha={alpha}&points={points}` | Published Beta parameters and derived density/CDF |
| `GET /files?study_id={id}&file={relative_path}` | Allowlisted CSV, JSON configuration or PNG figure download |
| `GET /figures?study_id={id}` | Allowlisted figures for a study |

`study_id` is one of `sample_size`, `beta_analysis`, `monte_carlo`, `alpha_sensitivity`, `toothbrush_analysis`, `bootstrap`, `contamination`, `post_calibration_drift`; `global_summary` is accepted by `/files` for global summary assets.

Table filters: `category` (`bottle`, `grid`, `toothbrush`, or `global_macro` where published), `method`, `scope` (`photometric_shifts`, `all_conditions`, `neutral_conditions`), `n`, `alpha`, `metric`, `transformation`, `condition`, `cal_condition`, `eval_condition`, `family`, `severity`, `distribution`, `regime`, and `pair`. Unsupported filters or values return HTTP 422. `limit` is 1–1000 (default 100) and `offset` is 0–100000. CSV paths and file downloads are checked against the manifest and resolved under the B3 result directory; arbitrary filesystem paths are refused.

The API caches the manifest and a bounded number of CSV tables by mtime and file size. Missing files return HTTP 404 with a readable detail. JSON serialization is RFC 8259 safe: NaN becomes `null`, while non-finite thresholds are strings `+Infinity` or `-Infinity`. A finite-threshold Beta curve is unavailable when the published conformal rank exceeds `n`; the endpoint returns the published row plus a note instead of manufacturing a curve.

Example:

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/b3-extended/studies/post_calibration_drift/table?file=post_calibration_drift_matrix_detailed.csv&category=bottle&method=Vanilla%2BB3&limit=1000'
Invoke-WebRequest 'http://127.0.0.1:8000/b3-extended/files?study_id=beta_analysis&file=figures%2Fbeta_pdf_curves.png' -OutFile beta_pdf_curves.png
```

The integration tests in `tests/test_b3_extended_api.py` cover manifest and study reads, filtering and scope counts, finite/infinite Beta cases, JSON safety, allowlisted downloads, path traversal refusal, calibration activation refusal for an infinite threshold, and preservation of existing endpoints.
