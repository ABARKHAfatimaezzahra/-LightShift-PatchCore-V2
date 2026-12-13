# Scientific integration API contracts

This document describes the scientific additions to the existing FastAPI service. Existing Vanilla method identifiers and operational endpoints remain compatible. All scientific source files are read-only and selected through an explicit allowlist.

## Method and seed contract

`GET /metadata` returns the canonical method registry and category-level artifact contracts. Each method maps to one memory-bank family (`vanilla` or `b1`), one B2 variant (or none), and a B3 flag. The operational seed is fixed at 42. Seeds 123 and 456 appear only in historical analysis exports; clients cannot select them for `/predict` or `/compare`.

The canonical method IDs are `vanilla`, `b2_a`, `b2_b`, `b2_c`, `b3`, `b2_a_b3`, `b2_b_b3`, `b2_c_b3`, `b1`, `b1_b3`, `b1_b2_a`, `b1_b2_a_b3`, `b1_b2_b`, `b1_b2_b_b3`, `b1_b2_c`, and `b1_b2_c_b3`. The original eight identifiers are retained. `/metadata` is authoritative for display names and availability.

For an operational response, bank, B2 alignment statistics, source threshold, and conformal threshold are resolved from the same category, bank family, alignment, and seed. B1 scoring reads the corresponding B1 source threshold and B1 conformal artifact; B2 statistics are the existing original-reference files. `GET /metadata` includes the exact paths/protocol summary, and prediction responses report the resolved bank, seed, B2 alignment, B3 use, threshold protocol, bank dimensions/hash, and calibration metadata. Infinite thresholds serialize as JSON `null` plus an explicit infinite-threshold flag; non-finite JSON numbers are never emitted.

## Scientific result tables

`GET /experiments` accepts:

| Query parameter | Meaning |
|---|---|
| `scope` | Allow-listed data family: `eight_methods`, `b3`, `sixteen_methods`, `multiseed`, `b1_extended`, `grid_diagnostic`, `bottle_reconstructed`, or `reproducibility`. |
| `category` | `bottle`, `grid`, or `toothbrush` where the selected source supports it. |
| `detail` | Source-specific table such as `summary`, `category`, `condition`, `predictions`, `severity`, `contrasts`, `interactions`, `bootstrap`, `sample_size`, `alpha`, `drift`, `manifest`, or `banks`. |
| `method`, `condition`, `seed`, `transformation`, `severity` | Exact source-row filters when supported. Multiseed prediction rows allow a seed filter. |
| `limit`, `offset` | Server-side page controls; limit is capped at 1,000 rows. |

The default scientific scope is `photometric_shifts` (20 perturbed conditions). `all_conditions` includes 25 conditions, and `neutral_conditions` includes five. A result identifies the scope/source and returns `rows`, `total`, `limit`, and `offset` when paginated. Aggregations preserve the source's macro/micro definition; raw exports are not rewritten. The 243,600-row prediction table is read in chunks, filtered, and paginated by the API; clients must not request it as one browser payload.

For B3 severity, the API reconstructs read-only severity groups from historical `metrics_by_condition.csv` using the published `severity_order` metadata. It does not fabricate or persist the historically absent `metrics_by_severity.csv`.

Grid CORAL layer/ridge analyses are returned with `exploratory_diagnostic_only: true`; they are not production methods. The B3 post-calibration drift export describes the historical B3 threshold study with matched evaluation B2 statistics, not a live drift baseline or an operational FPR estimate.

## Resource downloads

`GET /scientific/resources` lists resource IDs and URLs. `GET /scientific/files/{resource_id}` serves only listed notebooks, manifests, scientific tables, bank artifacts, reconstructed Bottle exports, and the six published Grid visual panels. The route does not accept a filesystem path. Unknown IDs return 404.

## History and monitoring

`GET /history` and `GET /history/export.csv` accept `memory_bank` and `seed` filters in addition to the existing filters and pagination. Historical SQLite rows are enriched from their preserved method ID at read time; no migration or rewrite of old inspections is performed. Missing legacy metadata stays unavailable.

`GET /monitoring/drift` reports the reference distribution used for the selected supported method alongside bank/seed metadata. Its outputs are monitoring diagnostics; only verified labels support supervised metrics. Demo rows remain separate from production telemetry.

## Calibration

`POST /calibrate` accepts the eight B3-enabled methods across both bank families. B1+B3 calibration uses the B1 score distribution and matching B1 source protocol. The split-conformal rank and infinite-threshold rules are unchanged. `/calibrations` exposes the scientific source/conformal artifacts and staged deployment calibrations. An infinite-threshold deployment calibration cannot be activated; activation returns HTTP 409. Historical and deployment records remain separate.
