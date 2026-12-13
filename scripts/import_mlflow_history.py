"""Idempotently import existing verified experiment summaries into MLflow."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from src.tracking.mlflow_client import client, source_fingerprint


def main():
    mlflow = client()
    experiment = mlflow.get_experiment_by_name("LightShift-PatchCore")
    imported = 0
    sources = []
    eight = ROOT / "results/b2_b3/global_comparison/summary_metrics.csv"
    if eight.exists():
        frame = pd.read_csv(eight)
        for row in frame.to_dict(orient="records"):
            sources.append((eight, row, "eight_method_summary"))
    for category in ("bottle", "grid", "toothbrush"):
        for rel, scope in ((f"results/b2_b3/{category}/test_evaluation/summary_metrics.csv", "eight_method_category"),
                           (f"results/b3/{category}/summary_metrics.csv", "vanilla_b3_category")):
            path = ROOT / rel
            if path.exists():
                for row in pd.read_csv(path).to_dict(orient="records"):
                    sources.append((path, row, scope))
    # Import the published seed-42 factorial summary and the multiseed summary
    # as historical evidence. The latter records per-seed values and mean/SD;
    # it is never labeled or used as an operational inference run.
    for rel, scope in (
        ("results/b1_finalisation/sixteen_methods/summary_global_16_methods.csv", "phase_c_sixteen_method_summary"),
        ("results/phase_d/statistical_validation/multiseed_method_summary_global.csv", "phase_d_multiseed_summary"),
    ):
        path=ROOT/rel
        if path.exists():
            for row in pd.read_csv(path).to_dict(orient="records"):
                sources.append((path,row,scope))
    for path, row, scope in sources:
        fingerprint = source_fingerprint(path, row)
        existing = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=(
                f"tags.source_fingerprint = '{fingerprint}' "
                "AND attributes.status = 'FINISHED'"
            ),
            max_results=1,
        )
        if not existing.empty: continue
        with mlflow.start_run(run_name=f"historical-{scope}-{fingerprint[:10]}"):
            mlflow.set_tags({"run_kind": "historical_import", "provenance": str(path.relative_to(ROOT)),
                             "source_fingerprint": fingerprint, "source_scope": scope,
                             "historical_not_new_execution": "true"})
            for key in ("category", "method", "scope", "aggregation", "memory_bank", "alignment", "uses_b3", "k_seeds", "seed"):
                if key in row and pd.notna(row[key]): mlflow.log_param(key, str(row[key]))
            if scope == "phase_d_multiseed_summary":
                mlflow.set_tags({"seed_set": "42,123,456", "aggregation": "scientific_mean_and_standard_deviation", "operational_prediction": "false"})
            elif scope == "phase_c_sixteen_method_summary":
                mlflow.set_tags({"seed": "42", "seed_role": "operational_default_and_historical_science", "operational_prediction": "false"})
            for key, value in row.items():
                if isinstance(value, (int, float)) and pd.notna(value):
                    mlflow.log_metric(str(key)[:250], float(value))
            mlflow.log_artifact(str(path), artifact_path="historical_source")
        imported += 1
    print(f"Imported {imported} historical runs; {len(sources)-imported} already existed or were skipped.")


if __name__ == "__main__": main()
