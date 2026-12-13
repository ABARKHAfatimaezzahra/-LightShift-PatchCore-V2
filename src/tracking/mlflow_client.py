from __future__ import annotations

import hashlib
import os
from pathlib import Path

import mlflow

EXPERIMENT_NAME = "LightShift-PatchCore"


def client(experiment_name: str = EXPERIMENT_NAME):
    uri = os.getenv("MLFLOW_TRACKING_URI", "file:./data/platform/mlruns")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    return mlflow


def log_deployment_calibration(payload: dict, artifact_path: str):
    # Keep deployment artifacts separate from imported historical summaries.
    # A new experiment also receives MLflow's proxied artifact URI in Compose.
    m = client(f"{EXPERIMENT_NAME}-Deployments")
    with m.start_run(run_name=f"deployment-calibration-{payload['calibration_id']}"):
        m.set_tags({"run_kind": "deployment_calibration", "provenance": payload["source"],
                    "calibration_id": payload["calibration_id"], "status": "staged"})
        for key in ("category", "method", "lighting_family", "decision_rule"):
            m.log_param(key, payload[key])
        for key in ("lighting_factor", "alpha", "n", "rank", "elapsed_seconds"):
            m.log_metric(key, float(payload[key]))
        if payload["threshold"] is not None:
            m.log_metric("threshold", float(payload["threshold"]))
        m.log_artifact(artifact_path, artifact_path="calibration")


def source_fingerprint(path: Path, row: dict) -> str:
    digest = hashlib.sha256(Path(path).read_bytes())
    digest.update(repr(sorted((str(k), str(v)) for k, v in row.items())).encode())
    return digest.hexdigest()
