"""Build exhaustive RFC-8259 & SHA-256 manifest for Phase D artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.b1_partition_guard import sha256_file
from src.b1_source_calibration import atomic_write_json
from src.config import ARTIFACTS_DIR, PROJECT_DIR, RESULTS_DIR

PHASE_D_DIR = RESULTS_DIR / "phase_d"
MULTISEED_ARTIFACTS_DIR = ARTIFACTS_DIR / "multiseed"


def _infer_role(rel: str) -> str:
    if rel.startswith("artifacts/multiseed/"):
        return "multiseed_memory_bank"
    if "/checkpoints/" in rel:
        return "resumable_checkpoint"
    if "/figures/" in rel or rel.endswith(".png"):
        return "scientific_figure_300dpi"
    if "/scientific_tables/" in rel:
        return "auto_generated_scientific_table"
    if "/grid_diagnostics/" in rel:
        return "grid_failure_and_coral_diagnostic"
    if "/grid_visual_cases/" in rel:
        return "grid_visual_case_study"
    if "/bottle_reconstructed_exports/" in rel:
        return "reconstructed_bottle_historical_export"
    if "/reproducibility/" in rel:
        return "historical_reproducibility_inventory"
    if "/statistical_validation/" in rel:
        return "multiseed_statistical_validation"
    if "/ablations/" in rel:
        return "multiseed_factorial_ablation"
    if "frozen_multiseed_protocol" in rel:
        return "frozen_scientific_protocol"
    return "multiseed_experiment_artifact"


def build_phase_d_manifest() -> dict:
    """Create results/phase_d/manifest.json and validate RFC-8259 on all Phase D JSONs."""
    manifest_path = PHASE_D_DIR / "manifest.json"
    files = []
    for root in (MULTISEED_ARTIFACTS_DIR, PHASE_D_DIR):
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.resolve() == manifest_path.resolve():
                continue
            rel = p.relative_to(PROJECT_DIR).as_posix()
            files.append({
                "path": rel,
                "role": _infer_role(rel),
                "format": p.suffix.lstrip(".").lower() or "unknown",
                "size_bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            })

    # Verify RFC-8259 strict compliance on all JSONs in results/phase_d
    json_checked = 0
    invalid = []
    for p in sorted(PHASE_D_DIR.rglob("*.json")):
        if p.resolve() == manifest_path.resolve():
            continue
        json_checked += 1
        try:
            def _reject(tok):
                raise ValueError(f"Non-RFC8259 token {tok}")
            json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject)
        except Exception as exc:
            invalid.append({"path": p.relative_to(PROJECT_DIR).as_posix(), "error": str(exc)})

    if invalid:
        raise ValueError(f"RFC-8259 violations in Phase D JSONs: {invalid[:3]}")

    total_bytes = sum(f["size_bytes"] for f in files)
    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase_c_reference_commit": "8ad952098ed4ffb85706d50a1cdff0728a16c23b",
        "file_count": len(files),
        "total_size_mib": round(total_bytes / (1024 * 1024), 3),
        "json_files_verified_rfc8259": json_checked,
        "all_rfc8259_valid": True,
        "files": files,
    }
    atomic_write_json(manifest_path, payload)
    print(f"[Manifest] Phase D manifest written: {len(files)} files, {payload['total_size_mib']:.3f} MiB, {json_checked} RFC-8259 JSONs", flush=True)
    return payload


if __name__ == "__main__":
    build_phase_d_manifest()
