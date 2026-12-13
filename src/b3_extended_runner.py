"""Reproducible orchestration script for the B3 extended scientific validation suite.

Usage:
    python -m src.b3_extended_runner

Writes exclusively under ``results/b3_extended/`` and verifies SHA-256
integrity of all historical artifacts, memory banks, splits, and results before
and after execution.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.b3_bootstrap import DEFAULT_BOOTSTRAP_REPS, DEFAULT_BOOTSTRAP_SEED, run_bootstrap_study
from src.b3_robustness import (
    DEFAULT_CONTAMINATION_REPS,
    DEFAULT_CONTAMINATION_SEED,
    run_contamination_study,
    run_post_calibration_drift_study,
)
from src.b3_sensitivity import (
    DEFAULT_ALPHA_GRID,
    DEFAULT_SAMPLE_SIZE_BUDGETS,
    DEFAULT_SUBSAMPLE_SEEDS,
    run_alpha_sensitivity_study,
    run_sample_size_study,
    run_toothbrush_analysis,
)
from src.b3_statistics import (
    DEFAULT_MC_REPETITIONS,
    DEFAULT_MC_SEED,
    run_beta_analysis,
    run_monte_carlo_study,
)
from src.config import ALPHA, ARTIFACTS_DIR, CATEGORIES, PROJECT_DIR, RESULTS_DIR


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_protected_hashes(project_dir: Path = PROJECT_DIR) -> dict[str, str]:
    """Compute SHA-256 hashes for all artifacts and historical b3 / b2_b3 CSV/JSON files."""
    project_dir = Path(project_dir).resolve()
    files = []
    art_dir = project_dir / "artifacts"
    if art_dir.is_dir():
        files.extend(sorted(p for p in art_dir.glob("*") if p.is_file()))
    for sub_name in ("b3", "b2_b3"):
        root = project_dir / "results" / sub_name
        if root.is_dir():
            files.extend(
                sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in {".csv", ".json"})
            )
    return {p.relative_to(project_dir).as_posix(): _sha256_file(p) for p in files}


def verify_protected_hashes(before: dict[str, str], after: dict[str, str]) -> dict:
    """Verify byte-for-byte integrity between before and after snapshots."""
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    modified = sorted(k for k in (set(before) & set(after)) if before[k] != after[k])
    ok = not added and not removed and not modified
    if not ok:
        raise RuntimeError(
            f"Intégrité historique violée ! added={len(added)}, removed={len(removed)}, modified={len(modified)}"
        )
    return {
        "verified": True,
        "protected_files_count": len(before),
        "added": added,
        "removed": removed,
        "modified": modified,
        "memory_bank_hashes": {
            k: v for k, v in after.items() if k.startswith("artifacts/") and k.endswith("_memory_bank.pt")
        },
        "splits_hashes": {
            k: v for k, v in after.items() if k.startswith("artifacts/") and k.endswith("_splits.csv")
        },
        "vanilla_threshold_hashes": {
            k: v for k, v in after.items() if k.startswith("artifacts/") and k.endswith("_threshold.json")
        },
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _list_relative_files(folder: Path, base: Path) -> list[str]:
    return sorted(
        p.relative_to(base).as_posix()
        for p in folder.rglob("*")
        if p.is_file()
    )


def run_all_b3_extended_studies(
    output_root: Path | None = None,
    *,
    mc_repetitions: int = DEFAULT_MC_REPETITIONS,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    contamination_reps: int = DEFAULT_CONTAMINATION_REPS,
) -> dict:
    """Execute all 8 B3 extended scientific studies and build global manifest."""
    root = Path(output_root or (RESULTS_DIR / "b3_extended"))
    root.mkdir(parents=True, exist_ok=True)
    global_dir = root / "global_summary"
    global_dir.mkdir(parents=True, exist_ok=True)

    # Ensure writable matplotlib config dir inside temp if default fails
    if "MPLCONFIGDIR" not in os.environ:
        mpl_tmp = root / ".mpl_cache"
        mpl_tmp.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_tmp)

    print("[1/9] Snapshot SHA-256 des artefacts et résultats historiques protégés...", flush=True)
    hashes_before = snapshot_protected_hashes()
    print(f"      {len(hashes_before)} fichiers protégés enregistrés.", flush=True)

    study_specs = [
        ("sample_size", "QR4 — Influence de la taille de calibration n",
         lambda: run_sample_size_study(root / "sample_size", DEFAULT_SAMPLE_SIZE_BUDGETS, DEFAULT_SUBSAMPLE_SEEDS, ALPHA)),
        ("beta_analysis", "Analyse statistique théorique par loi Beta(n+1-k, k)",
         lambda: run_beta_analysis(root / "beta_analysis")),
        ("monte_carlo", "Simulations Monte-Carlo de validation conforme",
         lambda: run_monte_carlo_study(root / "monte_carlo", repetitions=mc_repetitions, base_seed=DEFAULT_MC_SEED)),
        ("alpha_sensitivity", "Analyse exploratoire de sensibilité à alpha",
         lambda: run_alpha_sensitivity_study(root / "alpha_sensitivity", DEFAULT_ALPHA_GRID)),
        ("toothbrush_analysis", "Analyse diagnostique approfondie de Toothbrush",
         lambda: run_toothbrush_analysis(root / "toothbrush_analysis")),
        ("bootstrap", "Validation statistique par bootstrap apparié en grappes",
         lambda: run_bootstrap_study(root / "bootstrap", n_replicates=bootstrap_reps, base_seed=DEFAULT_BOOTSTRAP_SEED)),
        ("contamination", "Robustesse face à la contamination (simulation statistique)",
         lambda: run_contamination_study(root / "contamination", repetitions=contamination_reps, base_seed=DEFAULT_CONTAMINATION_SEED)),
        ("post_calibration_drift", "Dérive photométrique après calibration (matrices 25×25)",
         lambda: run_post_calibration_drift_study(root / "post_calibration_drift")),
    ]

    results = {}
    status_rows = []
    manifest_studies = {}

    for idx, (key, title, runner) in enumerate(study_specs, start=2):
        print(f"[{idx}/9] Exécution : {title} ({key})...", flush=True)
        t0 = perf_counter()
        res = runner()
        elapsed = perf_counter() - t0
        results[key] = res
        cfg = res["config"]
        study_dir = root / key
        all_files = _list_relative_files(study_dir, root)
        csv_files = [f for f in all_files if f.endswith(".csv")]
        json_files = [f for f in all_files if f.endswith(".json")]
        png_files = [f for f in all_files if f.endswith(".png")]

        status_rows.append({
            "study_id": key,
            "title": title,
            "status": cfg.get("status", "completed"),
            "data_provenance": cfg.get("data_provenance", ""),
            "elapsed_seconds": round(elapsed, 3),
            "n_csv_files": len(csv_files),
            "n_json_files": len(json_files),
            "n_png_figures": len(png_files),
            "directory": f"results/b3_extended/{key}",
        })
        manifest_studies[key] = {
            "title": title,
            "status": cfg.get("status", "completed"),
            "data_provenance": cfg.get("data_provenance", ""),
            "directory": f"results/b3_extended/{key}",
            "config_file": f"results/b3_extended/{key}/config.json",
            "elapsed_seconds": round(elapsed, 3),
            "seeds": cfg.get("seeds", cfg.get("seeds_for_stochastic_subsamples", [])),
            "limitations": cfg.get("limitations", []),
            "files": {
                "csv": [f"results/b3_extended/{f}" for f in csv_files],
                "json": [f"results/b3_extended/{f}" for f in json_files],
                "figures": [f"results/b3_extended/{f}" for f in png_files],
            },
            "key_outputs": cfg.get("outputs", {}),
        }
        print(f"      OK en {elapsed:.2f}s ({len(csv_files)} CSV, {len(png_files)} PNG).", flush=True)

    # Clean up temporary mpl cache directory if created
    mpl_tmp = root / ".mpl_cache"
    if mpl_tmp.is_dir():
        import shutil
        shutil.rmtree(mpl_tmp, ignore_errors=True)

    # Global summary CSV & executive JSON
    status_df = pd.DataFrame(status_rows)
    status_df.to_csv(global_dir / "study_status_overview.csv", index=False)

    # Extract concise key quantitative highlights directly from computed results
    beta_05 = results["beta_analysis"]["summary_alpha05"]
    b19 = beta_05[beta_05["n"] == 19].iloc[0]
    b50 = beta_05[beta_05["n"] == 50].iloc[0]

    boot_prim = results["bootstrap"]["primary_summary"]
    boot_glob = boot_prim[boot_prim["category"] == "global_macro"]
    boot_highlights = {}
    for _, row in boot_glob.iterrows():
        boot_highlights.setdefault(row["pair_label"], {})[row["metric"]] = {
            "diff": round(float(row["observed"]), 6),
            "ci95_low": round(float(row["ci95_low"]), 6),
            "ci95_high": round(float(row["ci95_high"]), 6),
            "ci95_excludes_zero": bool(row["ci95_excludes_zero"]),
        }

    drift_glob = results["post_calibration_drift"]["summary_global"]
    drift_v = drift_glob[drift_glob["method"] == "Vanilla+B3"].set_index("drift_regime")

    executive = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "primary_alpha": ALPHA,
        "categories": list(CATEGORIES),
        "conformal_algorithm_preserved": {
            "rank_formula": "k = ceil((n + 1) * (1 - alpha))",
            "order_statistic": "k-th smallest ascending calibration score",
            "infinite_threshold_rule": "threshold = +inf when k > n",
            "decision_rule": "anomaly_score > threshold (strict)",
            "min_finite_n_at_alpha_005": 19,
        },
        "beta_theory_highlights_alpha_005": {
            "n_19_toothbrush": {
                "beta_params": [int(b19["beta_a"]), int(b19["beta_b"])],
                "mean": round(float(b19["mean"]), 6),
                "std": round(float(b19["std"]), 6),
                "q95": round(float(b19["q95"]), 6),
                "q975": round(float(b19["q975"]), 6),
                "prob_exceed_alpha": round(float(b19["prob_exceed_alpha"]), 6),
            },
            "n_50_bottle_grid": {
                "beta_params": [int(b50["beta_a"]), int(b50["beta_b"])],
                "mean": round(float(b50["mean"]), 6),
                "std": round(float(b50["std"]), 6),
                "q95": round(float(b50["q95"]), 6),
                "q975": round(float(b50["q975"]), 6),
                "prob_exceed_alpha": round(float(b50["prob_exceed_alpha"]), 6),
            },
        },
        "bootstrap_global_paired_differences_perturbed": boot_highlights,
        "drift_vanilla_b3_global_summary": {
            reg: {
                "fpr_mean": round(float(drift_v.loc[reg, "fpr_mean"]), 6),
                "recall_mean": round(float(drift_v.loc[reg, "recall_mean"]), 6),
                "frac_fpr_gt_alpha": round(float(drift_v.loc[reg, "frac_fpr_gt_alpha"]), 6),
                "frac_recalibration_recommended": round(float(drift_v.loc[reg, "frac_recalibration_recommended"]), 6),
            }
            for reg in drift_v.index
        },
    }
    _write_json(global_dir / "executive_key_findings.json", executive)

    # Verify post-run SHA-256 integrity of ALL historical protected files!
    hashes_after = snapshot_protected_hashes()
    integrity_report = verify_protected_hashes(hashes_before, hashes_after)
    _write_json(global_dir / "protected_artifacts_integrity_sha256.json", integrity_report)

    manifest = {
        "schema_version": 1,
        "project": "LightShift-PatchCore V2 — B3 Extended Scientific Validation",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "root_directory": "results/b3_extended",
        "primary_alpha": ALPHA,
        "historical_integrity_verified": integrity_report["verified"],
        "protected_files_verified_count": integrity_report["protected_files_count"],
        "global_summary_files": [
            "results/b3_extended/global_summary/study_status_overview.csv",
            "results/b3_extended/global_summary/executive_key_findings.json",
            "results/b3_extended/global_summary/protected_artifacts_integrity_sha256.json",
        ],
        "studies": manifest_studies,
    }
    _write_json(root / "manifest.json", manifest)
    print(
        f"Terminé ! Manifeste écrit dans {root / 'manifest.json'} | "
        f"Intégrité SHA-256 vérifiée sur {integrity_report['protected_files_count']} fichiers protégés.",
        flush=True,
    )
    return {
        "results": results,
        "manifest": manifest,
        "integrity": integrity_report,
        "executive": executive,
    }


if __name__ == "__main__":
    run_all_b3_extended_studies()
