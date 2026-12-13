"""End-to-end orchestrator for LightShift-PatchCore V2 B1 Finalisation (Phase C).

Do NOT invoke full test evaluation without explicit user authorization at the
Phase B checkpoint. Supports category-by-category execution, checkpoint resume,
historical SHA-256 integrity verification, and global manifest generation.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.b1_ablation_and_stats import (
    DEFAULT_BOOT_REPS,
    DEFAULT_BOOT_SEED,
    PRIMARY_ABLATION_CONTRASTS,
    SECONDARY_ABLATION_CONTRASTS,
    compute_factorial_ablations,
    generate_sixteen_method_figures,
    run_b1_extended_b3_empirical_analysis,
    run_sixteen_method_bootstrap,
)
from src.b1_augmentation import B1_DEFAULT_SEED
from src.b1_partition_guard import (
    EXPECTED_TEST_COUNTS,
    relative_posix,
    sha256_file,
    verify_b1_bank,
    verify_calibration_splits,
)
from src.b1_sixteen_pipeline import (
    METRIC_COLS,
    SCOPES,
    SIXTEEN_METHODS,
    TARGET_BUDGET_SPECS,
    consolidate_sixteen_methods,
    run_b1_category_test_evaluation,
)
from src.b1_source_calibration import (
    all_conditions,
    atomic_write_json,
    run_b1_shared_conformal_calibration,
)
from src.b3_pipeline import EXPECTED_SPLIT_COUNTS
from src.config import ALPHA, ARTIFACTS_DIR, CATEGORIES, PROJECT_DIR, RESULTS_DIR, SEED
from src.patchcore import load_feature_extractor


def capture_system_resources() -> dict:
    """Capture disk usage on C:, logical CPU count, and RAM/process RSS via Windows ctypes."""
    disk = shutil.disk_usage(str(PROJECT_DIR.anchor or "C:/"))
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cpu_logical_cores": os.cpu_count(),
        "disk_free_gb": round(disk.free / (1024**3), 3),
        "disk_total_gb": round(disk.total / (1024**3), 3),
        "ram_total_gb": None,
        "ram_available_gb": None,
        "process_rss_mib": None,
    }
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            info["ram_total_gb"] = round(mem.ullTotalPhys / (1024**3), 3)
            info["ram_available_gb"] = round(mem.ullAvailPhys / (1024**3), 3)

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            info["process_rss_mib"] = round(pmc.WorkingSetSize / (1024**2), 2)
            info["process_peak_rss_mib"] = round(pmc.PeakWorkingSetSize / (1024**2), 2)
    except Exception:
        pass
    return info


def freeze_scientific_protocol(
    *,
    source_stats_mode: str = "original_reference",
    b2_source_threshold_mode: str = "shared_b1_source",
    bootstrap_reps: int = DEFAULT_BOOT_REPS,
    output_path: Path | None = None,
) -> dict:
    """Freeze and save the complete scientific protocol BEFORE accessing test data."""
    out_p = output_path or (RESULTS_DIR / "b1_finalisation" / "frozen_scientific_protocol.json")
    splits_meta = {}
    banks_meta = {}
    b2_stats_counts = {}
    for cat in CATEGORIES:
        # Uses ONLY calibration split verification (never opens test directory)
        groups = verify_calibration_splits(cat)
        csv_p = ARTIFACTS_DIR / f"{cat}_splits.csv"
        splits_meta[cat] = {
            "splits_csv": relative_posix(csv_p),
            "splits_csv_sha256": sha256_file(csv_p),
            "verified_train_counts": {k: len(v) for k, v in groups.items()},
            "expected_test_count_declared_only": EXPECTED_TEST_COUNTS[cat],
            "test_directory_accessed": False,
        }
        _, b1_p, b1_sha, b1_m = verify_b1_bank(cat)
        v_p = ARTIFACTS_DIR / f"{cat}_memory_bank.pt"
        banks_meta[cat] = {
            "b1_path": relative_posix(b1_p),
            "b1_sha256": b1_sha,
            "b1_shape": b1_m["shape"],
            "b1_memory_mib": b1_m["memory_mib"],
            "vanilla_path": relative_posix(v_p),
            "vanilla_sha256": sha256_file(v_p),
            "equal_budget_verified": b1_m["equal_budget_as_vanilla"],
            "verification_level": (
                "technical_fingerprint_and_exact_bitwise_reconstruction_demonstrated"
                if cat == "toothbrush"
                else "technical_characteristics_and_provenance_sha256_verified_no_full_bitwise_rebuild"
            ),
        }
        stats_files = list((RESULTS_DIR / "b2_b3" / cat).glob("*/alignment_stats/*.pt"))
        b2_stats_counts[cat] = len(stats_files)

    conditions_meta = [
        {"transformation": n, "factor": f, "condition_slug": s, "neutral": bool(is_n)}
        for n, f, _, s, is_n in all_conditions()
    ]
    protocol = {
        "schema_version": 1,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase C — B1 Scientific Finalisation & 16-Configuration Validation",
        "test_data_accessed_at_freeze": False,
        "decisions": {
            "reuse_latifa_b1_memory_banks": True,
            "source_stats_mode": source_stats_mode,
            "run_b1_augmented_reference_ablation": False,
            "b2_source_threshold_mode_primary": b2_source_threshold_mode,
            "produce_variant_aligned_source_secondary_analysis": True,
            "never_reuse_vanilla_threshold_for_b1": True,
            "conformal_alpha": float(ALPHA),
            "conformal_formula": "k = ceil((n+1)*(1-alpha)); kth ascending score; +inf if k > n; strict score > threshold",
        },
        "seeds": {
            "global_seed": int(SEED),
            "b1_augmentation_seed": int(B1_DEFAULT_SEED),
            "bootstrap_seed": int(DEFAULT_BOOT_SEED),
            "b3_subsampling_seeds": [42, 101, 202, 303, 404, 505, 606, 707, 808, 909],
        },
        "partitions": splits_meta,
        "memory_banks": banks_meta,
        "historical_b2_stats_files_reused": {
            "per_category": b2_stats_counts,
            "total": sum(b2_stats_counts.values()),
        },
        "photometric_conditions": conditions_meta,
        "scopes": list(SCOPES),
        "sixteen_methods": list(SIXTEEN_METHODS),
        "target_budgets_by_category": TARGET_BUDGET_SPECS,
        "metrics": list(METRIC_COLS),
        "aggregation_conventions": {
            "macro_global": "Equal average over conditions within each category, then equal average over the 3 categories.",
            "micro_confusion": "Summed TN/FP/FN/TP across conditions, explicitly annotated as repeated non-independent image-condition observations.",
        },
        "bootstrap_protocol": {
            "n_replicates": int(bootstrap_reps),
            "resampling_unit": "original_mvtec_test_image_cluster",
            "stratification": "category x (normal vs abnormal)",
            "fixed_thresholds": True,
            "primary_confirmatory_contrasts": [list(c) for c in PRIMARY_ABLATION_CONTRASTS],
            "secondary_exploratory_contrasts": [list(c) for c in SECONDARY_ABLATION_CONTRASTS],
            "multiplicity_correction": "Holm-Bonferroni step-down on primary confirmatory contrasts and primary interactions",
        },
    }
    atomic_write_json(out_p, protocol)
    return protocol


def verify_historical_sha256_baseline(
    baseline_path: Path | None = None,
    project_dir: Path = PROJECT_DIR,
) -> dict:
    """Verify all protected historical files match their pre-B1 SHA-256 baseline."""
    bpath = (
        Path(baseline_path)
        if baseline_path is not None
        else (RESULTS_DIR / "b1_finalisation" / "historical_integrity_baseline.json")
    )
    if not bpath.is_file():
        raise FileNotFoundError(f"Baseline SHA-256 historique introuvable : {bpath}")
    baseline = json.loads(bpath.read_text(encoding="utf-8"))
    files = baseline["files"]
    mismatches = []
    missing = []
    for rel_posix, meta in files.items():
        full = Path(project_dir) / rel_posix
        if not full.is_file():
            missing.append(rel_posix)
            continue
        actual = sha256_file(full)
        if actual != meta["sha256"]:
            mismatches.append({
                "path": rel_posix,
                "expected_sha256": meta["sha256"],
                "actual_sha256": actual,
            })
    result = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_file": relative_posix(bpath, project_dir),
        "protected_file_count": len(files),
        "missing_count": len(missing),
        "mismatch_count": len(mismatches),
        "all_intact": (len(missing) == 0 and len(mismatches) == 0),
        "missing": missing[:20],
        "mismatches": mismatches[:20],
    }
    if not result["all_intact"]:
        raise RuntimeError(f"Intégrité historique compromise : {result}")
    return result


def _classify_manifest_entry(rel_posix: str) -> tuple[str, str, str]:
    """Return (role, provenance, scientific_scope) for a file under results/b1_finalisation."""
    p = rel_posix
    if "historical_integrity_baseline.json" in p:
        return ("historical_sha256_baseline", "phase_a_integrity_audit", "all_protected_historical_artifacts")
    if "latifa_retrieved_files_manifest.json" in p:
        return ("latifa_retrieval_manifest", "latifa_audit_f802bbb", "retrieved_b1_artifacts")
    if "frozen_scientific_protocol.json" in p:
        return ("frozen_scientific_protocol", "phase_c_preflight_freeze", "all_16_configurations")
    if "/bank_audit/" in p:
        return ("memory_bank_audit", "phase_a_bank_audit", "reference_memory_banks")
    if "/smoke_test/" in p:
        return ("non_test_smoke_validation", "phase_a_smoke_test", "non_test_target_b3")
    if "/calibration/" in p:
        if "/checkpoints/" in p:
            return ("calibration_checkpoint", "phase_c_b1_shared_calibration", "target_b3_single_condition")
        if "source_threshold" in p or "calibration_source_scores" in p:
            return ("b1_source_calibration", "phase_c_b1_source_calibration", "calibration_source_neutral")
        return ("b1_conformal_calibration", "phase_c_b1_shared_calibration", "target_b3_25_conditions")
    if "/test_eval/" in p:
        if "/checkpoints/" in p:
            return ("test_evaluation_checkpoint", "phase_c_b1_shared_test_eval", "test_single_condition")
        if "variant_aligned" in p:
            return ("secondary_variant_aligned_source_eval", "phase_c_b1_shared_test_eval", "all_conditions_secondary_threshold")
        return ("b1_eight_methods_test_eval", "phase_c_b1_shared_test_eval", "all_conditions_25")
    if "/sixteen_methods/" in p:
        if "latifa_reproduction" in p:
            return ("latifa_reproduction_cross_check", "phase_c_reproduction_vs_latifa_f802bbb", "all_conditions_25")
        if "secondary_variant_aligned" in p:
            return ("secondary_threshold_sensitivity", "phase_c_16_methods_consolidation", "all_3_scopes_secondary")
        return ("sixteen_methods_consolidation", "phase_c_16_methods_consolidation_and_historical_vanilla", "all_3_scopes")
    if "/ablations/" in p:
        return ("factorial_ablation_and_interactions", "phase_c_factorial_ablation", "all_3_scopes")
    if "/statistical_validation/" in p:
        return ("paired_clustered_bootstrap_B5000", "phase_c_bootstrap_fixed_thresholds", "all_3_scopes")
    if "/extended_b3_analysis/" in p:
        return ("b1_extended_b3_empirical_analysis", "phase_c_offline_b1_scores_reuse", "photometric_shifts_and_25x25_drift")
    if "/figures/" in p:
        if p.endswith(".json"):
            return ("figures_metadata_registry", "phase_c_figure_generation", "publication_figures_300dpi")
        return ("publication_figure_300dpi", "phase_c_figure_generation", "photometric_shifts_and_all_conditions")
    if "/global_summary/" in p:
        return ("global_execution_and_integrity_summary", "phase_c_orchestrator", "phase_c_global")
    return ("b1_finalisation_artifact", "phase_c_b1_finalisation", "unspecified")


def verify_rfc8259_json_tree(root_dir: Path) -> dict:
    """Verify every .json file under root_dir strictly parses under RFC 8259 (no NaN/Infinity)."""
    checked = 0
    invalid = []
    for path in sorted(Path(root_dir).rglob("*.json")):
        checked += 1
        try:
            text = path.read_text(encoding="utf-8")
            parsed = json.loads(
                text,
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 constant: {c}")),
            )
            json.dumps(parsed, allow_nan=False)
        except Exception as exc:
            invalid.append({"path": relative_posix(path), "error": str(exc)})
    if invalid:
        raise ValueError(f"JSON non conformes RFC 8259 détectés : {invalid[:10]}")
    return {"json_files_checked": checked, "invalid_count": 0, "all_rfc8259_valid": True}


def build_global_manifest(root_dir: Path = RESULTS_DIR / "b1_finalisation") -> dict:
    """Generate an RFC-8259 global manifest of all files under results/b1_finalisation."""
    root = Path(root_dir)
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            rel = relative_posix(path)
            role, provenance, scope = _classify_manifest_entry(rel)
            entries.append({
                "path": rel,
                "role": role,
                "format": path.suffix.lower().lstrip(".") or "unknown",
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "provenance": provenance,
                "scientific_scope": scope,
            })
    manifest = {
        "schema_version": 2,
        "project": "LightShift-PatchCore V2 — B1 Finalisation & 16-Method Evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "root_directory": relative_posix(root),
        "total_files": len(entries),
        "total_size_mib": round(sum(e["size_bytes"] for e in entries) / 1024**2, 3),
        "files": entries,
    }
    atomic_write_json(root / "manifest.json", manifest)
    return manifest


def run_full_phase_c(
    *,
    categories: tuple[str, ...] = tuple(CATEGORIES),
    source_stats_mode: str = "original_reference",
    b2_source_threshold_mode: str = "shared_b1_source",
    bootstrap_reps: int = DEFAULT_BOOT_REPS,
    run_extended_b3: bool = True,
) -> dict:
    """Execute authorized Phase C end-to-end with pre/post integrity checks."""
    t0 = perf_counter()
    res_start = capture_system_resources()
    step_timings: dict[str, float] = {}
    base_out = RESULTS_DIR / "b1_finalisation"

    # Preflight 1: Historical SHA-256 verification
    ts = perf_counter()
    pre_check = verify_historical_sha256_baseline()
    step_timings["preflight_sha256_s"] = round(perf_counter() - ts, 3)
    print(f"[Preflight] Verified {pre_check['protected_file_count']} historical files intact.")

    # Preflight 2: Freeze scientific protocol BEFORE accessing any test data
    ts = perf_counter()
    protocol = freeze_scientific_protocol(
        source_stats_mode=source_stats_mode,
        b2_source_threshold_mode=b2_source_threshold_mode,
        bootstrap_reps=bootstrap_reps,
        output_path=base_out / "frozen_scientific_protocol.json",
    )
    step_timings["freeze_protocol_s"] = round(perf_counter() - ts, 3)
    print("[Preflight] Scientific protocol frozen (test_data_accessed_at_freeze=False).")

    extractor = load_feature_extractor()

    # Step 1: Calibration (source thresholds + target_b3 conformal thresholds)
    ts = perf_counter()
    cal_cnn_passes_source = 0
    cal_cnn_passes_b3_fresh = 0
    cal_cnn_passes_b3_reused = 0
    for cat in categories:
        print(f"\n=== STEP 1: B1 SHARED CALIBRATION ({cat.upper()}) ===")
        cal_res = run_b1_shared_conformal_calibration(
            cat,
            source_stats_mode=source_stats_mode,
            feature_extractor=extractor,
            progress=True,
        )
        cal_cnn_passes_source += int(cal_res["config"]["n_calibration_source"])
        n_b3_cat = int(cal_res["config"]["n_target_b3"])
        cal_cnn_passes_b3_fresh += int(cal_res["config"]["fresh_conditions_computed"]) * n_b3_cat
        cal_cnn_passes_b3_reused += int(cal_res["config"]["reused_checkpoint_conditions"]) * n_b3_cat
    step_timings["step1_calibration_s"] = round(perf_counter() - ts, 2)

    # Mid-run SHA-256 check after calibration (before test evaluation)
    mid_check = verify_historical_sha256_baseline()
    print(f"[Mid-run] Historical SHA-256 intact ({mid_check['protected_file_count']} files).")

    # Step 2: Test evaluation for all 8 B1 configurations
    ts = perf_counter()
    test_cnn_passes_fresh = 0
    test_cnn_passes_reused = 0
    latency_frames = []
    for cat in categories:
        print(f"\n=== STEP 2: B1 SHARED TEST EVALUATION ({cat.upper()}) ===")
        ev_res = run_b1_category_test_evaluation(
            cat,
            source_stats_mode=source_stats_mode,
            b2_source_threshold_mode=b2_source_threshold_mode,
            feature_extractor=extractor,
            progress=True,
        )
        lat_df = ev_res["latency"]
        latency_frames.append(lat_df)
        n_test_cat = int(ev_res["config"]["n_test_images"])
        test_cnn_passes_fresh += int((~lat_df["reused_checkpoint"]).sum()) * n_test_cat
        test_cnn_passes_reused += int(lat_df["reused_checkpoint"].sum()) * n_test_cat
    all_latency_df = pd.concat(latency_frames, ignore_index=True) if latency_frames else None
    step_timings["step2_test_eval_s"] = round(perf_counter() - ts, 2)

    # Step 3: Consolidate 16 configurations (8 historical Vanilla + 8 new B1)
    ts = perf_counter()
    print("\n=== STEP 3: CONSOLIDATING 16 CONFIGURATIONS ===")
    consolidated = consolidate_sixteen_methods(source_stats_mode=source_stats_mode)
    step_timings["step3_consolidation_s"] = round(perf_counter() - ts, 2)

    # Step 4: Factorial ablations
    ts = perf_counter()
    print("\n=== STEP 4: FACTORIAL ABLATIONS ===")
    ablations = compute_factorial_ablations(
        consolidated["summary_global"],
        consolidated["summary_by_category"],
        output_dir=base_out / "ablations",
    )
    step_timings["step4_ablations_s"] = round(perf_counter() - ts, 2)

    # Step 5: Paired clustered stratified bootstrap (B=5,000)
    ts = perf_counter()
    print(f"\n=== STEP 5: PAIRED CLUSTERED BOOTSTRAP (B={bootstrap_reps}) ===")
    boot = run_sixteen_method_bootstrap(
        consolidated["predictions_long"],
        output_dir=base_out / "statistical_validation",
        n_replicates=bootstrap_reps,
    )
    step_timings["step5_bootstrap_s"] = round(perf_counter() - ts, 2)

    # Step 6: Selective B3 Extended empirical reuse on B1 scores
    ts = perf_counter()
    ext_res = None
    if run_extended_b3:
        print("\n=== STEP 6: B1 EXTENDED B3 EMPIRICAL ANALYSIS ===")
        ext_res = run_b1_extended_b3_empirical_analysis(
            b1_cal_root=base_out / "calibration" / source_stats_mode,
            b1_eval_root=base_out / "test_eval" / source_stats_mode,
            output_dir=base_out / "extended_b3_analysis",
        )
    step_timings["step6_extended_b3_s"] = round(perf_counter() - ts, 2)

    # Step 7: Publication figures (15 figures at 300 dpi + metadata)
    ts = perf_counter()
    print("\n=== STEP 7: GENERATING 300-DPI FIGURES ===")
    figs = generate_sixteen_method_figures(
        consolidated["summary_global"],
        consolidated["summary_by_category"],
        consolidated["summary_by_family"],
        consolidated["summary_by_severity"],
        consolidated["metrics_by_condition"],
        boot["contrasts"],
        figures_dir=base_out / "global_summary" / "figures",
        ablations_df=ablations["ablations"],
        budgets_df=consolidated["budgets"],
        latency_df=all_latency_df,
        b1_ext_res=ext_res,
        bootstrap_interactions=boot["interactions"],
    )
    step_timings["step7_figures_s"] = round(perf_counter() - ts, 2)
    print(f"Generated {len(figs)} figures.")

    # Step 8: Post-flight historical integrity check + execution summary + RFC8259 check + global manifest
    ts = perf_counter()
    post_check = verify_historical_sha256_baseline()
    atomic_write_json(base_out / "global_summary" / "post_run_integrity_check.json", post_check)
    res_end = capture_system_resources()
    elapsed = perf_counter() - t0
    step_timings["post_integrity_s"] = round(perf_counter() - ts, 3)

    cnn_passes_total_fresh = cal_cnn_passes_source + cal_cnn_passes_b3_fresh + test_cnn_passes_fresh
    cnn_passes_total_reused = cal_cnn_passes_b3_reused + test_cnn_passes_reused
    summary = {
        "schema_version": 2,
        "elapsed_seconds": round(elapsed, 2),
        "elapsed_minutes": round(elapsed / 60.0, 2),
        "step_timings_seconds": step_timings,
        "cnn_passes": {
            "calibration_source_fresh": cal_cnn_passes_source,
            "calibration_target_b3_fresh": cal_cnn_passes_b3_fresh,
            "calibration_target_b3_reused_checkpoints": cal_cnn_passes_b3_reused,
            "test_evaluation_fresh": test_cnn_passes_fresh,
            "test_evaluation_reused_checkpoints": test_cnn_passes_reused,
            "total_fresh_cnn_passes": cnn_passes_total_fresh,
            "total_reused_cnn_passes": cnn_passes_total_reused,
            "total_logical_image_conditions_covered": cnn_passes_total_fresh + cnn_passes_total_reused,
        },
        "resources_start": res_start,
        "resources_end": res_end,
        "source_stats_mode": source_stats_mode,
        "b2_source_threshold_mode": b2_source_threshold_mode,
        "bootstrap_reps": bootstrap_reps,
        "figures_generated": figs,
        "historical_integrity_verified": post_check["all_intact"],
        "protected_files_verified_count": post_check["protected_file_count"],
        "protocol_file": "results/b1_finalisation/frozen_scientific_protocol.json",
    }
    atomic_write_json(base_out / "global_summary" / "execution_summary.json", summary)

    # Verify RFC-8259 JSON conformance across all JSON artifacts and build final global manifest
    json_check = verify_rfc8259_json_tree(base_out)
    summary["rfc8259_json_check"] = json_check
    atomic_write_json(base_out / "global_summary" / "execution_summary.json", summary)

    manifest = build_global_manifest(base_out)
    summary["manifest_total_files"] = manifest["total_files"]
    summary["manifest_total_size_mib"] = manifest["total_size_mib"]
    atomic_write_json(base_out / "global_summary" / "execution_summary.json", summary)
    # Refresh manifest one final time so execution_summary.json hash matches exactly
    manifest = build_global_manifest(base_out)

    print(
        f"\n[DONE] Phase C completed in {elapsed:.1f}s ({elapsed/60.0:.2f} min) | "
        f"Fresh CNN passes: {cnn_passes_total_fresh} | "
        f"Manifest: {manifest['total_files']} files ({manifest['total_size_mib']} MiB)."
    )
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-stats-mode", choices=("original_reference", "b1_augmented_reference"), default="original_reference")
    parser.add_argument("--b2-source-threshold-mode", choices=("shared_b1_source", "variant_aligned_source"), default="shared_b1_source")
    parser.add_argument("--bootstrap-reps", type=int, default=DEFAULT_BOOT_REPS)
    parser.add_argument("--skip-extended-b3", action="store_true")
    args = parser.parse_args(argv)
    run_full_phase_c(
        source_stats_mode=args.source_stats_mode,
        b2_source_threshold_mode=args.b2_source_threshold_mode,
        bootstrap_reps=args.bootstrap_reps,
        run_extended_b3=not args.skip_extended_b3,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
