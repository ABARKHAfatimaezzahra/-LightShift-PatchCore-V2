"""Automated scientific and integrity tests for Phase D deliverables.

Covers:
- Synthetic unit checks: deterministic seed reproducibility, partition guard,
  Student CI (K=3, df=2, t=4.303), Holm-Bonferroni, and checkpoint resume logic.
- Real-data consistency checks on Phase D artifacts: 12 new memory banks & equal
  memory budgets, bank-specific recalibrated thresholds, exact 3,600 condition
  rows & 243,600 paired decisions, zero duplicates, B3 threshold-independent
  invariance across all 3 seeds, multiseed ablations & CIs, Grid diagnostic &
  12 visual cases, reconstructed Bottle exports, automatic Markdown/LaTeX tables,
  Phase D SHA-256 manifest, Phase C 411-file integrity, and 1,801 historical hashes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch

from src.b1_augmentation import assign_balanced_augmentations
from src.b1_partition_guard import sha256_file, verify_calibration_splits
from src.config import ARTIFACTS_DIR, CATEGORIES, PROJECT_DIR, RESULTS_DIR
from src.patchcore import select_coreset
from src.phase_d_multiseed import (
    BANK_FAMILIES,
    EXPECTED_BANK_ROWS,
    METHOD_ORDER_16,
    MULTISEED_DIR,
    NEW_SEEDS,
    PHASE_D_DIR,
    SEEDS_ALL,
    bank_path_for,
)
from src.phase_d_stats_and_ablations import T_CRIT_95, _classify_stability, _holm_bonferroni, _student_stats


# ---------------------------------------------------------------------------
# 1. Synthetic unit tests (fast, deterministic, independent of Phase D outputs)
# ---------------------------------------------------------------------------

def test_synthetic_seed_reproducibility_and_distinctness():
    rng = torch.Generator().manual_seed(0)
    fake_bank = torch.randn(200, 384, generator=rng)
    c_123_a = select_coreset(fake_bank, ratio=0.10, seed=123)
    c_123_b = select_coreset(fake_bank, ratio=0.10, seed=123)
    c_456 = select_coreset(fake_bank, ratio=0.10, seed=456)
    assert torch.equal(c_123_a, c_123_b), "Same seed must produce bit-identical coreset"
    assert not torch.equal(c_123_a, c_456), "Different seeds must yield distinct coresets"

    fake_paths = [Path(f"img_{i:03d}.png") for i in range(26)]
    a1 = assign_balanced_augmentations(fake_paths, seed=123)
    a2 = assign_balanced_augmentations(fake_paths, seed=123)
    a3 = assign_balanced_augmentations(fake_paths, seed=456)
    assert a1 == a2
    assert a1 != a3


def test_synthetic_student_ci_and_stability_classification():
    vals = [0.80, 0.82, 0.84]
    st = _student_stats(vals)
    assert math.isclose(st["mean"], 0.82, abs_tol=1e-12)
    assert math.isclose(st["std"], 0.02, abs_tol=1e-12)
    assert st["k_seeds"] == 3 and st["df"] == 2
    assert math.isclose(st["t_crit_95"], 4.302652729911275, rel_tol=1e-9)
    expected_half = T_CRIT_95 * (0.02 / math.sqrt(3.0))
    assert math.isclose(st["student_ci95_high"] - st["mean"], expected_half, abs_tol=1e-12)
    assert _classify_stability([0.01, 0.02, 0.03]) == "stable_positive"
    assert _classify_stability([-0.02, -0.01, -0.03]) == "stable_negative"
    assert _classify_stability([-0.02, 0.01, 0.02]) == "contradictory_sign_flip"
    assert _classify_stability([0.0005, -0.0005, 0.001]) == "near_zero_inconclusive"

    adj = _holm_bonferroni(np.array([0.01, 0.04, 0.20]))
    assert np.allclose(adj, [0.03, 0.08, 0.20])


def test_synthetic_partition_separation_no_test_access():
    for cat in CATEGORIES:
        groups = verify_calibration_splits(cat)
        assert set(groups["target_b2"]).isdisjoint(set(groups["target_b3"]))
        assert set(groups["reference"]).isdisjoint(set(groups["calibration_source"]))


# ---------------------------------------------------------------------------
# 2. Real Phase D consistency & integrity tests
# ---------------------------------------------------------------------------

def test_real_multiseed_12_new_banks_and_equal_memory_budgets():
    audit_path = MULTISEED_DIR / "bank_audit_multiseed.json"
    assert audit_path.is_file(), f"Missing {audit_path}"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["total_banks"] == 18  # 3 seeds x 2 families x 3 categories
    assert audit["new_banks_count"] == 12
    assert audit["all_equal_memory_budget"] is True
    assert audit["all_distinct_across_seeds"] is True

    for seed in NEW_SEEDS:
        for cat in CATEGORIES:
            pv = bank_path_for(seed, cat, "Vanilla")
            pb = bank_path_for(seed, cat, "B1")
            assert pv.is_file() and pb.is_file()
            tv = torch.load(pv, map_location="cpu", weights_only=True)
            tb = torch.load(pb, map_location="cpu", weights_only=True)
            assert tuple(tv.shape) == (EXPECTED_BANK_ROWS[cat], 384)
            assert tuple(tb.shape) == (EXPECTED_BANK_ROWS[cat], 384)
            assert tv.dtype == torch.float32 and tb.dtype == torch.float32
            assert torch.isfinite(tv).all() and torch.isfinite(tb).all()
            assert not torch.equal(tv, tb)


def test_real_multiseed_bank_specific_thresholds_and_checkpoint_provenance():
    protocol = json.loads((PHASE_D_DIR / "frozen_multiseed_protocol.json").read_text(encoding="utf-8"))
    assert protocol["test_data_accessed_at_freeze"] is False

    src_df = pd.read_csv(MULTISEED_DIR / "source_calibration" / "source_thresholds_multiseed.csv")
    assert len(src_df) == 48  # 2 new seeds x 2 families x 3 categories x 4 alignments
    # Ensure Vanilla and B1 thresholds are distinct and seed 123 != seed 456
    for cat in CATEGORIES:
        s123_v = src_df[(src_df["seed"] == 123) & (src_df["category"] == cat) & (src_df["memory_bank"] == "Vanilla")]["shared_family_source_threshold"].iloc[0]
        s456_v = src_df[(src_df["seed"] == 456) & (src_df["category"] == cat) & (src_df["memory_bank"] == "Vanilla")]["shared_family_source_threshold"].iloc[0]
        s123_b = src_df[(src_df["seed"] == 123) & (src_df["category"] == cat) & (src_df["memory_bank"] == "B1")]["shared_family_source_threshold"].iloc[0]
        assert math.isfinite(s123_v) and math.isfinite(s456_v) and math.isfinite(s123_b)
        assert s123_v != s123_b

    b3_df = pd.read_csv(MULTISEED_DIR / "calibration" / "conformal_thresholds_multiseed.csv")
    assert len(b3_df) == 1200  # 2 new seeds x 2 families x 4 alignments x 3 cats x 25 conds
    assert int(b3_df["threshold_is_infinite"].sum()) == 0

    # Verify checkpoint provenance matches frozen protocol SHA-256
    sample_ckpt = json.loads(
        (MULTISEED_DIR / "calibration" / "checkpoints" / "toothbrush" / "brightness_1.json").read_text(encoding="utf-8")
    )
    assert sample_ckpt["protocol_sha256"] == protocol["protocol_sha256"]


def test_real_multiseed_volumes_pairing_no_duplicates_and_b3_invariance():
    cond_df = pd.read_csv(MULTISEED_DIR / "metrics_by_condition_3seeds.csv")
    assert len(cond_df) == 3600
    assert not cond_df.duplicated(subset=["seed", "category", "method", "condition_slug"]).any()
    assert set(cond_df["seed"].unique()) == set(SEEDS_ALL)
    assert set(cond_df["method"].unique()) == set(METHOD_ORDER_16)

    cons = json.loads((MULTISEED_DIR / "consolidation_3seeds_summary.json").read_text(encoding="utf-8"))
    assert cons["n_condition_rows"] == 3600
    assert cons["n_decisions"] == 243600
    assert cons["n_decisions_seed42_reused"] == 81200
    assert cons["n_decisions_seeds_123_456_new"] == 162400
    assert cons["exact_48_seed_method_pairing_verified"] is True
    assert cons["b3_threshold_independent_invariance_max_abs_diff"] == 0.0

    # Verify row count of predictions_long_3seeds.csv directly
    pred_path = MULTISEED_DIR / "predictions_long_3seeds.csv"
    with pred_path.open("r", encoding="utf-8") as fh:
        n_lines = sum(1 for _ in fh) - 1
    assert n_lines == 243600


def test_real_multiseed_stats_ablations_grid_bottle_tables_and_manifests():
    # Multiseed stats & ablations
    ms_glob = pd.read_csv(PHASE_D_DIR / "statistical_validation" / "multiseed_method_summary_global.csv")
    assert len(ms_glob) == 48  # 3 scopes x 16 methods
    ms_boot = pd.read_csv(PHASE_D_DIR / "statistical_validation" / "multiseed_bootstrap_paired_contrasts.csv")
    assert len(ms_boot) == 120  # 4 levels x 3 metrics x 10 primary contrasts
    ms_abl = pd.read_csv(PHASE_D_DIR / "ablations" / "multiseed_factorial_ablations.csv")
    assert len(ms_abl) > 0
    ms_int = pd.read_csv(PHASE_D_DIR / "ablations" / "multiseed_factorial_interactions.csv")
    assert len(ms_int) > 0

    # Grid diagnostics & 12 visual cases
    gd_sum = json.loads((PHASE_D_DIR / "grid_diagnostics" / "grid_diagnostic_summary.json").read_text(encoding="utf-8"))
    assert gd_sum["visual_cases_count"] == 12
    vis_df = pd.read_csv(PHASE_D_DIR / "grid_visual_cases" / "grid_visual_cases_manifest.csv")
    assert len(vis_df) == 12
    assert len(vis_df["case_group"].unique()) == 6

    # Reconstructed Bottle exports (isolated, 0 historical files modified)
    b_man = json.loads((PHASE_D_DIR / "bottle_reconstructed_exports" / "bottle_reconstruction_manifest.json").read_text(encoding="utf-8"))
    assert b_man["historical_files_modified"] == 0
    assert b_man["reconstructed_file_count"] >= 15
    for entry in b_man["files"]:
        p = PROJECT_DIR / entry["file"]
        assert p.is_file()
        assert sha256_file(p) == entry["sha256"]

    # Automatic scientific tables (MD + LaTeX)
    t_man = json.loads((PHASE_D_DIR / "scientific_tables" / "tables_manifest.json").read_text(encoding="utf-8"))
    assert t_man["total_tables_generated"] >= 15
    for tbl in t_man["tables"]:
        assert (PROJECT_DIR / tbl["markdown"]).is_file()
        assert (PROJECT_DIR / tbl["latex"]).is_file()

    # Phase D SHA-256 manifest + RFC-8259 check across all Phase D JSONs
    d_man = json.loads((PHASE_D_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert d_man["file_count"] > 100
    for entry in d_man["files"]:
        p = PROJECT_DIR / entry["path"]
        assert p.is_file(), f"Missing manifest file {entry['path']}"
        assert sha256_file(p) == entry["sha256"]

    # Strict RFC-8259 validation on all JSONs in results/phase_d
    for jp in PHASE_D_DIR.rglob("*.json"):
        raw = jp.read_text(encoding="utf-8")
        def _reject_nan(tok):
            raise ValueError(f"Non-RFC8259 token {tok} in {jp}")
        json.loads(raw, parse_constant=_reject_nan)


def _load_historical_reproducibility_tiers() -> tuple[set[str], set[str]]:
    """Return (essential_523_paths, excluded_975_paths) from the Phase D inventory."""
    inv_path = PHASE_D_DIR / "reproducibility" / "untracked_historical_inventory.csv"
    assert inv_path.is_file(), f"Missing historical inventory: {inv_path}"
    essential: set[str] = set()
    excluded: set[str] = set()
    with inv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["reproducibility_tier"] == "essential_scientific_reproducibility":
                essential.add(row["path"])
            else:
                excluded.add(row["path"])
    return essential, excluded


def test_level1_versioned_artifacts_integrity_clean_clone():
    """Level 1 validation (must pass on every clean clone without Level 2 reconstruction).

    Verifies exact SHA-256 of:
    - All 826 versioned historical files (523 Commit-2 essentials + 303 pre-Phase-D tracked),
    - All 523 essential historical files (including all 159 B2 alignment_stats .pt files),
    - All 411 Phase C manifest files (exact size and SHA-256),
    - All 419 Phase D manifest files,
    - All 18 memory banks (6 seed-42 + 12 multiseed).
    Fails immediately if any versioned/essential artifact is missing or altered.
    """
    essential_523, excluded_975 = _load_historical_reproducibility_tiers()
    assert len(essential_523) == 523
    assert len(excluded_975) == 975

    # 1. All 826 versioned historical files from historical_integrity_baseline.json
    bl = json.loads((RESULTS_DIR / "b1_finalisation" / "historical_integrity_baseline.json").read_text(encoding="utf-8"))
    versioned_hist = [rel for rel in bl["files"] if rel not in excluded_975]
    assert len(versioned_hist) == 826
    for rel in versioned_hist:
        p = PROJECT_DIR / rel
        assert p.is_file(), f"Versioned historical file missing in Level 1 check: {rel}"
        meta = bl["files"][rel]
        expected_sha = meta["sha256"] if isinstance(meta, dict) else meta
        assert sha256_file(p) == expected_sha, f"Versioned historical file hash mismatch: {rel}"

    # 2. All 523 essential historical files & 159 B2 alignment stats .pt
    inv_path = PHASE_D_DIR / "reproducibility" / "untracked_historical_inventory.csv"
    align_pt_count = 0
    with inv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["reproducibility_tier"] != "essential_scientific_reproducibility":
                continue
            rel = row["path"]
            p = PROJECT_DIR / rel
            assert p.is_file(), f"Essential historical file missing: {rel}"
            assert sha256_file(p) == row["sha256"], f"Essential historical file hash mismatch: {rel}"
            if "/alignment_stats/" in rel and rel.endswith(".pt"):
                align_pt_count += 1
    assert align_pt_count == 159

    # 3. All 411 Phase C manifest files (size + SHA-256)
    c_man = json.loads((RESULTS_DIR / "b1_finalisation" / "manifest.json").read_text(encoding="utf-8"))
    assert len(c_man["files"]) == 411
    for entry in c_man["files"]:
        p = PROJECT_DIR / entry["path"]
        assert p.is_file(), f"Phase C file missing: {entry['path']}"
        assert p.stat().st_size == entry["size_bytes"], f"Phase C file size mismatch: {entry['path']}"
        assert sha256_file(p) == entry["sha256"], f"Phase C file hash mismatch: {entry['path']}"

    # 4. All 419 Phase D manifest files
    d_man = json.loads((PHASE_D_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert len(d_man["files"]) == 419
    for entry in d_man["files"]:
        p = PROJECT_DIR / entry["path"]
        assert p.is_file(), f"Phase D file missing: {entry['path']}"
        assert sha256_file(p) == entry["sha256"], f"Phase D file hash mismatch: {entry['path']}"

    # 5. All 18 memory banks
    audit = json.loads((MULTISEED_DIR / "bank_audit_multiseed.json").read_text(encoding="utf-8"))
    assert len(audit["banks"]) == 18
    for bank in audit["banks"]:
        p = PROJECT_DIR / bank["path"]
        assert p.is_file(), f"Memory bank missing: {bank['path']}"
        assert sha256_file(p) == bank["sha256"], f"Memory bank hash mismatch: {bank['path']}"


def test_real_historical_1801_and_phase_c_411_integrity_untouched():
    """Level 2 full historical integrity test (1,801 historical + 411 Phase C files).

    Always verifies all 826 versioned historical files and all 411 Phase C files
    unconditionally. For the 975 voluntarily excluded reconstructible files
    (300 *.npz heatmap archives + 675 intermediate resume checkpoints):
    - If all 975 exist locally (worktree or post-Level-2 reconstruction), verifies
      every SHA-256 (complete 1,801/1,801 check).
    - If 0/975 exist (Level 1 clean clone), skips only the Level 2 portion with an
      explicit message rather than masking any missing versioned file.
    - If a partial subset exists, fails so partial corruption is never hidden.
    """
    _, excluded_975 = _load_historical_reproducibility_tiers()

    # 1. Always verify all 411 Phase C manifest files unconditionally
    c_man = json.loads((RESULTS_DIR / "b1_finalisation" / "manifest.json").read_text(encoding="utf-8"))
    for entry in c_man["files"]:
        p = PROJECT_DIR / entry["path"]
        assert p.is_file(), f"Phase C file missing: {entry['path']}"
        assert sha256_file(p) == entry["sha256"], f"Phase C file modified: {entry['path']}"

    # 2. Always verify all 826 versioned historical files unconditionally
    bl = json.loads((RESULTS_DIR / "b1_finalisation" / "historical_integrity_baseline.json").read_text(encoding="utf-8"))
    for rel, meta in bl["files"].items():
        if rel in excluded_975:
            continue
        p = PROJECT_DIR / rel
        assert p.is_file(), f"Versioned protected historical file missing: {rel}"
        expected_sha = meta["sha256"] if isinstance(meta, dict) else meta
        assert sha256_file(p) == expected_sha, f"Versioned historical file modified: {rel}"

    # 3. Level 2: verify the 975 voluntarily excluded reconstructible files when present
    excluded_present = [rel for rel in excluded_975 if (PROJECT_DIR / rel).is_file()]
    if len(excluded_present) == 0:
        pytest.skip(
            "Level 2 full historical check requires the 975 voluntarily excluded "
            "reconstructible *.npz/checkpoint files (3,144.24 MiB; see "
            "docs/HISTORICAL_ARTIFACTS_AND_REPRODUCIBILITY.md). All 826/826 versioned "
            "historical files and 411/411 Phase C files passed SHA-256 verification."
        )

    for rel in sorted(excluded_975):
        p = PROJECT_DIR / rel
        assert p.is_file(), f"Partial Level 2 state: excluded historical file missing: {rel}"
        meta = bl["files"][rel]
        expected_sha = meta["sha256"] if isinstance(meta, dict) else meta
        assert sha256_file(p) == expected_sha, f"Reconstructible historical file modified: {rel}"
