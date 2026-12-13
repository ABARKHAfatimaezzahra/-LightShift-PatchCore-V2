"""Phase D — Full 3-seed (42, 123, 456) 16-configuration multiseed pipeline.

Reuses the frozen Phase C seed=42 results without recalculation, builds 12 new
memory banks (seeds 123 & 456 x Vanilla/B1 x bottle/grid/toothbrush) in isolated
paths under ``artifacts/multiseed/``, recalibrates source and split-conformal B3
thresholds with zero test-tree leakage, evaluates all 16 configurations using
shared CNN extraction and bit-exact batched k-NN, and consolidates all 243,600
image-condition-method-seed decisions across the 3 experimental scopes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

from src.b1_augmentation import B1_AUGMENTATION_OPTIONS, assign_balanced_augmentations
from src.b1_memory_bank import B1_CORESET_RATIO, FEATURE_DIM
from src.b1_partition_guard import sha256_file, verify_calibration_splits, verify_test_splits
from src.b1_patchcore import build_invariant_memory_bank
from src.b1_source_calibration import (
    all_conditions,
    atomic_write_csv,
    atomic_write_json,
    load_b2_alignment_bundle,
)
from src.b2_alignment import align_coral, align_features, align_features_b2b
from src.b3_calibration import conformal_order_rank, conformal_threshold, json_safe_threshold
from src.b3_evaluation import _severity_lookup
from src.b3_pipeline import _condition_slug
from src.config import ALPHA, ARTIFACTS_DIR, CATEGORIES, CORESET_RATIO, DATA_DIR, PROJECT_DIR, RESULTS_DIR
from src.lighting_shift import TRANSFORMATIONS
from src.metrics import (
    compute_classification_metrics,
    compute_image_metrics,
    compute_pixel_metrics,
    load_ground_truth,
)
from src.patchcore import (
    BATCH_SIZE,
    PATCH_GRID,
    build_memory_bank,
    create_anomaly_map,
    extract_features,
    features_to_patches,
    load_feature_extractor,
    select_coreset,
)
from src.preprocessing import load_image, preprocess_image

SEEDS_ALL = (42, 123, 456)
NEW_SEEDS = (123, 456)
BANK_FAMILIES = ("Vanilla", "B1")
ALIGNMENTS = ("None", "B2-A", "B2-B", "B2-C")
ALIGNMENT_KEYS = {"None": "none", "B2-A": "b2_a", "B2-B": "b2_b", "B2-C": "b2_c"}
EXPECTED_BANK_ROWS = {"bottle": 7761, "grid": 12073, "toothbrush": 2038}

PHASE_C_DIR = RESULTS_DIR / "b1_finalisation"
PHASE_D_DIR = RESULTS_DIR / "phase_d"
MULTISEED_DIR = PHASE_D_DIR / "multiseed"
MULTISEED_ARTIFACTS_DIR = ARTIFACTS_DIR / "multiseed"

METHOD_ORDER_16 = (
    "Vanilla",
    "Vanilla+B2-A",
    "Vanilla+B2-B",
    "Vanilla+B2-C",
    "Vanilla+B3",
    "Vanilla+B2-A+B3",
    "Vanilla+B2-B+B3",
    "Vanilla+B2-C+B3",
    "B1",
    "B1+B2-A",
    "B1+B2-B",
    "B1+B2-C",
    "B1+B3",
    "B1+B2-A+B3",
    "B1+B2-B+B3",
    "B1+B2-C+B3",
)


def _method_name(bank_family: str, alignment: str, uses_b3: bool) -> str:
    base = bank_family if alignment == "None" else f"{bank_family}+{alignment}"
    return f"{base}+B3" if uses_b3 else base


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rss_mib() -> float | None:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


def _disk_free_gb() -> float:
    return round(shutil.disk_usage(PROJECT_DIR).free / (1024 ** 3), 2)


def _atomic_torch_save(tensor: torch.Tensor, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
        torch.save(tensor, tmp_path)
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing bank: {target}")
        os.rename(tmp_path, target)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def bank_path_for(seed: int, category: str, bank_family: str) -> Path:
    category = category.lower()
    fam = bank_family.lower()
    if seed == 42:
        if fam == "vanilla":
            return ARTIFACTS_DIR / f"{category}_memory_bank.pt"
        return ARTIFACTS_DIR / f"{category}_memory_bank_b1.pt"
    return MULTISEED_ARTIFACTS_DIR / f"seed_{seed}" / f"{category}_memory_bank_{fam}.pt"


def freeze_multiseed_protocol(out_dir: Path = PHASE_D_DIR) -> dict:
    """Save and freeze the complete Phase D multiseed protocol before any test access."""
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = out_dir / "frozen_multiseed_protocol.json"
    if protocol_path.is_file():
        return json.loads(protocol_path.read_text(encoding="utf-8"))

    splits_sha = {
        cat: sha256_file(ARTIFACTS_DIR / f"{cat}_splits.csv")
        for cat in CATEGORIES
    }
    seed42_banks_sha = {
        f"{cat}_{fam.lower()}": sha256_file(bank_path_for(42, cat, fam))
        for cat in CATEGORIES
        for fam in BANK_FAMILIES
    }
    payload = {
        "schema_version": 1,
        "phase": "Phase_D_Multiseed_Option_A_Complete",
        "frozen_at_utc": _utc_now(),
        "test_data_accessed_at_freeze": False,
        "phase_c_reference_commit": "8ad952098ed4ffb85706d50a1cdff0728a16c23b",
        "seeds": list(SEEDS_ALL),
        "reused_seed": 42,
        "new_seeds": list(NEW_SEEDS),
        "categories": list(CATEGORIES),
        "bank_families": list(BANK_FAMILIES),
        "alignments": list(ALIGNMENTS),
        "methods_16": list(METHOD_ORDER_16),
        "source_stats_mode": "original_reference",
        "b2_source_threshold_mode": "shared_family_source",
        "alpha": float(ALPHA),
        "conformal_rule": "k = ceil((n+1)*(1-alpha)); +inf if k > n; strict score > threshold",
        "memory_budgets_rows": dict(EXPECTED_BANK_ROWS),
        "feature_dim": FEATURE_DIM,
        "backbone": "ResNet18 (layer2 + layer3, ImageNet pretrained, frozen)",
        "stochastic_components_varying_by_seed": [
            "Gaussian random projection matrix (384 x 32): torch.Generator().manual_seed(seed)",
            "Greedy coreset initial index: np.random.default_rng(seed).integers(0, n)",
            "B1 balanced photometric augmentation assignment & shuffle: random.Random(seed)",
        ],
        "fixed_invariants": [
            "Exact same 5 disjoint train partitions (artifacts/*_splits.csv)",
            "Exact same test images (203) and 25 photometric conditions",
            "Exact same ResNet18 frozen backbone, layer2+layer3, Resize(224,224), ImageNet norm",
            "Exact same memory budgets (7761/12073/2038 x 384 float32) and target budgets",
            "Exact same 159 historical B2 alignment statistics (original_reference, independent of memory banks)",
            "Exact same 1-NN brute Euclidean scoring, metric definitions, and 3-scope aggregations",
        ],
        "expected_volumes": {
            "n_seeds": 3,
            "n_methods_per_seed": 16,
            "n_seed_method_pairs": 48,
            "n_condition_rows_total": 3600,
            "n_decisions_total": 243600,
            "n_decisions_reused_seed42": 81200,
            "n_decisions_new_seeds_123_456": 162400,
        },
        "splits_sha256": splits_sha,
        "seed42_banks_sha256": seed42_banks_sha,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    payload["protocol_sha256"] = hashlib.sha256(canonical).hexdigest()
    atomic_write_json(protocol_path, payload)
    return payload


def _audit_bank_tensor(bank: torch.Tensor, expected_rows: int) -> dict:
    if bank.ndim != 2 or tuple(bank.shape) != (expected_rows, FEATURE_DIM):
        raise ValueError(f"Unexpected bank shape {tuple(bank.shape)} != ({expected_rows}, {FEATURE_DIM})")
    if bank.dtype != torch.float32:
        raise TypeError(f"Unexpected bank dtype {bank.dtype}")
    if not torch.isfinite(bank).all():
        raise ValueError("Non-finite values detected in memory bank")
    arr = bank.numpy()
    unique_rows = int(len(np.unique(arr, axis=0)))
    mib = float(bank.element_size() * bank.nelement() / (1024 * 1024))
    return {
        "rows": int(bank.shape[0]),
        "dim": int(bank.shape[1]),
        "dtype": str(bank.dtype),
        "all_finite": True,
        "unique_rows": unique_rows,
        "memory_mib": round(mib, 4),
        "norm_mean": round(float(np.linalg.norm(arr, axis=1).mean()), 6),
        "norm_std": round(float(np.linalg.norm(arr, axis=1).std()), 6),
    }


def build_multiseed_banks(feature_extractor=None) -> dict:
    """Build and audit the 12 new memory banks (seeds 123 & 456) without touching historical banks."""
    MULTISEED_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = MULTISEED_DIR / "bank_audit_multiseed.json"
    if feature_extractor is None:
        feature_extractor = load_feature_extractor()

    records: list[dict] = []
    total_build_s = 0.0
    total_ref_cnn_passes = 0

    for category in CATEGORIES:
        splits = verify_calibration_splits(category)
        ref_paths = splits["reference"]
        expected_rows = EXPECTED_BANK_ROWS[category]

        # Extract deterministic Vanilla full_bank ONCE per category if any new Vanilla bank is missing
        vanilla_missing = any(
            not bank_path_for(s, category, "Vanilla").is_file() for s in NEW_SEEDS
        )
        full_vanilla_bank = None
        vanilla_extract_s = 0.0
        if vanilla_missing:
            t0 = perf_counter()
            full_vanilla_bank = build_memory_bank(ref_paths, feature_extractor, batch_size=BATCH_SIZE)
            vanilla_extract_s = perf_counter() - t0
            total_ref_cnn_passes += len(ref_paths)
            print(f"[Banks] Extracted full Vanilla reference patches for {category}: {tuple(full_vanilla_bank.shape)} in {vanilla_extract_s:.1f}s", flush=True)

        # Record seed=42 reference banks (verified read-only)
        for fam in BANK_FAMILIES:
            p42 = bank_path_for(42, category, fam)
            b42 = torch.load(p42, map_location="cpu", weights_only=True)
            info = _audit_bank_tensor(b42, expected_rows)
            records.append({
                "seed": 42,
                "category": category,
                "bank_family": fam,
                "path": p42.relative_to(PROJECT_DIR).as_posix(),
                "status": "reused_historical_seed42",
                "n_reference_images": len(ref_paths),
                "candidate_patches": len(ref_paths) * PATCH_GRID[0] * PATCH_GRID[1] * (2 if fam == "B1" else 1),
                "coreset_ratio": B1_CORESET_RATIO if fam == "B1" else CORESET_RATIO,
                "sha256": sha256_file(p42),
                "build_seconds": 0.0,
                "rss_mib": _rss_mib(),
                **info,
            })

        # Build new seeds 123 and 456
        for seed in NEW_SEEDS:
            # --- Vanilla ---
            vp = bank_path_for(seed, category, "Vanilla")
            if vp.is_file():
                vbank = torch.load(vp, map_location="cpu", weights_only=True)
                v_build_s = 0.0
                v_status = "loaded_existing_checkpoint"
            else:
                t0 = perf_counter()
                vbank = select_coreset(full_vanilla_bank, ratio=CORESET_RATIO, seed=seed).contiguous()
                _atomic_torch_save(vbank, vp)
                v_build_s = (perf_counter() - t0) + (vanilla_extract_s / len(NEW_SEEDS))
                total_build_s += v_build_s
                v_status = "built_new"
                print(f"[Banks] Built Vanilla seed={seed} {category} {tuple(vbank.shape)} in {v_build_s:.1f}s | RSS={_rss_mib()} MiB", flush=True)
            v_info = _audit_bank_tensor(vbank, expected_rows)
            records.append({
                "seed": seed,
                "category": category,
                "bank_family": "Vanilla",
                "path": vp.relative_to(PROJECT_DIR).as_posix(),
                "status": v_status,
                "n_reference_images": len(ref_paths),
                "candidate_patches": len(ref_paths) * PATCH_GRID[0] * PATCH_GRID[1],
                "coreset_ratio": CORESET_RATIO,
                "augmentation_strategy": "none",
                "sha256": sha256_file(vp),
                "build_seconds": round(v_build_s, 3),
                "rss_mib": _rss_mib(),
                **v_info,
            })

            # --- B1 ---
            bp = bank_path_for(seed, category, "B1")
            assignments = assign_balanced_augmentations(ref_paths, seed=seed, options=B1_AUGMENTATION_OPTIONS)
            aug_counts: dict[str, int] = {}
            for a in assignments:
                key = f"{a.transformation}({a.factor})"
                aug_counts[key] = aug_counts.get(key, 0) + 1
            if bp.is_file():
                bbank = torch.load(bp, map_location="cpu", weights_only=True)
                b_build_s = 0.0
                b_status = "loaded_existing_checkpoint"
            else:
                t0 = perf_counter()
                full_b1 = build_invariant_memory_bank(
                    ref_paths, feature_extractor, batch_size=BATCH_SIZE, seed=seed
                )
                total_ref_cnn_passes += 2 * len(ref_paths)
                bbank = select_coreset(full_b1, ratio=B1_CORESET_RATIO, seed=seed).contiguous()
                _atomic_torch_save(bbank, bp)
                b_build_s = perf_counter() - t0
                total_build_s += b_build_s
                b_status = "built_new"
                del full_b1
                print(f"[Banks] Built B1 seed={seed} {category} {tuple(bbank.shape)} in {b_build_s:.1f}s | RSS={_rss_mib()} MiB", flush=True)
            b_info = _audit_bank_tensor(bbank, expected_rows)
            if b_info["rows"] != v_info["rows"] or b_info["memory_mib"] != v_info["memory_mib"]:
                raise AssertionError(f"Budget mismatch Vanilla vs B1 for {category} seed={seed}")
            records.append({
                "seed": seed,
                "category": category,
                "bank_family": "B1",
                "path": bp.relative_to(PROJECT_DIR).as_posix(),
                "status": b_status,
                "n_reference_images": len(ref_paths),
                "candidate_patches": 2 * len(ref_paths) * PATCH_GRID[0] * PATCH_GRID[1],
                "coreset_ratio": B1_CORESET_RATIO,
                "augmentation_strategy": "balanced_10_moderate_options_in_memory",
                "augmentation_counts": aug_counts,
                "sha256": sha256_file(bp),
                "build_seconds": round(b_build_s, 3),
                "rss_mib": _rss_mib(),
                **b_info,
            })

        del full_vanilla_bank

    # Check pairwise distinctness across seeds (no identical bank across 42/123/456)
    by_cat_fam: dict[tuple[str, str], set[str]] = {}
    for rec in records:
        by_cat_fam.setdefault((rec["category"], rec["bank_family"]), set()).add(rec["sha256"])
    all_distinct = all(len(v) == len(SEEDS_ALL) for v in by_cat_fam.values())
    if not all_distinct:
        raise AssertionError("Duplicate bank SHA-256 detected across seeds!")

    payload = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "total_banks": len(records),
        "new_banks_count": 12,
        "all_equal_memory_budget": True,
        "all_distinct_across_seeds": all_distinct,
        "total_new_bank_build_seconds": round(total_build_s, 3),
        "total_reference_cnn_passes": int(total_ref_cnn_passes),
        "disk_free_gb": _disk_free_gb(),
        "banks": records,
    }
    atomic_write_json(audit_path, payload)
    return payload


def _fit_knns_for_category(category: str) -> tuple[dict[tuple[int, str], NearestNeighbors], dict[str, str]]:
    knns: dict[tuple[int, str], NearestNeighbors] = {}
    shas: dict[str, str] = {}
    for seed in NEW_SEEDS:
        for fam in BANK_FAMILIES:
            p = bank_path_for(seed, category, fam)
            bank = torch.load(p, map_location="cpu", weights_only=True)
            knn = NearestNeighbors(n_neighbors=1, metric="euclidean", algorithm="brute", n_jobs=-1)
            knn.fit(bank.numpy())
            knns[(seed, fam)] = knn
            shas[f"seed_{seed}_{fam.lower()}"] = sha256_file(p)
    return knns, shas


@torch.inference_mode()
def _extract_aligned_patch_batches(
    images_pil: list,
    feature_extractor,
    align_bundle: dict,
) -> tuple[dict[str, np.ndarray], float]:
    """Run shared ResNet18 once per image and return stacked (N*784, 384) patch arrays per alignment."""
    n = len(images_pil)
    t0 = perf_counter()
    layer2_list = []
    layer3_list = []
    for start in range(0, n, BATCH_SIZE):
        batch = torch.stack([preprocess_image(img)[0] for img in images_pil[start:start + BATCH_SIZE]])
        feats = extract_features(batch, feature_extractor)
        layer2_list.append(feats["layer2"].cpu())
        layer3_list.append(feats["layer3"].cpu())
    cnn_s = perf_counter() - t0

    raw_feats = {
        "layer2": torch.cat(layer2_list, dim=0),
        "layer3": torch.cat(layer3_list, dim=0),
    }
    aligned_map = {
        "None": raw_feats,
        "B2-A": align_features(raw_feats, align_bundle["source_ab"], align_bundle["target_a"]),
        "B2-B": align_features_b2b(raw_feats, align_bundle["source_ab"]),
        "B2-C": align_coral(raw_feats, align_bundle["coral_params"]),
    }
    patch_arrays: dict[str, np.ndarray] = {}
    for alignment in ALIGNMENTS:
        patch_arrays[alignment] = features_to_patches(aligned_map[alignment]).numpy()
    return patch_arrays, cnn_s


def _batch_score_knns(
    patch_arrays: dict[str, np.ndarray],
    knns: dict[tuple[int, str], NearestNeighbors],
    n_images: int,
    return_patch_maps: bool = False,
) -> tuple[dict[tuple[int, str, str], np.ndarray], dict[tuple[int, str, str], np.ndarray] | None, float]:
    """Bit-exact batched sklearn 1-NN scoring for all 4 new banks x 4 alignments."""
    t0 = perf_counter()
    image_scores: dict[tuple[int, str, str], np.ndarray] = {}
    patch_maps: dict[tuple[int, str, str], np.ndarray] | None = {} if return_patch_maps else None
    n_patches = PATCH_GRID[0] * PATCH_GRID[1]
    for alignment in ALIGNMENTS:
        patches = patch_arrays[alignment]
        for (seed, fam), knn in knns.items():
            dists, _ = knn.kneighbors(patches)
            dists_2d = dists.reshape(n_images, n_patches)
            if not np.isfinite(dists_2d).all():
                raise ValueError(f"Non-finite k-NN score for seed={seed} fam={fam} align={alignment}")
            image_scores[(seed, fam, alignment)] = dists_2d.max(axis=1).astype(np.float64)
            if return_patch_maps and patch_maps is not None:
                patch_maps[(seed, fam, alignment)] = dists_2d.astype(np.float32)
    return image_scores, patch_maps, perf_counter() - t0


def run_multiseed_source_calibration(protocol: dict, feature_extractor=None) -> dict:
    """Recalibrate source thresholds (quantile 0.95 on calibration_source) for seeds 123 & 456."""
    out_dir = MULTISEED_DIR / "source_calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_json = out_dir / "source_thresholds_multiseed.json"
    summary_csv = out_dir / "source_thresholds_multiseed.csv"
    scores_csv = out_dir / "source_calibration_scores_multiseed.csv"

    if summary_json.is_file() and summary_csv.is_file() and scores_csv.is_file():
        existing = json.loads(summary_json.read_text(encoding="utf-8"))
        if existing.get("protocol_sha256") == protocol["protocol_sha256"]:
            print("[SourceCal] Reusing verified multiseed source calibration checkpoint.", flush=True)
            return existing

    if feature_extractor is None:
        feature_extractor = load_feature_extractor()

    t_start = perf_counter()
    score_rows: list[dict] = []
    thr_rows: list[dict] = []
    total_cnn_passes = 0

    for category in CATEGORIES:
        splits = verify_calibration_splits(category)
        cal_paths = splits["calibration_source"]
        images_pil = [load_image(p) for p in cal_paths]
        total_cnn_passes += len(images_pil)

        align_params = load_b2_alignment_bundle(category, "brightness_1", source_stats_mode="original_reference")
        knns, bank_shas = _fit_knns_for_category(category)
        patch_arrays, _ = _extract_aligned_patch_batches(images_pil, feature_extractor, align_params)
        img_scores, _, _ = _batch_score_knns(patch_arrays, knns, len(images_pil), return_patch_maps=False)

        for seed in NEW_SEEDS:
            for fam in BANK_FAMILIES:
                shared_scores = img_scores[(seed, fam, "None")]
                shared_thr = float(np.quantile(shared_scores, 1.0 - ALPHA))
                for alignment in ALIGNMENTS:
                    sc = img_scores[(seed, fam, alignment)]
                    var_thr = float(np.quantile(sc, 1.0 - ALPHA))
                    for path, val in zip(cal_paths, sc):
                        score_rows.append({
                            "seed": seed,
                            "category": category,
                            "memory_bank": fam,
                            "alignment": alignment,
                            "path": path.relative_to(PROJECT_DIR).as_posix(),
                            "score": float(val),
                        })
                    thr_rows.append({
                        "seed": seed,
                        "category": category,
                        "memory_bank": fam,
                        "alignment": alignment,
                        "method_no_b3": _method_name(fam, alignment, False),
                        "n_calibration_source": len(cal_paths),
                        "alpha": float(ALPHA),
                        "shared_family_source_threshold": shared_thr,
                        "variant_aligned_source_threshold": var_thr,
                        "bank_sha256": bank_shas[f"seed_{seed}_{fam.lower()}"],
                    })

    elapsed_s = perf_counter() - t_start
    atomic_write_csv(scores_csv, pd.DataFrame(score_rows))
    atomic_write_csv(summary_csv, pd.DataFrame(thr_rows))
    payload = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "protocol_sha256": protocol["protocol_sha256"],
        "source_stats_mode": "original_reference",
        "b2_source_threshold_mode": "shared_family_source",
        "n_images_total": total_cnn_passes,
        "elapsed_seconds": round(elapsed_s, 3),
        "thresholds": thr_rows,
    }
    atomic_write_json(summary_json, payload)
    print(f"[SourceCal] Completed {total_cnn_passes} source cal images across 4 new banks in {elapsed_s:.1f}s", flush=True)
    return payload


def run_multiseed_b3_calibration(protocol: dict, feature_extractor=None) -> dict:
    """Recalibrate conformal B3 thresholds on target_b3 (50/50/19 x 25 conds) for seeds 123 & 456."""
    cal_dir = MULTISEED_DIR / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    if feature_extractor is None:
        feature_extractor = load_feature_extractor()

    conditions = [(n, f, s) for n, f, _, s, _ in all_conditions()]
    t_start = perf_counter()
    total_cnn_passes = 0
    total_cnn_s = 0.0
    total_knn_s = 0.0
    reused_checkpoints = 0
    computed_checkpoints = 0

    all_thr_rows: list[dict] = []
    all_score_frames: list[pd.DataFrame] = []

    for category in CATEGORIES:
        splits = verify_calibration_splits(category)
        b3_paths = splits["target_b3"]
        n_cal = len(b3_paths)
        orig_images = [load_image(p) for p in b3_paths]
        rel_paths = [p.relative_to(PROJECT_DIR).as_posix() for p in b3_paths]

        ckpt_dir = cal_dir / "checkpoints" / category
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        knns = None
        bank_shas = {
            f"seed_{s}_{fam.lower()}": sha256_file(bank_path_for(s, category, fam))
            for s in NEW_SEEDS
            for fam in BANK_FAMILIES
        }

        for cond_idx, (trans_name, factor, slug) in enumerate(conditions, start=1):
            ckpt_csv = ckpt_dir / f"{slug}.csv"
            ckpt_json = ckpt_dir / f"{slug}.json"
            if ckpt_csv.is_file() and ckpt_json.is_file():
                meta = json.loads(ckpt_json.read_text(encoding="utf-8"))
                if (
                    meta.get("protocol_sha256") == protocol["protocol_sha256"]
                    and meta.get("bank_shas") == bank_shas
                ):
                    all_thr_rows.extend(meta["thresholds"])
                    all_score_frames.append(pd.read_csv(ckpt_csv))
                    reused_checkpoints += 1
                    continue

            if knns is None:
                knns, _ = _fit_knns_for_category(category)

            fn, _ = TRANSFORMATIONS[trans_name]
            shifted_images = [fn(img, factor) for img in orig_images]
            align_params = load_b2_alignment_bundle(category, slug, source_stats_mode="original_reference")
            patch_arrays, cnn_s = _extract_aligned_patch_batches(shifted_images, feature_extractor, align_params)
            img_scores, _, knn_s = _batch_score_knns(patch_arrays, knns, n_cal, return_patch_maps=False)

            total_cnn_passes += n_cal
            total_cnn_s += cnn_s
            total_knn_s += knn_s
            computed_checkpoints += 1

            cond_score_rows: list[dict] = []
            cond_thr_rows: list[dict] = []
            rank_k = conformal_order_rank(n_cal, ALPHA)

            for seed in NEW_SEEDS:
                for fam in BANK_FAMILIES:
                    for alignment in ALIGNMENTS:
                        sc = img_scores[(seed, fam, alignment)]
                        thr = conformal_threshold(sc, ALPHA)
                        thr_safe = json_safe_threshold(thr)
                        is_inf = bool(not math.isfinite(thr))
                        for rpath, val in zip(rel_paths, sc):
                            cond_score_rows.append({
                                "seed": seed,
                                "category": category,
                                "condition_slug": slug,
                                "transformation": trans_name,
                                "factor": float(factor),
                                "memory_bank": fam,
                                "alignment": alignment,
                                "method_b3": _method_name(fam, alignment, True),
                                "path": rpath,
                                "score": float(val),
                            })
                        cond_thr_rows.append({
                            "seed": seed,
                            "category": category,
                            "condition_slug": slug,
                            "transformation": trans_name,
                            "factor": float(factor),
                            "memory_bank": fam,
                            "alignment": alignment,
                            "method": _method_name(fam, alignment, True),
                            "n_calibration": n_cal,
                            "alpha": float(ALPHA),
                            "conformal_rank_k": int(rank_k),
                            "threshold": None if is_inf else float(thr),
                            "threshold_json_safe": thr_safe,
                            "threshold_is_infinite": is_inf,
                            "score_median": float(np.median(sc)),
                            "score_max": float(np.max(sc)),
                            "bank_sha256": bank_shas[f"seed_{seed}_{fam.lower()}"],
                        })

            df_cond_scores = pd.DataFrame(cond_score_rows)
            atomic_write_csv(ckpt_csv, df_cond_scores)
            atomic_write_json(ckpt_json, {
                "schema_version": 1,
                "protocol_sha256": protocol["protocol_sha256"],
                "bank_shas": bank_shas,
                "category": category,
                "condition_slug": slug,
                "n_calibration": n_cal,
                "cnn_seconds": round(cnn_s, 4),
                "knn_seconds": round(knn_s, 4),
                "thresholds": cond_thr_rows,
            })
            all_thr_rows.extend(cond_thr_rows)
            all_score_frames.append(df_cond_scores)

            if cond_idx % 5 == 0 or cond_idx == len(conditions):
                print(
                    f"[CalB3] {category} {cond_idx}/{len(conditions)} ({slug}) "
                    f"cnn={cnn_s:.2f}s knn={knn_s:.2f}s | elapsed={(perf_counter()-t_start)/60:.1f}m",
                    flush=True,
                )

    elapsed_s = perf_counter() - t_start
    df_thr = pd.DataFrame(all_thr_rows)
    df_scores = pd.concat(all_score_frames, ignore_index=True)
    atomic_write_csv(cal_dir / "conformal_thresholds_multiseed.csv", df_thr)
    atomic_write_csv(cal_dir / "calibration_scores_multiseed.csv", df_scores)
    summary = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "protocol_sha256": protocol["protocol_sha256"],
        "n_thresholds": int(len(df_thr)),
        "n_calibration_scores": int(len(df_scores)),
        "infinite_thresholds_count": int(df_thr["threshold_is_infinite"].sum()),
        "reused_checkpoints": reused_checkpoints,
        "computed_checkpoints": computed_checkpoints,
        "cnn_passes_executed": total_cnn_passes,
        "cnn_seconds": round(total_cnn_s, 3),
        "knn_seconds": round(total_knn_s, 3),
        "elapsed_seconds": round(elapsed_s, 3),
        "thresholds": all_thr_rows,
    }
    atomic_write_json(cal_dir / "conformal_thresholds_multiseed.json", summary)
    print(
        f"[CalB3] Done: {len(df_thr)} thresholds, {len(df_scores)} scores, "
        f"reused={reused_checkpoints}, computed={computed_checkpoints}, elapsed={elapsed_s/60:.2f}m",
        flush=True,
    )
    return summary


def run_multiseed_test_evaluation(
    protocol: dict,
    source_cal: dict,
    b3_cal: dict,
    feature_extractor=None,
) -> dict:
    """Evaluate all 16 configurations for seeds 123 & 456 with shared CNN + batched k-NN."""
    eval_dir = MULTISEED_DIR / "test_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    if feature_extractor is None:
        feature_extractor = load_feature_extractor()

    # Index thresholds
    src_thr_map: dict[tuple[int, str, str], float] = {}
    for row in source_cal["thresholds"]:
        src_thr_map[(int(row["seed"]), row["category"], row["memory_bank"])] = float(
            row["shared_family_source_threshold"]
        )

    b3_thr_map: dict[tuple[int, str, str, str, str], float] = {}
    for row in b3_cal["thresholds"]:
        val = math.inf if row["threshold_is_infinite"] else float(row["threshold"])
        b3_thr_map[(int(row["seed"]), row["category"], row["condition_slug"], row["memory_bank"], row["alignment"])] = val

    conditions = [(n, f, s, is_n) for n, f, _, s, is_n in all_conditions()]
    sev_map = _severity_lookup()

    t_start = perf_counter()
    total_cnn_passes = 0
    total_cnn_s = 0.0
    total_knn_s = 0.0
    total_pixel_s = 0.0
    reused_checkpoints = 0
    computed_checkpoints = 0

    all_cond_metrics: list[dict] = []
    all_pred_frames: list[pd.DataFrame] = []

    for category in CATEGORIES:
        train_splits = verify_calibration_splits(category)
        test_paths, y_true_u8, defect_types, gt_masks = verify_test_splits(
            category, train_splits, verify_masks=True
        )
        assert gt_masks is not None
        n_test = len(test_paths)
        orig_images = [load_image(p) for p in test_paths]
        y_true = y_true_u8.astype(np.int64)
        rel_paths = [Path(p).resolve().relative_to(PROJECT_DIR.resolve()).as_posix() for p in test_paths]
        img_names = [Path(p).name for p in test_paths]

        ckpt_dir = eval_dir / "checkpoints" / category
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        knns = None
        bank_shas = {
            f"seed_{s}_{fam.lower()}": sha256_file(bank_path_for(s, category, fam))
            for s in NEW_SEEDS
            for fam in BANK_FAMILIES
        }

        for cond_idx, (trans_name, factor, slug, is_neutral) in enumerate(conditions, start=1):
            ckpt_csv = ckpt_dir / f"{slug}_predictions.csv"
            ckpt_json = ckpt_dir / f"{slug}_metrics.json"
            if ckpt_csv.is_file() and ckpt_json.is_file():
                meta = json.loads(ckpt_json.read_text(encoding="utf-8"))
                if (
                    meta.get("protocol_sha256") == protocol["protocol_sha256"]
                    and meta.get("bank_shas") == bank_shas
                ):
                    all_cond_metrics.extend(meta["metrics"])
                    all_pred_frames.append(pd.read_csv(ckpt_csv))
                    reused_checkpoints += 1
                    continue

            if knns is None:
                knns, _ = _fit_knns_for_category(category)

            fn, _ = TRANSFORMATIONS[trans_name]
            shifted_images = [fn(img, factor) for img in orig_images]
            align_params = load_b2_alignment_bundle(category, slug, source_stats_mode="original_reference")
            patch_arrays, cnn_s = _extract_aligned_patch_batches(shifted_images, feature_extractor, align_params)
            img_scores, patch_maps, knn_s = _batch_score_knns(
                patch_arrays, knns, n_test, return_patch_maps=True
            )
            assert patch_maps is not None

            is_neutral = bool(is_neutral)
            sev_order = int(sev_map[trans_name][float(factor)])

            t_pix0 = perf_counter()
            cond_metrics_rows: list[dict] = []
            cond_pred_rows: list[dict] = []

            for seed in NEW_SEEDS:
                for fam in BANK_FAMILIES:
                    src_thr = src_thr_map[(seed, category, fam)]
                    for alignment in ALIGNMENTS:
                        scores = img_scores[(seed, fam, alignment)]
                        pmaps = patch_maps[(seed, fam, alignment)]
                        # Compute threshold-independent image & pixel metrics ONCE (shared by No-B3 & +B3)
                        img_m = compute_image_metrics(y_true, scores)
                        amaps = np.stack([create_anomaly_map(pmaps[i]) for i in range(n_test)], axis=0)
                        pix_m = compute_pixel_metrics(gt_masks, amaps)

                        b3_thr = b3_thr_map[(seed, category, slug, fam, alignment)]
                        for uses_b3, thr in ((False, src_thr), (True, b3_thr)):
                            mname = _method_name(fam, alignment, uses_b3)
                            y_pred = (scores > thr).astype(np.int64)
                            cls_m = compute_classification_metrics(y_true, y_pred)
                            is_inf = bool(not math.isfinite(thr))
                            fpr_val = float(cls_m["fpr"])
                            fnr_val = float(cls_m["FN"] / (cls_m["FN"] + cls_m["TP"])) if (cls_m["FN"] + cls_m["TP"]) else float("nan")
                            spec_val = float(cls_m["TN"] / (cls_m["TN"] + cls_m["FP"])) if (cls_m["TN"] + cls_m["FP"]) else float("nan")
                            cond_metrics_rows.append({
                                "seed": seed,
                                "category": category,
                                "method": mname,
                                "memory_bank": fam,
                                "alignment": alignment,
                                "uses_b3": uses_b3,
                                "transformation": trans_name,
                                "factor": float(factor),
                                "condition_slug": slug,
                                "neutral": is_neutral,
                                "severity_order": sev_order,
                                "threshold": None if is_inf else float(thr),
                                "threshold_is_infinite": is_inf,
                                "TN": int(cls_m["TN"]),
                                "FP": int(cls_m["FP"]),
                                "FN": int(cls_m["FN"]),
                                "TP": int(cls_m["TP"]),
                                "accuracy": float(cls_m["accuracy"]),
                                "precision": float(cls_m["precision"]),
                                "recall": float(cls_m["recall"]),
                                "f1_score": float(cls_m["f1_score"]),
                                "fpr": fpr_val,
                                "fnr": fnr_val,
                                "specificity": spec_val,
                                "image_auroc": float(img_m["image_auroc"]),
                                "average_precision": float(img_m["average_precision"]),
                                "pixel_auroc": float(pix_m["pixel_auroc"]),
                                "aupro": float(pix_m["aupro"]),
                                "fpr_minus_alpha": fpr_val - float(ALPHA),
                                "abs_fpr_minus_alpha": abs(fpr_val - float(ALPHA)),
                            })
                            for i in range(n_test):
                                cond_pred_rows.append({
                                    "seed": seed,
                                    "category": category,
                                    "method": mname,
                                    "memory_bank": fam,
                                    "alignment": alignment,
                                    "uses_b3": uses_b3,
                                    "transformation": trans_name,
                                    "factor": float(factor),
                                    "condition_slug": slug,
                                    "neutral": is_neutral,
                                    "severity_order": sev_order,
                                    "image": img_names[i],
                                    "path": rel_paths[i],
                                    "defect_type": defect_types[i],
                                    "label": int(y_true[i]),
                                    "score": float(scores[i]),
                                    "threshold": float(thr) if math.isfinite(thr) else float("inf"),
                                    "prediction": int(y_pred[i]),
                                })

            pixel_s = perf_counter() - t_pix0
            total_cnn_passes += n_test
            total_cnn_s += cnn_s
            total_knn_s += knn_s
            total_pixel_s += pixel_s
            computed_checkpoints += 1

            df_cond_pred = pd.DataFrame(cond_pred_rows)
            atomic_write_csv(ckpt_csv, df_cond_pred)
            atomic_write_json(ckpt_json, {
                "schema_version": 1,
                "protocol_sha256": protocol["protocol_sha256"],
                "bank_shas": bank_shas,
                "category": category,
                "condition_slug": slug,
                "n_test": n_test,
                "cnn_seconds": round(cnn_s, 4),
                "knn_seconds": round(knn_s, 4),
                "pixel_metrics_seconds": round(pixel_s, 4),
                "metrics": cond_metrics_rows,
            })
            all_cond_metrics.extend(cond_metrics_rows)
            all_pred_frames.append(df_cond_pred)

            if cond_idx % 5 == 0 or cond_idx == len(conditions):
                print(
                    f"[TestEval] {category} {cond_idx}/{len(conditions)} ({slug}) "
                    f"cnn={cnn_s:.2f}s knn={knn_s:.2f}s pix={pixel_s:.2f}s | "
                    f"elapsed={(perf_counter()-t_start)/60:.1f}m | disk_free={_disk_free_gb():.1f}GB",
                    flush=True,
                )

    elapsed_s = perf_counter() - t_start
    df_new_metrics = pd.DataFrame(all_cond_metrics)
    df_new_preds = pd.concat(all_pred_frames, ignore_index=True)
    atomic_write_csv(eval_dir / "metrics_by_condition_seeds_123_456.csv", df_new_metrics)
    atomic_write_csv(eval_dir / "predictions_long_seeds_123_456.csv", df_new_preds)
    summary = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "protocol_sha256": protocol["protocol_sha256"],
        "n_condition_rows_new": int(len(df_new_metrics)),
        "n_decisions_new": int(len(df_new_preds)),
        "reused_checkpoints": reused_checkpoints,
        "computed_checkpoints": computed_checkpoints,
        "cnn_passes_executed": total_cnn_passes,
        "cnn_seconds": round(total_cnn_s, 3),
        "knn_seconds": round(total_knn_s, 3),
        "pixel_metrics_seconds": round(total_pixel_s, 3),
        "elapsed_seconds": round(elapsed_s, 3),
    }
    atomic_write_json(eval_dir / "test_eval_summary_seeds_123_456.json", summary)
    print(
        f"[TestEval] Done: {len(df_new_metrics)} rows, {len(df_new_preds)} decisions, "
        f"elapsed={elapsed_s/60:.2f}m",
        flush=True,
    )
    return summary


def _aggregate_scope_summaries(cond_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Produce per-seed category and global macro summaries across the 3 scopes."""
    metrics_cols = [
        "accuracy", "precision", "recall", "f1_score", "fpr", "fnr", "specificity",
        "image_auroc", "average_precision", "pixel_auroc", "aupro",
        "fpr_minus_alpha", "abs_fpr_minus_alpha",
    ]
    cat_rows = []
    glob_rows = []
    scopes = {
        "photometric_shifts": cond_df[cond_df["neutral"] == False],
        "all_conditions": cond_df,
        "neutral_conditions": cond_df[cond_df["neutral"] == True],
    }
    for scope, sdf in scopes.items():
        # Per-seed, per-category
        for (seed, category, method), grp in sdf.groupby(["seed", "category", "method"], sort=False):
            row = {
                "scope": scope,
                "seed": int(seed),
                "category": category,
                "method": method,
                "memory_bank": grp["memory_bank"].iloc[0],
                "alignment": grp["alignment"].iloc[0],
                "uses_b3": bool(grp["uses_b3"].iloc[0]),
                "n_conditions": int(len(grp)),
                "conditions_fpr_gt_alpha": int((grp["fpr"] > ALPHA + 1e-12).sum()),
                "micro_TN": int(grp["TN"].sum()),
                "micro_FP": int(grp["FP"].sum()),
                "micro_FN": int(grp["FN"].sum()),
                "micro_TP": int(grp["TP"].sum()),
            }
            for col in metrics_cols:
                row[col] = float(grp[col].mean())
            cat_rows.append(row)

        df_cat_scope = pd.DataFrame([r for r in cat_rows if r["scope"] == scope])
        # Global macro (equal weight per category, then per condition)
        for (seed, method), grp in df_cat_scope.groupby(["seed", "method"], sort=False):
            row = {
                "scope": scope,
                "seed": int(seed),
                "method": method,
                "memory_bank": grp["memory_bank"].iloc[0],
                "alignment": grp["alignment"].iloc[0],
                "uses_b3": bool(grp["uses_b3"].iloc[0]),
                "n_categories": int(len(grp)),
                "conditions_fpr_gt_alpha": int(grp["conditions_fpr_gt_alpha"].sum()),
                "micro_TN": int(grp["micro_TN"].sum()),
                "micro_FP": int(grp["micro_FP"].sum()),
                "micro_FN": int(grp["micro_FN"].sum()),
                "micro_TP": int(grp["micro_TP"].sum()),
            }
            for col in metrics_cols:
                row[col] = float(grp[col].mean())
            glob_rows.append(row)

    order_map = {m: i for i, m in enumerate(METHOD_ORDER_16)}
    df_cat = pd.DataFrame(cat_rows)
    df_cat["_o"] = df_cat["method"].map(order_map)
    df_cat = df_cat.sort_values(["scope", "seed", "category", "_o"]).drop(columns=["_o"]).reset_index(drop=True)

    df_glob = pd.DataFrame(glob_rows)
    df_glob["_o"] = df_glob["method"].map(order_map)
    df_glob = df_glob.sort_values(["scope", "seed", "_o"]).drop(columns=["_o"]).reset_index(drop=True)
    return df_cat, df_glob


def consolidate_three_seeds(protocol: dict) -> dict:
    """Consolidate frozen seed=42 (Phase C) with new seeds 123 & 456 into exact 3,600 rows & 243,600 decisions."""
    c42_cond = pd.read_csv(PHASE_C_DIR / "sixteen_methods" / "metrics_by_condition_16_methods.csv")
    c42_cond.insert(0, "seed", 42)
    c42_pred = pd.read_csv(PHASE_C_DIR / "sixteen_methods" / "predictions_long_16_methods.csv")
    c42_pred.insert(0, "seed", 42)

    new_cond = pd.read_csv(MULTISEED_DIR / "test_eval" / "metrics_by_condition_seeds_123_456.csv")
    new_pred = pd.read_csv(MULTISEED_DIR / "test_eval" / "predictions_long_seeds_123_456.csv")

    # Align columns identically
    cond_cols = list(c42_cond.columns)
    pred_cols = list(c42_pred.columns)
    cond_all = pd.concat([c42_cond[cond_cols], new_cond[cond_cols]], ignore_index=True)
    pred_all = pd.concat([c42_pred[pred_cols], new_pred[pred_cols]], ignore_index=True)

    # Strict integrity assertions
    if len(cond_all) != 3600:
        raise AssertionError(f"Expected 3600 condition rows, got {len(cond_all)}")
    if len(pred_all) != 243600:
        raise AssertionError(f"Expected 243600 decisions, got {len(pred_all)}")
    if cond_all.duplicated(subset=["seed", "category", "method", "condition_slug"]).any():
        raise AssertionError("Duplicate rows detected in metrics_by_condition_3seeds!")
    if pred_all.duplicated(subset=["seed", "category", "method", "condition_slug", "path"]).any():
        raise AssertionError("Duplicate decisions detected in predictions_long_3seeds!")

    # Verify exact image-condition pairing across all 48 (seed, method) combinations
    ref_keys = (
        pred_all[(pred_all["seed"] == 42) & (pred_all["method"] == "Vanilla")][
            ["category", "condition_slug", "path", "label"]
        ]
        .sort_values(["category", "condition_slug", "path"])
        .reset_index(drop=True)
    )
    for (s, m), grp in pred_all.groupby(["seed", "method"], sort=False):
        keys = grp[["category", "condition_slug", "path", "label"]].sort_values(
            ["category", "condition_slug", "path"]
        ).reset_index(drop=True)
        if not keys.equals(ref_keys):
            raise AssertionError(f"Pairing mismatch for seed={s}, method={m}")

    # Verify strict B3 threshold-independent invariance across all 3 seeds
    max_inv_diff = 0.0
    for seed in SEEDS_ALL:
        sub_s = cond_all[cond_all["seed"] == seed]
        for fam in BANK_FAMILIES:
            for align in ALIGNMENTS:
                m0 = _method_name(fam, align, False)
                m1 = _method_name(fam, align, True)
                a = sub_s[sub_s["method"] == m0].sort_values(["category", "condition_slug"])
                b = sub_s[sub_s["method"] == m1].sort_values(["category", "condition_slug"])
                for col in ("image_auroc", "average_precision", "pixel_auroc", "aupro"):
                    diff = float(np.abs(a[col].to_numpy() - b[col].to_numpy()).max())
                    max_inv_diff = max(max_inv_diff, diff)
    if max_inv_diff > 1e-12:
        raise AssertionError(f"B3 invariance violated across 3 seeds: max_diff={max_inv_diff}")

    df_cat, df_glob = _aggregate_scope_summaries(cond_all)

    atomic_write_csv(MULTISEED_DIR / "metrics_by_condition_3seeds.csv", cond_all)
    atomic_write_csv(MULTISEED_DIR / "predictions_long_3seeds.csv", pred_all)
    atomic_write_csv(MULTISEED_DIR / "summary_by_seed_category.csv", df_cat)
    atomic_write_csv(MULTISEED_DIR / "summary_by_seed_global.csv", df_glob)

    summary = {
        "schema_version": 1,
        "generated_at_utc": _utc_now(),
        "protocol_sha256": protocol["protocol_sha256"],
        "seeds": list(SEEDS_ALL),
        "n_condition_rows": int(len(cond_all)),
        "n_decisions": int(len(pred_all)),
        "n_decisions_seed42_reused": int(len(c42_pred)),
        "n_decisions_seeds_123_456_new": int(len(new_pred)),
        "exact_48_seed_method_pairing_verified": True,
        "b3_threshold_independent_invariance_max_abs_diff": max_inv_diff,
    }
    atomic_write_json(MULTISEED_DIR / "consolidation_3seeds_summary.json", summary)
    print(f"[Consolidate] Verified 3,600 rows & 243,600 paired decisions | B3 max_inv_diff={max_inv_diff:.3e}", flush=True)
    return summary


def run_full_multiseed_pipeline() -> dict:
    t0 = perf_counter()
    protocol = freeze_multiseed_protocol()
    fe = load_feature_extractor()
    bank_audit = build_multiseed_banks(feature_extractor=fe)
    source_cal = run_multiseed_source_calibration(protocol, feature_extractor=fe)
    b3_cal = run_multiseed_b3_calibration(protocol, feature_extractor=fe)
    test_eval = run_multiseed_test_evaluation(protocol, source_cal, b3_cal, feature_extractor=fe)
    consolidation = consolidate_three_seeds(protocol)

    total_s = perf_counter() - t0
    timing_summary = {
        "schema_version": 1,
        "completed_at_utc": _utc_now(),
        "protocol_sha256": protocol["protocol_sha256"],
        "total_wall_seconds": round(total_s, 3),
        "total_wall_minutes": round(total_s / 60.0, 2),
        "bank_build_seconds": bank_audit["total_new_bank_build_seconds"],
        "source_cal_seconds": source_cal["elapsed_seconds"],
        "b3_cal_seconds": b3_cal["elapsed_seconds"],
        "test_eval_seconds": test_eval["elapsed_seconds"],
        "cnn_passes_reference_new_banks": bank_audit["total_reference_cnn_passes"],
        "cnn_passes_source_cal": source_cal["n_images_total"],
        "cnn_passes_b3_cal": b3_cal["cnn_passes_executed"],
        "cnn_passes_test_eval": test_eval["cnn_passes_executed"],
        "cnn_passes_total_executed": (
            bank_audit["total_reference_cnn_passes"]
            + source_cal["n_images_total"]
            + b3_cal["cnn_passes_executed"]
            + test_eval["cnn_passes_executed"]
        ),
        "disk_free_gb": _disk_free_gb(),
        "rss_mib": _rss_mib(),
        "consolidation": consolidation,
    }
    atomic_write_json(MULTISEED_DIR / "execution_timing_multiseed.json", timing_summary)
    print(f"[Multiseed] ALL DONE in {total_s/60:.2f} min! Total CNN passes={timing_summary['cnn_passes_total_executed']}", flush=True)
    return timing_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase D full 3-seed multiseed runner.")
    parser.add_argument("--banks-only", action="store_true")
    args = parser.parse_args()
    if args.banks_only:
        freeze_multiseed_protocol()
        build_multiseed_banks()
    else:
        run_full_multiseed_pipeline()


if __name__ == "__main__":
    main()
