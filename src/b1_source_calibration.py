"""Source threshold calibration and shared-pass B3 conformal calibration for B1.

Scientific design:
- Uses ONLY authorized non-test splits verified by ``verify_calibration_splits``
  (never opens, enumerates, or reads ``test/``).
- Reuses the verified existing B1 memory banks ``artifacts/{cat}_memory_bank_b1.pt``
  without rebuilding or modifying any Vanilla artifact.
- Primary B2 alignment strategy: reuses the verified historical original-reference
  ``source_stats.pt`` and ``target_b2_{slug}.pt`` from
  ``results/b2_b3/{cat}/{variant}/alignment_stats/`` (numerically identical to
  re-running ``compute_feature_stats`` / ``covariance_stats`` on ``reference``
  and ``target_b2``; isolates the pure Memory Bank effect Vanilla -> B1 and
  matches Latifa's ``src/b1_b2_b3_pipeline.py``).
- Optional controlled ablation mode ``source_stats_mode="b1_augmented_reference"``:
  computes B2 source statistics over the ``2 * n_ref`` B1 reference views
  (original + balanced moderate augmentations) for comparison.
- Single-pass optimization: for each ``(category, condition)`` on ``target_b3``,
  ResNet18 extracts ``layer2``/``layer3`` ONCE per image, builds all four
  patch representations (``B1``, ``B1+B2-A``, ``B1+B2-B``, ``B1+B2-C``), and
  queries the single B1 1-NN index in one batched ``kneighbors`` call.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from src.b1_augmentation import B1_DEFAULT_SEED, augment_reference_images
from src.b1_partition_guard import (
    FEATURE_DIM,
    relative_posix,
    sha256_file,
    verify_b1_bank,
    verify_calibration_splits,
)
from src.b2_alignment import (
    align_coral,
    align_features,
    align_features_b2b,
    compute_feature_stats,
    covariance_stats,
    make_alignment,
)
from src.b3_calibration import (
    conformal_order_rank,
    conformal_threshold,
    json_safe_threshold,
)
from src.b3_pipeline import _condition_slug
from src.config import ALPHA, ARTIFACTS_DIR, CATEGORIES, PROJECT_DIR, RESULTS_DIR, SEED
from src.lighting_shift import TRANSFORMATIONS
from src.patchcore import (
    calibrate_threshold,
    extract_features,
    features_to_patches,
    fit_knn,
    load_feature_extractor,
)
from src.preprocessing import load_image, preprocess_image

B1_SCORING_VARIANTS = ("b1", "b1_b2_a", "b1_b2_b", "b1_b2_c")
VARIANT_TO_METHOD_NO_B3 = {
    "b1": "B1",
    "b1_b2_a": "B1+B2-A",
    "b1_b2_b": "B1+B2-B",
    "b1_b2_c": "B1+B2-C",
}
VARIANT_TO_METHOD_WITH_B3 = {
    "b1": "B1+B3",
    "b1_b2_a": "B1+B2-A+B3",
    "b1_b2_b": "B1+B2-B+B3",
    "b1_b2_c": "B1+B2-C+B3",
}
NEUTRAL_FACTORS = {
    "Brightness": 1.0,
    "Contrast": 1.0,
    "Gamma": 1.0,
    "Color Temperature": 0.0,
    "Directional Shading": 0.0,
}


def all_conditions() -> list[tuple[str, float, object, str, bool]]:
    """Return the 25 historical photometric conditions as (name, factor, fn, slug, is_neutral)."""
    items = []
    for name, (transform, factors) in TRANSFORMATIONS.items():
        neutral_val = NEUTRAL_FACTORS[name]
        for raw_factor in factors:
            factor = float(raw_factor)
            slug = _condition_slug(name, factor)
            is_neutral = math.isclose(factor, neutral_val, rel_tol=0.0, abs_tol=1e-12)
            items.append((name, factor, transform, slug, is_neutral))
    return items


def atomic_write_bytes(path: Path, payload: bytes, *, replace: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        if path.read_bytes() == payload:
            return
        raise FileExistsError(f"Refus d'écraser un fichier différent : {path}")
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            tmp_path = Path(handle.name)
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: dict, *, replace: bool = True) -> None:
    encoded = (
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    )
    atomic_write_bytes(path, encoded, replace=replace)


def atomic_write_csv(path: Path, frame: pd.DataFrame, *, replace: bool = True) -> None:
    encoded = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    atomic_write_bytes(path, encoded, replace=replace)


def compute_b1_augmented_reference_stats(
    reference_paths: Sequence[Path],
    feature_extractor,
    *,
    seed: int = B1_DEFAULT_SEED,
) -> tuple[dict, dict]:
    """Compute B2-A/B mean/std and B2-C mean/covariance over all 2*n_ref B1 views.

    Used strictly for the controlled ablation comparing ``original_reference``
    versus ``b1_augmented_reference`` source statistics.
    """
    pairs = augment_reference_images(reference_paths, seed=seed)
    collected = {"layer2": [], "layer3": []}
    sums, products, counts = {}, {}, {}
    with torch.inference_mode():
        for pair in pairs:
            for img in (pair.original, pair.augmented):
                feats = extract_features(preprocess_image(img), feature_extractor)
                for layer, tensor in feats.items():
                    cpu_t = tensor.cpu()
                    collected[layer].append(cpu_t)
                    x = cpu_t.permute(0, 2, 3, 1).reshape(-1, cpu_t.shape[1]).double()
                    sums[layer] = sums.get(layer, 0) + x.sum(0)
                    products[layer] = products.get(layer, 0) + x.T @ x
                    counts[layer] = counts.get(layer, 0) + len(x)

    stats_ab = {}
    stats_c = {}
    for layer in ("layer2", "layer3"):
        stacked = torch.cat(collected[layer], dim=0)
        stats_ab[layer] = {
            "mean": stacked.mean(dim=(0, 2, 3)),
            "std": stacked.std(dim=(0, 2, 3), unbiased=False),
        }
        n = counts[layer]
        mean_d = sums[layer] / n
        cov_d = (products[layer] - n * torch.outer(mean_d, mean_d)) / (n - 1)
        stats_c[layer] = (mean_d, (cov_d + cov_d.T) / 2)
    return stats_ab, stats_c


def load_b2_alignment_bundle(
    category: str,
    condition_slug: str,
    *,
    source_stats_mode: str = "original_reference",
    historical_b2_root: Path | None = None,
    custom_source_stats: tuple[dict, dict] | None = None,
) -> dict:
    """Load B2-A, B2-B, B2-C alignment parameters for one (category, condition).

    When ``source_stats_mode == "original_reference"``, reuses the verified
    historical ``results/b2_b3/{category}/{variant}/alignment_stats/`` files
    (read-only) without refitting ``target_b2`` or ``reference``.
    """
    if source_stats_mode not in ("original_reference", "b1_augmented_reference"):
        raise ValueError(f"source_stats_mode inconnu : {source_stats_mode!r}")

    hist_root = (
        Path(historical_b2_root)
        if historical_b2_root is not None
        else (RESULTS_DIR / "b2_b3" / category)
    )
    a_dir = hist_root / "b2_a" / "alignment_stats"
    c_dir = hist_root / "b2_c" / "alignment_stats"

    if source_stats_mode == "original_reference":
        src_a_path = a_dir / "source_stats.pt"
        src_c_path = c_dir / "source_stats.pt"
        source_ab = torch.load(src_a_path, map_location="cpu", weights_only=True)
        source_c = torch.load(src_c_path, map_location="cpu", weights_only=True)
        src_provenance = {
            "mode": "original_reference",
            "reused_historical": True,
            "b2_a_source_stats_sha256": sha256_file(src_a_path),
            "b2_c_source_stats_sha256": sha256_file(src_c_path),
        }
    else:
        if custom_source_stats is None:
            raise ValueError(
                "custom_source_stats=(source_ab, source_c) requis pour b1_augmented_reference."
            )
        source_ab, source_c = custom_source_stats
        src_provenance = {
            "mode": "b1_augmented_reference",
            "reused_historical": False,
        }

    tgt_a_path = a_dir / f"target_b2_{condition_slug}.pt"
    tgt_c_path = c_dir / f"target_b2_{condition_slug}.pt"
    if not tgt_a_path.is_file() or not tgt_c_path.is_file():
        raise FileNotFoundError(
            f"Statistiques target_b2 absentes pour {category}/{condition_slug}: {tgt_a_path} / {tgt_c_path}"
        )
    target_a = torch.load(tgt_a_path, map_location="cpu", weights_only=True)
    target_c = torch.load(tgt_c_path, map_location="cpu", weights_only=True)
    coral_params = make_alignment(source_c, target_c)

    return {
        "source_ab": source_ab,
        "target_a": target_a,
        "coral_params": coral_params,
        "provenance": {
            **src_provenance,
            "target_b2_a_sha256": sha256_file(tgt_a_path),
            "target_b2_c_sha256": sha256_file(tgt_c_path),
        },
    }


@torch.inference_mode()
def score_image_all_b1_variants(
    pil_image,
    feature_extractor,
    b1_knn,
    alignment_bundle: dict,
    *,
    return_patch_scores: bool = False,
) -> tuple[dict[str, float], dict[str, np.ndarray] | None, dict[str, float]]:
    """Run ONE CNN forward pass and ONE batched 1-NN call for all 4 B1 scoring variants.

    Returns:
        scores: ``{"b1", "b1_b2_a", "b1_b2_b", "b1_b2_c"} -> float``
        patch_scores: optional dict of ``(784,)`` float32 arrays per variant
        timings_ms: ``{"cnn_ms", "align_and_patches_ms", "knn_ms", "total_ms"}``
    """
    t0 = perf_counter()
    raw_features = extract_features(preprocess_image(pil_image), feature_extractor)
    t1 = perf_counter()

    source_ab = alignment_bundle["source_ab"]
    target_a = alignment_bundle["target_a"]
    coral_params = alignment_bundle["coral_params"]

    feats_b2a = align_features(raw_features, source_ab, target_a)
    feats_b2b = align_features_b2b(raw_features, source_ab)
    feats_b2c = align_coral(raw_features, coral_params)

    patch_blocks = [
        features_to_patches(raw_features),
        features_to_patches(feats_b2a),
        features_to_patches(feats_b2b),
        features_to_patches(feats_b2c),
    ]
    n_patches = patch_blocks[0].shape[0]
    for blk in patch_blocks:
        if blk.ndim != 2 or blk.shape != (n_patches, FEATURE_DIM) or not torch.isfinite(blk).all():
            raise ValueError(f"Bloc de patches invalide ou non fini : {tuple(blk.shape)}")
    stacked = torch.cat(patch_blocks, dim=0).numpy()
    t2 = perf_counter()

    distances, _ = b1_knn.kneighbors(stacked)
    flat = distances.reshape(len(B1_SCORING_VARIANTS), n_patches)
    if not np.isfinite(flat).all():
        raise ValueError("Distances k-NN non finies détectées.")
    t3 = perf_counter()

    scores = {
        variant: float(np.max(flat[idx]))
        for idx, variant in enumerate(B1_SCORING_VARIANTS)
    }
    patches_out = (
        {
            variant: flat[idx].astype(np.float32, copy=True)
            for idx, variant in enumerate(B1_SCORING_VARIANTS)
        }
        if return_patch_scores
        else None
    )
    timings = {
        "cnn_ms": (t1 - t0) * 1000.0,
        "align_and_patches_ms": (t2 - t1) * 1000.0,
        "knn_ms": (t3 - t2) * 1000.0,
        "total_ms": (t3 - t0) * 1000.0,
    }
    return scores, patches_out, timings


def calibrate_b1_source_thresholds(
    category: str,
    *,
    output_dir: Path | None = None,
    feature_extractor=None,
    b1_knn=None,
    alpha: float = ALPHA,
    source_stats_mode: str = "original_reference",
    custom_source_stats: tuple[dict, dict] | None = None,
    project_dir: Path = PROJECT_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    historical_b2_root: Path | None = None,
) -> dict:
    """Calibrate B1 source thresholds on ``calibration_source`` (clean lighting).

    Matches the historical Vanilla threshold protocol (``np.quantile(scores, 1-alpha)``
    on the ``calibration_source`` split: 20 Bottle, 20 Grid, 5 Toothbrush).
    Computes:
    - ``b1_source_threshold``: quantile 0.95 of unaligned B1 scores on ``calibration_source``
      (primary threshold for ``B1`` and, under the symmetric historical B2 convention,
      also applied to ``B1+B2-A/B/C`` without B3).
    - ``variant_aligned_source_thresholds``: quantile 0.95 of each B1+B2 variant's
      neutral-aligned scores on ``calibration_source`` (saved for dedicated secondary
      sensitivity analysis).
    """
    category = str(category).lower()
    groups = verify_calibration_splits(category, project_dir=project_dir, artifacts_dir=artifacts_dir)
    cal_source_paths = groups["calibration_source"]

    bank, bank_path, bank_sha, bank_meta = verify_b1_bank(
        category, expected_reference_images=len(groups["reference"]), artifacts_dir=artifacts_dir
    )
    if feature_extractor is None:
        feature_extractor = load_feature_extractor()
    if b1_knn is None:
        b1_knn = fit_knn(bank)

    # Neutral alignment bundle (brightness_1 == original clean lighting)
    neutral_bundle = load_b2_alignment_bundle(
        category,
        "brightness_1",
        source_stats_mode=source_stats_mode,
        historical_b2_root=historical_b2_root,
        custom_source_stats=custom_source_stats,
    )

    rows = []
    for path in cal_source_paths:
        img = load_image(path)
        scores, _, timings = score_image_all_b1_variants(
            img, feature_extractor, b1_knn, neutral_bundle, return_patch_scores=False
        )
        rows.append({
            "category": category,
            "split": "calibration_source",
            "image": path.name,
            "path": relative_posix(path, project_dir),
            "b1_score": scores["b1"],
            "b1_b2_a_score": scores["b1_b2_a"],
            "b1_b2_b_score": scores["b1_b2_b"],
            "b1_b2_c_score": scores["b1_b2_c"],
            "total_ms": timings["total_ms"],
        })

    scores_df = pd.DataFrame(rows)
    b1_threshold = calibrate_threshold(scores_df["b1_score"].to_numpy(float), alpha=alpha)
    variant_thresholds = {
        v: calibrate_threshold(scores_df[f"{v}_score"].to_numpy(float), alpha=alpha)
        for v in B1_SCORING_VARIANTS
    }

    splits_csv = Path(artifacts_dir) / f"{category}_splits.csv"
    scores_csv_sha = None
    if output_dir is not None:
        out = Path(output_dir)
        scores_csv_path = out / f"{category}_b1_calibration_source_scores.csv"
        atomic_write_csv(scores_csv_path, scores_df)
        scores_csv_sha = sha256_file(scores_csv_path)

    payload = {
        "schema_version": 1,
        "category": category,
        "split": "calibration_source",
        "num_calibration_images": len(cal_source_paths),
        "alpha": float(alpha),
        "quantile": float(1.0 - alpha),
        "seed": int(SEED),
        "scoring": "max_nearest_neighbor_distance",
        "decision_rule": "anomaly_score > threshold",
        "source_stats_mode": source_stats_mode,
        "splits_csv_path": relative_posix(splits_csv, project_dir),
        "splits_csv_sha256": sha256_file(splits_csv),
        "memory_bank_path": relative_posix(bank_path, project_dir),
        "memory_bank_sha256": bank_sha,
        "memory_bank_shape": bank_meta["shape"],
        "alignment_provenance": neutral_bundle["provenance"],
        "scores_csv_sha256": scores_csv_sha,
        "b1_source_threshold": b1_threshold,
        "variant_aligned_source_thresholds": variant_thresholds,
        "calibration_image_paths": [relative_posix(p, project_dir) for p in cal_source_paths],
        "small_sample_limitation_note": (
            f"Source threshold estimated as empirical 0.95 quantile on n={len(cal_source_paths)} "
            f"clean calibration_source images for {category}; finite-sample quantile variance is "
            "particularly high on Toothbrush (n=5)."
        ),
        "test_data_opened": False,
    }

    if output_dir is not None:
        out = Path(output_dir)
        atomic_write_json(out / f"{category}_b1_source_threshold.json", payload)
    return payload


def run_b1_shared_conformal_calibration(
    category: str,
    *,
    output_root: Path | None = None,
    alpha: float = ALPHA,
    seed: int = SEED,
    source_stats_mode: str = "original_reference",
    conditions_subset: Sequence[tuple[str, float, object, str, bool]] | None = None,
    max_calibration_images: int | None = None,
    feature_extractor=None,
    b1_knn=None,
    project_dir: Path = PROJECT_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    historical_b2_root: Path | None = None,
    progress: bool = True,
) -> dict:
    """Run resumable single-pass split-conformal calibration for all 4 B1 scoring functions.

    Produces calibrated scores and conformal thresholds for:
    - ``B1+B3``
    - ``B1+B2-A+B3``
    - ``B1+B2-B+B3``
    - ``B1+B2-C+B3``
    in ONE shared ResNet18 + batched kNN pass over ``target_b3`` (never touches ``test/``).
    """
    category = str(category).lower()
    groups = verify_calibration_splits(category, project_dir=project_dir, artifacts_dir=artifacts_dir)
    target_b3_paths = list(groups["target_b3"])
    if max_calibration_images is not None:
        target_b3_paths = target_b3_paths[: int(max_calibration_images)]
    n_cal = len(target_b3_paths)
    rank = conformal_order_rank(n_cal, alpha)

    bank, bank_path, bank_sha, bank_meta = verify_b1_bank(
        category, expected_reference_images=len(groups["reference"]), artifacts_dir=artifacts_dir
    )
    if feature_extractor is None:
        feature_extractor = load_feature_extractor()
    if b1_knn is None:
        b1_knn = fit_knn(bank)

    custom_source_stats = None
    if source_stats_mode == "b1_augmented_reference":
        custom_source_stats = compute_b1_augmented_reference_stats(
            groups["reference"], feature_extractor, seed=B1_DEFAULT_SEED
        )

    out_dir = (
        Path(output_root) / category
        if output_root is not None
        else (RESULTS_DIR / "b1_finalisation" / "calibration" / source_stats_mode / category)
    )
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # First calibrate B1 source thresholds on calibration_source
    source_thr_payload = calibrate_b1_source_thresholds(
        category,
        output_dir=out_dir,
        feature_extractor=feature_extractor,
        b1_knn=b1_knn,
        alpha=alpha,
        source_stats_mode=source_stats_mode,
        custom_source_stats=custom_source_stats,
        project_dir=project_dir,
        artifacts_dir=artifacts_dir,
        historical_b2_root=historical_b2_root,
    )

    conditions = list(conditions_subset) if conditions_subset is not None else all_conditions()
    expected_relpaths = [relative_posix(p, project_dir) for p in target_b3_paths]

    all_score_frames = []
    threshold_rows = []
    timing_rows = []

    for idx, (name, factor, transform_fn, slug, is_neutral) in enumerate(conditions, start=1):
        ckpt_csv = ckpt_dir / f"{slug}.csv"
        ckpt_json = ckpt_dir / f"{slug}.json"

        reused = False
        if ckpt_csv.is_file() and ckpt_json.is_file():
            existing = pd.read_csv(ckpt_csv, dtype={"path": "string", "image": "string"})
            meta = json.loads(ckpt_json.read_text(encoding="utf-8"))
            if (
                len(existing) == n_cal
                and existing["path"].astype(str).tolist() == expected_relpaths
                and meta.get("memory_bank_sha256") == bank_sha
                and meta.get("source_stats_mode") == source_stats_mode
                and math.isclose(float(meta.get("alpha", -1)), float(alpha), abs_tol=1e-12)
            ):
                cond_df = existing
                reused = True

        if not reused:
            t_cond_start = perf_counter()
            bundle = load_b2_alignment_bundle(
                category,
                slug,
                source_stats_mode=source_stats_mode,
                historical_b2_root=historical_b2_root,
                custom_source_stats=custom_source_stats,
            )
            cond_rows = []
            for path, rel_path in zip(target_b3_paths, expected_relpaths):
                img = transform_fn(load_image(path), factor)
                scores, _, timings = score_image_all_b1_variants(
                    img, feature_extractor, b1_knn, bundle, return_patch_scores=False
                )
                cond_rows.append({
                    "category": category,
                    "transformation": name,
                    "factor": factor,
                    "condition_slug": slug,
                    "neutral": bool(is_neutral),
                    "alpha": float(alpha),
                    "n": n_cal,
                    "rank": rank,
                    "seed": int(seed),
                    "image": path.name,
                    "path": rel_path,
                    "b1_score": scores["b1"],
                    "b1_b2_a_score": scores["b1_b2_a"],
                    "b1_b2_b_score": scores["b1_b2_b"],
                    "b1_b2_c_score": scores["b1_b2_c"],
                    "cnn_ms": timings["cnn_ms"],
                    "align_and_patches_ms": timings["align_and_patches_ms"],
                    "knn_ms": timings["knn_ms"],
                    "total_ms": timings["total_ms"],
                })
            cond_elapsed = perf_counter() - t_cond_start
            cond_df = pd.DataFrame(cond_rows)

            cond_thresholds = {}
            for variant in B1_SCORING_VARIANTS:
                s_vals = cond_df[f"{variant}_score"].to_numpy(dtype=np.float64)
                thr = conformal_threshold(s_vals, alpha=alpha)
                cond_thresholds[variant] = {
                    "method": VARIANT_TO_METHOD_WITH_B3[variant],
                    "threshold": json_safe_threshold(thr),
                    "threshold_is_infinite": math.isinf(thr),
                    "rank_ascending_1based": rank,
                    "n": n_cal,
                    "calibration_scores_strictly_above_threshold": int(np.sum(s_vals > thr)),
                }

            ckpt_meta = {
                "category": category,
                "transformation": name,
                "factor": factor,
                "condition_slug": slug,
                "neutral": bool(is_neutral),
                "alpha": float(alpha),
                "seed": int(seed),
                "n": n_cal,
                "rank_ascending_1based": rank,
                "source_stats_mode": source_stats_mode,
                "memory_bank_sha256": bank_sha,
                "alignment_provenance": bundle["provenance"],
                "elapsed_seconds": round(cond_elapsed, 4),
                "thresholds": cond_thresholds,
            }
            atomic_write_csv(ckpt_csv, cond_df)
            atomic_write_json(ckpt_json, ckpt_meta)
            meta = ckpt_meta

        all_score_frames.append(cond_df)
        for variant in B1_SCORING_VARIANTS:
            s_vals = cond_df[f"{variant}_score"].to_numpy(dtype=np.float64)
            thr = conformal_threshold(s_vals, alpha=alpha)
            threshold_rows.append({
                "category": category,
                "variant": variant,
                "method": VARIANT_TO_METHOD_WITH_B3[variant],
                "transformation": name,
                "factor": factor,
                "condition_slug": slug,
                "neutral": bool(is_neutral),
                "alpha": float(alpha),
                "n": n_cal,
                "rank_ascending_1based": rank,
                "threshold": thr if math.isfinite(thr) else np.inf,
                "threshold_finite": thr if math.isfinite(thr) else np.nan,
                "threshold_is_infinite": math.isinf(thr),
                "calibration_exceedances": int(np.sum(s_vals > thr)),
                "decision_rule": "anomaly_score > threshold",
                "source_stats_mode": source_stats_mode,
                "seed": int(seed),
            })
        timing_rows.append({
            "category": category,
            "transformation": name,
            "factor": factor,
            "condition_slug": slug,
            "n_images": n_cal,
            "reused_checkpoint": reused,
            "elapsed_seconds": meta.get("elapsed_seconds"),
            "median_total_ms": float(cond_df["total_ms"].median()),
        })
        if progress:
            tag = "reused" if reused else f"{meta['elapsed_seconds']:.1f}s"
            print(f"  [Cal {category}] {idx:02d}/{len(conditions)} {slug} ({tag})")

    scores_all = pd.concat(all_score_frames, ignore_index=True)
    thresholds_df = pd.DataFrame(threshold_rows)
    timings_df = pd.DataFrame(timing_rows)

    atomic_write_csv(out_dir / "calibration_scores.csv", scores_all)
    atomic_write_csv(out_dir / "conformal_thresholds.csv", thresholds_df)
    atomic_write_csv(out_dir / "calibration_timing.csv", timings_df)

    # RFC 8259 JSON export of conformal thresholds (infinite thresholds explicitly null + flag)
    thr_json_records = []
    for row in threshold_rows:
        is_inf = bool(row["threshold_is_infinite"])
        thr_json_records.append({
            "category": row["category"],
            "variant": row["variant"],
            "method": row["method"],
            "transformation": row["transformation"],
            "factor": float(row["factor"]),
            "condition_slug": row["condition_slug"],
            "neutral": bool(row["neutral"]),
            "alpha": float(row["alpha"]),
            "n": int(row["n"]),
            "rank_ascending_1based": int(row["rank_ascending_1based"]),
            "threshold": None if is_inf else float(row["threshold"]),
            "threshold_is_infinite": is_inf,
            "calibration_exceedances": int(row["calibration_exceedances"]),
            "decision_rule": row["decision_rule"],
            "source_stats_mode": row["source_stats_mode"],
            "seed": int(row["seed"]),
        })
    atomic_write_json(out_dir / "conformal_thresholds.json", {
        "schema_version": 1,
        "category": category,
        "alpha": float(alpha),
        "n_target_b3": n_cal,
        "conformal_rank": rank,
        "source_stats_mode": source_stats_mode,
        "decision_rule": "anomaly_score > threshold",
        "conformal_guarantee_note": (
            "Split-conformal calibration guarantees marginal P(S_new > q_hat) <= alpha "
            "under exchangeability of calibration and normal test scores; it does NOT "
            "guarantee empirical FPR <= 5% on every individual finite test condition."
        ),
        "thresholds": thr_json_records,
    })

    config = {
        "schema_version": 1,
        "phase": "b1_shared_conformal_calibration",
        "category": category,
        "alpha": float(alpha),
        "seed": int(seed),
        "source_stats_mode": source_stats_mode,
        "scoring_variants": list(B1_SCORING_VARIANTS),
        "n_conditions": len(conditions),
        "n_target_b3": n_cal,
        "conformal_rank": rank,
        "n_calibration_source": len(groups["calibration_source"]),
        "n_target_b2": len(groups["target_b2"]),
        "n_reference": len(groups["reference"]),
        "memory_bank_path": relative_posix(bank_path, project_dir),
        "memory_bank_sha256": bank_sha,
        "memory_bank_shape": bank_meta["shape"],
        "b1_source_threshold": source_thr_payload["b1_source_threshold"],
        "variant_aligned_source_thresholds": source_thr_payload["variant_aligned_source_thresholds"],
        "test_data_opened": False,
        "decision_rule": "anomaly_score > threshold",
        "conformal_formula": "k = ceil((n + 1) * (1 - alpha)); kth ascending score; +inf if k > n",
        "conformal_guarantee_note": (
            "Marginal guarantee under exchangeability; conditional and finite-sample test FPR "
            "follow Beta(n+1-k, k) and Beta-Binomial(m, n+1-k, k) variability."
        ),
        "fresh_conditions_computed": int((~timings_df["reused_checkpoint"]).sum()),
        "reused_checkpoint_conditions": int(timings_df["reused_checkpoint"].sum()),
    }
    atomic_write_json(out_dir / "calibration_config.json", config)
    return {
        "config": config,
        "source_thresholds": source_thr_payload,
        "scores": scores_all,
        "thresholds": thresholds_df,
        "timings": timings_df,
        "output_dir": out_dir,
    }
