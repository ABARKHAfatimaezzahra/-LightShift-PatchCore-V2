"""B1 + B2 + split-conformal B3 calibration for supported categories.

This module calibrates thresholds only. It never loads or scores test images.
The B1 memory bank remains in the raw source feature space; B2 is applied to
target feature maps before patch extraction and k-NN scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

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
from src.b3_pipeline import _condition_slug, verified_splits
from src.config import ALPHA, ARTIFACTS_DIR, CATEGORIES, PROJECT_DIR, RESULTS_DIR, SEED
from src.lighting_shift import TRANSFORMATIONS
from src.patchcore import (
    extract_features,
    features_to_patches,
    fit_knn,
    load_feature_extractor,
    score_patches,
)
from src.preprocessing import load_image, preprocess_image


CATEGORY = "bottle"
VARIANTS = ("b2_a", "b2_b", "b2_c")
METHOD_NAMES = {
    "b2_a": "B1+B2-A+SplitConformal-B3",
    "b2_b": "B1+B2-B+SplitConformal-B3",
    "b2_c": "B1+B2-C+SplitConformal-B3",
}
FEATURE_DIM = 384
VIEWS_PER_REFERENCE_IMAGE = 2
PATCHES_PER_IMAGE = 28 * 28
CORESET_RATIO = 0.05


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_text(path: Path) -> str:
    return Path(path).resolve().relative_to(PROJECT_DIR.resolve()).as_posix()


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.",
            suffix=".tmp", delete=False,
        ) as temporary:
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: dict) -> None:
    serialized = json.dumps(
        payload, indent=2, ensure_ascii=False, allow_nan=False
    ).encode("utf-8") + b"\n"
    _atomic_bytes(path, serialized)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    _atomic_bytes(path, payload)


def _atomic_torch_save(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _validate_partitions(groups: dict) -> None:
    """Enforce disjointness for every partition returned by verified_splits."""
    all_seen: set[Path] = set()
    for split_name, paths in groups.items():
        resolved = [Path(path).resolve() for path in paths]
        if len(resolved) != len(set(resolved)):
            raise ValueError(f"Duplicate path within split {split_name}.")
        overlap = all_seen.intersection(resolved)
        if overlap:
            raise ValueError(f"Partition overlap detected at {next(iter(overlap))}.")
        all_seen.update(resolved)


def _load_b1_memory_bank(
    category: str, expected_reference_images: int | None = None
) -> tuple[torch.Tensor, Path, str]:
    """Load and validate only the B1 artifact; the Vanilla path is never opened."""
    category = str(category).lower()
    if category not in CATEGORIES:
        raise ValueError(f"Unsupported category: {category!r}.")
    if expected_reference_images is None:
        expected_reference_images = len(verified_splits(category)["reference"])
    if expected_reference_images < 1:
        raise ValueError("The reference split must contain at least one image.")
    expected_rows = int(
        expected_reference_images * VIEWS_PER_REFERENCE_IMAGE
        * PATCHES_PER_IMAGE * CORESET_RATIO
    )
    bank_path = ARTIFACTS_DIR / f"{category}_memory_bank_b1.pt"
    vanilla_path = ARTIFACTS_DIR / f"{category}_memory_bank.pt"
    if bank_path.resolve() == vanilla_path.resolve():
        raise RuntimeError("B1 and Vanilla memory paths unexpectedly resolve identically.")
    if not bank_path.is_file():
        raise FileNotFoundError(f"B1 memory bank not found: {bank_path}")
    bank_hash = _sha256(bank_path)
    bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    if not isinstance(bank, torch.Tensor):
        raise TypeError("The B1 memory artifact must contain a torch.Tensor.")
    if tuple(bank.shape) != (expected_rows, FEATURE_DIM):
        raise ValueError(
            f"Invalid B1 memory shape {tuple(bank.shape)}; "
            f"expected {(expected_rows, FEATURE_DIM)} for "
            f"{expected_reference_images} reference images."
        )
    if bank.dtype != torch.float32:
        raise TypeError(f"B1 memory dtype must be torch.float32, got {bank.dtype}.")
    if not torch.isfinite(bank).all():
        raise ValueError("B1 memory bank contains non-finite values.")
    if _sha256(bank_path) != bank_hash:
        raise RuntimeError("B1 memory bank changed while being loaded.")
    return bank.contiguous(), bank_path, bank_hash


def _finite_features(features: dict, context: str) -> None:
    for layer in ("layer2", "layer3"):
        if layer not in features:
            raise ValueError(f"Missing {layer} features for {context}.")
        tensor = features[layer]
        if tensor.ndim != 4 or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid or non-finite features for {context}/{layer}.")


def _fit_variant_stats(
    variant: str,
    reference_paths: list[Path],
    target_b2_paths: list[Path],
    extractor,
    transform,
    factor: float,
    stats_dir: Path,
    slug: str,
):
    """Fit or load B2 statistics, keeping B2-B independent of target_b2."""
    stats_dir.mkdir(parents=True, exist_ok=True)
    source_path = stats_dir / "source_stats.pt"
    if variant == "b2_c":
        source = (
            torch.load(source_path, map_location="cpu", weights_only=True)
            if source_path.is_file()
            else covariance_stats(reference_paths, extractor)
        )
    else:
        source = (
            torch.load(source_path, map_location="cpu", weights_only=True)
            if source_path.is_file()
            else compute_feature_stats(reference_paths, extractor)
        )
    if not source_path.is_file():
        _atomic_torch_save(source_path, source)

    if variant == "b2_b":
        return source, None, None

    target_path = stats_dir / f"target_b2_{slug}.pt"
    if target_path.is_file():
        target = torch.load(target_path, map_location="cpu", weights_only=True)
    elif variant == "b2_a":
        target = compute_feature_stats(
            target_b2_paths, extractor,
            lambda image: transform(image, factor),
        )
        _atomic_torch_save(target_path, target)
    else:
        target = covariance_stats(
            target_b2_paths, extractor,
            lambda image: transform(image, factor),
        )
        _atomic_torch_save(target_path, target)
    coral_params = make_alignment(source, target) if variant == "b2_c" else None
    return source, target, coral_params


def _align_features(variant: str, features: dict, source, target, coral_params):
    if variant == "b2_a":
        return align_features(features, source, target)
    if variant == "b2_b":
        return align_features_b2b(features, source)
    if variant == "b2_c":
        return align_coral(features, coral_params)
    raise ValueError(f"Unknown B2 variant: {variant}")


def _score_variant(variant, raw_features, source, target, coral_params, knn, context):
    """Time only this variant's alignment, patch conversion, and B1 k-NN work."""
    started = perf_counter()
    aligned = _align_features(variant, raw_features, source, target, coral_params)
    _finite_features(aligned, f"{variant}/{context}/aligned")
    patches = features_to_patches(aligned)
    if patches.ndim != 2 or patches.shape[1] != FEATURE_DIM:
        raise ValueError(
            f"Expected target patches with {FEATURE_DIM} dimensions; "
            f"got {tuple(patches.shape)}."
        )
    score, patch_scores = score_patches(patches, knn)
    elapsed = perf_counter() - started
    if not math.isfinite(score) or not np.isfinite(patch_scores).all():
        raise ValueError(f"Non-finite score: {variant}/{context}")
    return score, patch_scores, elapsed


def _validate_checkpoint(
    path: Path,
    *,
    category: str,
    variant: str,
    transformation: str,
    factor: float,
    alpha: float,
    seed: int,
    expected_paths: list[Path],
) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"path": "string", "image": "string"})
    required = {
        "category", "variant", "method", "transformation", "factor", "alpha",
        "n", "rank", "seed", "image", "path", "score",
    }
    expected = {_path_text(p) for p in expected_paths}
    if not required.issubset(frame.columns):
        raise ValueError(f"Incomplete calibration checkpoint: {path}")
    if len(frame) != len(expected) or set(frame.path.astype(str)) != expected:
        raise ValueError(f"Checkpoint paths do not match target_b3: {path}")
    if frame.path.duplicated().any() or not np.isfinite(frame.score.to_numpy(float)).all():
        raise ValueError(f"Invalid or duplicate scores in {path}")
    if (
        not frame.category.eq(category).all()
        or not frame.variant.eq(variant).all()
        or not frame.method.eq(METHOD_NAMES[variant]).all()
        or not frame.transformation.eq(transformation).all()
        or not np.allclose(frame.factor, factor, rtol=0, atol=1e-12)
        or not np.allclose(frame.alpha, alpha, rtol=0, atol=1e-12)
        or not frame.n.eq(len(expected_paths)).all()
        or not frame["rank"].eq(conformal_order_rank(len(expected_paths), alpha)).all()
        or not frame.seed.eq(seed).all()
        or not frame.image.eq(frame.path.map(lambda value: Path(value).name)).all()
    ):
        raise ValueError(f"Checkpoint metadata do not match this calibration: {path}")
    return frame


def run_category_calibration(
    category: str = CATEGORY,
    *,
    alpha: float = ALPHA,
    seed: int = SEED,
    feature_extractor=None,
    progress: bool = True,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Calibrate all B2 variants and lighting conditions on target_b3 only."""
    category = str(category).lower()
    if category not in CATEGORIES:
        raise ValueError(f"Unsupported category: {category!r}.")
    if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or not 0 < float(alpha) < 1:
        raise ValueError("alpha must be finite and strictly between 0 and 1.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer (booleans are not accepted).")
    alpha = float(alpha)

    groups = verified_splits(category)
    _validate_partitions(groups)
    reference = list(groups["reference"])
    target_b2 = list(groups["target_b2"])
    target_b3 = list(groups["target_b3"])
    if not reference or not target_b3:
        raise ValueError("reference and target_b3 must both be non-empty.")
    # target_b2 is deliberately not required or read by B2-B, but the split
    # table as a whole has already been checked for overlap by verified_splits.

    memory_bank, bank_path, bank_hash = _load_b1_memory_bank(
        category, expected_reference_images=len(reference)
    )
    knn = fit_knn(memory_bank)
    if feature_extractor is None:
        feature_extractor = load_feature_extractor()

    output_root = RESULTS_DIR / "b1_b2_b3" / category
    output_root.mkdir(parents=True, exist_ok=True)
    conditions = [
        (name, float(factor), transform, _condition_slug(name, factor))
        for name, (transform, factors) in TRANSFORMATIONS.items()
        for factor in factors
    ]
    if len(conditions) != 25:
        raise ValueError(
            f"Expected the 25 conditions defined by B2+B3; found {len(conditions)}."
        )

    config = {
        "schema_version": 1,
        "category": category,
        "phase": "calibrate",
        "methods": METHOD_NAMES,
        "variants": list(VARIANTS),
        "alpha": alpha,
        "seed": int(seed),
        "conditions": [
            {"transformation": name, "factor": factor}
            for name, factor, _, _ in conditions
        ],
        "source_split": "reference",
        "target_fit_split": "target_b2_for_b2_a_and_b2_c_only",
        "calibration_split": "target_b3",
        "test_data_opened": False,
        "split_counts": {name: len(paths) for name, paths in groups.items()},
        "memory_bank_path": _path_text(bank_path),
        "memory_bank_sha256": bank_hash,
        "memory_bank_shape": list(memory_bank.shape),
        "memory_bank_dtype": str(memory_bank.dtype),
        "memory_bank_transformed_by_b2": False,
        "memory_bank_expected_source_split": "reference",
        "memory_bank_builder": "src.b1_patchcore.build_invariant_memory_bank",
        "memory_bank_row_level_provenance_embedded": False,
        "memory_bank_provenance_limitation": (
            "Historical patch-level provenance cannot be independently verified "
            "from the existing artifact."
        ),
        "alignment_targets_reference_feature_space": True,
        "scoring": "maximum Euclidean 1-NN distance over 784 pooled patches",
        "threshold_rule": "k=ceil((n+1)*(1-alpha)); kth ascending score; +inf if k>n",
        "decision_rule": "anomaly_score > threshold",
        "source_statistics": "original reference images only",
        "b2_b_target_b2_used": False,
        "feature_dim": FEATURE_DIM,
    }
    config_path = output_root / "calibration_config.json"
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if old != config:
            raise FileExistsError(
                f"Existing calibration config differs; use a new output location: {config_path}"
            )
    else:
        _atomic_json(config_path, config)

    state_path = output_root / "run_state.json"
    state = {
        "status": "running",
        "category": category,
        "phase": "calibrate",
        "started_or_resumed_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "completed_conditions": 0,
        "total_conditions": len(conditions),
        "completed_variant_conditions": 0,
        "total_variant_conditions": len(conditions) * len(VARIANTS),
        "test_data_opened": False,
    }
    _atomic_json(state_path, state)

    summaries = {variant: {"scores": [], "thresholds": [], "times": []} for variant in VARIANTS}
    completed_condition_slugs: set[str] = set()
    try:
        for condition_index, (transformation, factor, transform, slug) in enumerate(conditions, 1):
            fitted = {}
            for variant in VARIANTS:
                checkpoint_dir = output_root / variant / "checkpoints"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                checkpoint = checkpoint_dir / f"{slug}.csv"
                if checkpoint.is_file():
                    fitted[variant] = None
                    continue
                stats_dir = output_root / variant / "alignment_stats"
                fitted[variant] = _fit_variant_stats(
                    variant, reference, target_b2, feature_extractor, transform,
                    factor, stats_dir, slug,
                )

            records = {variant: [] for variant in VARIANTS if fitted[variant] is not None}
            variant_elapsed = {variant: 0.0 for variant in records}
            # Only target_b3 paths are opened in the scoring loop.
            for image_path in (target_b3 if records else []):
                image = transform(load_image(image_path), factor)
                raw_features = extract_features(preprocess_image(image), feature_extractor)
                _finite_features(raw_features, f"{slug}/{image_path.name}/raw")
                for variant in records:
                    source, target, coral_params = fitted[variant]
                    score, _, elapsed = _score_variant(
                        variant, raw_features, source, target, coral_params,
                        knn, f"{slug}/{image_path.name}",
                    )
                    variant_elapsed[variant] += elapsed
                    records[variant].append({
                        "category": category,
                        "variant": variant,
                        "method": METHOD_NAMES[variant],
                        "transformation": transformation,
                        "factor": factor,
                        "alpha": alpha,
                        "n": len(target_b3),
                        "rank": conformal_order_rank(len(target_b3), alpha),
                        "seed": seed,
                        "image": image_path.name,
                        "path": _path_text(image_path),
                        "score": score,
                    })

            for variant in VARIANTS:
                checkpoint = output_root / variant / "checkpoints" / f"{slug}.csv"
                if fitted[variant] is None:
                    frame = _validate_checkpoint(
                        checkpoint, category=category, variant=variant,
                        transformation=transformation, factor=factor, alpha=alpha,
                        seed=seed, expected_paths=target_b3,
                    )
                else:
                    frame = pd.DataFrame(records[variant])
                    if len(frame) != len(target_b3):
                        raise RuntimeError(f"Incomplete scores for {variant}/{slug}.")
                    _atomic_csv(checkpoint, frame)
                _validate_checkpoint(
                    checkpoint, category=category, variant=variant,
                    transformation=transformation, factor=factor, alpha=alpha,
                    seed=seed, expected_paths=target_b3,
                )
                threshold = conformal_threshold(frame.score.to_numpy(float), alpha)
                summaries[variant]["scores"].append(frame)
                summaries[variant]["thresholds"].append({
                    "category": category,
                    "variant": variant,
                    "method": METHOD_NAMES[variant],
                    "transformation": transformation,
                    "factor": factor,
                    "alpha": alpha,
                    "n": len(frame),
                    "rank_ascending_1based": conformal_order_rank(len(frame), alpha),
                    "threshold": json_safe_threshold(threshold),
                    "threshold_is_infinite": math.isinf(threshold),
                    "decision_rule": "anomaly_score > threshold",
                    "seed": seed,
                })
                summaries[variant]["times"].append({
                    "category": category,
                    "variant": variant,
                    "transformation": transformation,
                    "factor": factor,
                    "n": len(frame),
                    "elapsed_seconds": variant_elapsed.get(variant, 0.0),
                    "scope": "variant-specific B2 alignment, patch conversion, and B1 k-NN scoring; excludes shared image loading and feature extraction",
                    "seed": seed,
                })
            completed_condition_slugs.add(slug)
            state.update({
                "completed_conditions": condition_index,
                "completed_variant_conditions": condition_index * len(VARIANTS),
                "last_completed_condition": slug,
                "updated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            })
            _atomic_json(state_path, state)
            if progress:
                print(
                    f"{category}: {slug} calibrated for B2-A/B/C "
                    f"({condition_index}/{len(conditions)})",
                    flush=True,
                )

        results = {}
        for variant in VARIANTS:
            out = output_root / variant
            out.mkdir(parents=True, exist_ok=True)
            score_frame = pd.concat(summaries[variant]["scores"], ignore_index=True)
            threshold_frame = pd.DataFrame(summaries[variant]["thresholds"])
            time_frame = pd.DataFrame(summaries[variant]["times"])
            if len(threshold_frame) != len(conditions):
                raise RuntimeError(f"Missing condition thresholds for {variant}.")
            _atomic_csv(out / "calibration_scores.csv", score_frame)
            _atomic_csv(out / "conformal_thresholds.csv", threshold_frame)
            _atomic_csv(out / "calibration_time.csv", time_frame)
            _atomic_json(out / "provenance.json", {
                "source_split": "reference",
                "target_fit_split": "target_b2" if variant in ("b2_a", "b2_c") else None,
                "calibration_split": "target_b3",
                "test_data_opened": False,
                "memory_bank_path": _path_text(bank_path),
                "memory_bank_sha256": bank_hash,
                "memory_bank_shape": list(memory_bank.shape),
                "memory_bank_dtype": str(memory_bank.dtype),
                "memory_bank_transformed_by_b2": False,
                "memory_bank_expected_source_split": "reference",
                "memory_bank_builder": "src.b1_patchcore.build_invariant_memory_bank",
                "memory_bank_row_level_provenance_embedded": False,
                "memory_bank_provenance_limitation": (
                    "Historical patch-level provenance cannot be independently verified "
                    "from the existing artifact."
                ),
                "alignment_targets_reference_feature_space": True,
                "reference_paths": [_path_text(p) for p in reference],
                "target_b2_paths": [_path_text(p) for p in target_b2]
                    if variant in ("b2_a", "b2_c") else [],
                "target_b3_paths": [_path_text(p) for p in target_b3],
                "variant": variant,
            })
            results[variant] = {
                "scores": score_frame,
                "thresholds": threshold_frame,
                "times": time_frame,
            }

        if _sha256(bank_path) != bank_hash:
            raise RuntimeError("B1 memory bank changed during calibration.")
        state.update({
            "status": "completed",
            "completed_conditions": len(conditions),
            "completed_variant_conditions": len(conditions) * len(VARIANTS),
            "completed_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "test_data_opened": False,
        })
        _atomic_json(state_path, state)
        return results
    except BaseException as exc:
        state.update({
            "status": "interrupted",
            "updated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "completed_conditions": len(completed_condition_slugs),
            "completed_variant_conditions": len(completed_condition_slugs) * len(VARIANTS),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "test_data_opened": False,
        })
        _atomic_json(state_path, state)
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=CATEGORIES, default=CATEGORY)
    parser.add_argument("--phase", choices=("calibrate",), default="calibrate")
    parser.add_argument("--quiet", action="store_true", help="Disable progress messages.")
    args = parser.parse_args(argv)
    run_category_calibration(args.category, progress=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
