"""Validate and reconstruct the published seed-42 inference resources.

Only reference and target_b2 train partitions are read. Historical metrics,
thresholds, CSV files and manifests are never rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from src.b1_memory_bank import build_category_b1_bank
from src.b2_b3_pipeline import VARIANTS, _condition_slug, _fit_stats
from src.b3_pipeline import SPLITS
from src.config import ARTIFACTS_DIR, CATEGORIES, CORESET_RATIO, DATA_DIR, PROJECT_DIR, RESULTS_DIR, SEED, get_split_images
from src.lighting_shift import TRANSFORMATIONS
from src.patchcore import BATCH_SIZE, build_memory_bank, load_feature_extractor, select_coreset
from src.serving.engine import METHODS, PatchCoreEngine

EXPECTED_BANK_ROWS = {"bottle": 7761, "grid": 12073, "toothbrush": 2038}
FEATURE_DIM = 384


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _conditions():
    return [(name, float(factor), transform, _condition_slug(name, factor))
            for name, (transform, factors) in TRANSFORMATIONS.items() for factor in factors]


def _reference_splits(category: str):
    """Validate train partitions without enumerating or opening test images."""
    path = ARTIFACTS_DIR / f"{category}_splits.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing split table: {path.relative_to(ROOT)}")
    groups = {name: get_split_images(name, path) for name in SPLITS}
    all_paths = [p.resolve() for rows in groups.values() for p in rows]
    if len(all_paths) != len(set(all_paths)):
        raise ValueError(f"Duplicate/overlapping train partitions: {category}")
    train_root = (DATA_DIR / category / "train" / "good").resolve()
    expected = {p.resolve() for p in train_root.glob("*.png")}
    observed = set(all_paths)
    if observed != expected:
        raise ValueError(f"Train partition coverage mismatch for {category}: {len(observed)} != {len(expected)}")
    if not all(p.is_file() for p in groups["reference"] + groups["target_b2"]):
        raise FileNotFoundError(f"Reference/target_b2 image missing for {category}")
    return groups


def _safe_save_tensor(payload, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing resource: {destination.relative_to(ROOT)}")
    fd, name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        torch.save(payload, temporary)
        # Atomic no-replace installation; _fit_stats has stricter equality validation for stats.
        if destination.exists():
            raise FileExistsError(f"Resource appeared during build: {destination}")
        temporary.rename(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _walk_tensors(value, context):
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite tensor in {context}")
        return [tuple(value.shape)]
    if isinstance(value, dict):
        return [shape for key, item in value.items() for shape in _walk_tensors(item, f"{context}.{key}")]
    if isinstance(value, (list, tuple)):
        return [shape for index, item in enumerate(value) for shape in _walk_tensors(item, f"{context}[{index}]")]
    return []


def _check_stats(category: str):
    missing = []
    for variant in VARIANTS:
        folder = RESULTS_DIR / "b2_b3" / category / variant / "alignment_stats"
        source = folder / "source_stats.pt"
        paths = [source]
        if variant in ("b2_a", "b2_c"):
            paths.extend(folder / f"target_b2_{slug}.pt" for _, _, _, slug in _conditions())
        for path in paths:
            if not path.is_file():
                missing.append(path)
                continue
            payload = torch.load(path, map_location="cpu", weights_only=True)
            shapes = _walk_tensors(payload, str(path))
            if not shapes:
                raise ValueError(f"No tensors in B2 stats: {path}")
            if variant in ("b2_a", "b2_b"):
                if any(len(shape) != 1 or shape[0] not in (128, 256) for shape in shapes):
                    raise ValueError(f"Unexpected B2-A/B channel-stat shape: {path}: {shapes}")
            elif any(len(shape) not in (1, 2) or (len(shape) == 1 and shape[0] not in (128, 256))
                     or (len(shape) == 2 and (shape[0] != shape[1] or shape[0] not in (128, 256))) for shape in shapes):
                raise ValueError(f"Unexpected B2-C covariance shape: {path}: {shapes}")
    return missing


def check_resources(raise_on_error: bool = False):
    problems = []
    weights = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    if not weights.is_file():
        problems.append(f"ResNet18 weights missing: {weights}; obtain torchvision ResNet18 DEFAULT weights first")
    for category in CATEGORIES:
        try:
            groups = _reference_splits(category)
            print(f"OK {category}: splits/images reference={len(groups['reference'])}, target_b2={len(groups['target_b2'])}")
        except Exception as exc:
            problems.append(f"{category} split/images: {exc}")
        expected = EXPECTED_BANK_ROWS[category]
        for name in (f"{category}_memory_bank.pt", f"{category}_memory_bank_b1.pt"):
            path = ARTIFACTS_DIR / name
            if not path.is_file():
                problems.append(f"Missing bank: {path.relative_to(ROOT)}")
                continue
            bank = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(bank, torch.Tensor) or tuple(bank.shape) != (expected, FEATURE_DIM) or bank.dtype != torch.float32 or not torch.isfinite(bank).all():
                problems.append(f"Invalid bank type/shape/dtype/values: {path.relative_to(ROOT)}")
        try:
            absent = _check_stats(category)
            problems.extend(f"Missing B2 stats: {p.relative_to(ROOT)}" for p in absent)
        except Exception as exc:
            problems.append(f"{category} B2 stats: {exc}")
        thresholds = [ARTIFACTS_DIR / f"{category}_threshold.json",
                      RESULTS_DIR / "b1_finalisation" / "calibration" / "original_reference" / category / f"{category}_b1_source_threshold.json",
                      RESULTS_DIR / "b3" / category / "conformal_thresholds.csv"]
        thresholds.extend(RESULTS_DIR / "b2_b3" / category / variant / "conformal_thresholds.csv" for variant in VARIANTS)
        thresholds.append(RESULTS_DIR / "b1_finalisation" / "calibration" / "original_reference" / category / "conformal_thresholds.csv")
        for path in thresholds:
            if not path.is_file():
                problems.append(f"Missing historical threshold: {path.relative_to(ROOT)}")
        available = PatchCoreEngine.available_methods(category, weights)
        if available != list(METHODS):
            problems.append(f"{category} methods available {len(available)}/16: {available}")
        else:
            print(f"OK {category}: all 16 seed-42 configurations available")
    if problems:
        print("\nResources to resolve:")
        for item in problems:
            print(f"- {item}")
        if raise_on_error:
            raise SystemExit(2)
        return False
    print("Publication/runtime resources are complete. No files were changed by --check.")
    return True


def _build_vanilla(category, reference, extractor):
    path = ARTIFACTS_DIR / f"{category}_memory_bank.pt"
    if path.exists():
        return
    full = build_memory_bank(reference, extractor, batch_size=BATCH_SIZE)
    bank = select_coreset(full, ratio=CORESET_RATIO, seed=SEED).contiguous()
    if tuple(bank.shape) != (EXPECTED_BANK_ROWS[category], FEATURE_DIM) or not torch.isfinite(bank).all():
        raise ValueError(f"Reconstructed Vanilla bank failed validation: {category}, {tuple(bank.shape)}")
    _safe_save_tensor(bank, path)
    print(f"Created {path.relative_to(ROOT)}: shape={tuple(bank.shape)}, dtype={bank.dtype}")


def prepare_runtime():
    missing_any = False
    weight_path = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    if not weight_path.is_file():
        raise SystemExit(f"ResNet18 weights are required before reconstruction: {weight_path}. Install/download torchvision DEFAULT weights.")
    for category in CATEGORIES:
        groups = _reference_splits(category)
        vanilla = ARTIFACTS_DIR / f"{category}_memory_bank.pt"
        b1 = ARTIFACTS_DIR / f"{category}_memory_bank_b1.pt"
        stats_missing = _check_stats(category)
        missing_any |= not vanilla.is_file() or not b1.is_file() or bool(stats_missing)
    if not missing_any:
        print("Seed-42 runtime resources already exist; preserving them.")
        return check_resources(raise_on_error=True)
    extractor = load_feature_extractor(weight_path)
    for category in CATEGORIES:
        groups = _reference_splits(category)
        _build_vanilla(category, groups["reference"], extractor)
        result = build_category_b1_bank(category, feature_extractor=extractor, artifacts_dir=ARTIFACTS_DIR)
        print(f"{category} B1: {'created' if result.created else 'preserved'}; shape={tuple(result.bank.shape)}")
        for variant in VARIANTS:
            stats_dir = RESULTS_DIR / "b2_b3" / category / variant / "alignment_stats"
            stats_dir.mkdir(parents=True, exist_ok=True)
            for name, factor, transform, slug in _conditions():
                _fit_stats(variant, groups["reference"], groups["target_b2"], extractor,
                           transform, factor, stats_dir, slug)
            print(f"{category} {variant}: alignment statistics ready (reference + target_b2 only)")
    return check_resources(raise_on_error=True)


def prepare_multiseed():
    """Build the twelve analytic banks directly; never call the freeze/full pipeline."""
    from src.b1_augmentation import B1_AUGMENTATION_OPTIONS
    from src.b1_partition_guard import verify_calibration_splits
    from src.b1_patchcore import build_invariant_memory_bank
    from src.config import CORESET_RATIO
    from src.patchcore import build_memory_bank, select_coreset
    from src.phase_d_multiseed import BATCH_SIZE as MS_BATCH, EXPECTED_BANK_ROWS as MS_ROWS, bank_path_for
    from src.b1_memory_bank import B1_CORESET_RATIO

    weights = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    if not weights.is_file():
        raise SystemExit(f"ResNet18 weights are required: {weights}")
    extractor = load_feature_extractor(weights)
    for category in CATEGORIES:
        groups = verify_calibration_splits(category)
        refs = groups["reference"]
        vanilla_full = None
        for seed in (123, 456):
            for family in ("Vanilla", "B1"):
                destination = bank_path_for(seed, category, family)
                if destination.is_file():
                    bank = torch.load(destination, map_location="cpu", weights_only=True)
                else:
                    if family == "Vanilla":
                        if vanilla_full is None:
                            vanilla_full = build_memory_bank(refs, extractor, batch_size=MS_BATCH)
                        bank = select_coreset(vanilla_full, ratio=CORESET_RATIO, seed=seed).contiguous()
                    else:
                        full = build_invariant_memory_bank(refs, extractor, batch_size=MS_BATCH, seed=seed)
                        bank = select_coreset(full, ratio=B1_CORESET_RATIO, seed=seed).contiguous()
                    _safe_save_tensor(bank, destination)
                if tuple(bank.shape) != (MS_ROWS[category], FEATURE_DIM) or not torch.isfinite(bank).all():
                    raise ValueError(f"Invalid multiseed bank: seed={seed}, {category}, {family}, shape={tuple(bank.shape)}")
                print(f"OK seed={seed} {category} {family}: {tuple(bank.shape)}")
        del vanilla_full
    print("Built/validated 12 multiseed banks. No protocol, threshold, CSV or experiment file was written.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Read-only resource and method validation")
    modes.add_argument("--runtime", action="store_true", help="Build missing seed-42 inference resources only")
    modes.add_argument("--multiseed", action="store_true", help="Build optional seed-123/456 memory banks only")
    args = parser.parse_args()
    if args.check:
        return 0 if check_resources() else 2
    if args.runtime:
        prepare_runtime()
        return 0
    prepare_multiseed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
