"""Category-aware, non-overwriting generation of B1 memory banks."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

from src.b1_augmentation import B1_DEFAULT_SEED
from src.b1_patchcore import build_invariant_memory_bank
from src.config import ARTIFACTS_DIR, CATEGORIES, PROJECT_DIR, get_split_images
from src.patchcore import BATCH_SIZE, PATCH_GRID, load_feature_extractor, select_coreset


B1_CORESET_RATIO = 0.05
FEATURE_DIM = 384
VIEWS_PER_REFERENCE_IMAGE = 2
PATCHES_PER_IMAGE = PATCH_GRID[0] * PATCH_GRID[1]


@dataclass(frozen=True)
class MemoryBankBuild:
    category: str
    path: Path
    reference_images: int
    full_patch_count: int
    coreset_patch_count: int
    bank: torch.Tensor
    created: bool


def _validate_bank(bank: torch.Tensor, expected_rows: int, path: Path) -> torch.Tensor:
    if not isinstance(bank, torch.Tensor) or bank.ndim != 2:
        raise ValueError(f"La banque B1 doit être un tenseur 2D : {path}")
    if tuple(bank.shape) != (expected_rows, FEATURE_DIM):
        raise ValueError(
            f"Forme B1 incorrecte pour {path}: {tuple(bank.shape)}, "
            f"attendu ({expected_rows}, {FEATURE_DIM})."
        )
    if bank.dtype != torch.float32:
        raise TypeError(f"La banque B1 doit être torch.float32 : {path} ({bank.dtype}).")
    if not torch.isfinite(bank).all():
        raise ValueError(f"La banque B1 contient des valeurs non finies : {path}")
    return bank.contiguous()


def _atomic_save_without_overwrite(bank: torch.Tensor, target: Path) -> None:
    """Save atomically; the final rename fails if another file appeared meanwhile."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=target.parent, prefix=f".{target.name}.",
            suffix=".tmp", delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        torch.save(bank, temporary_path)
        # os.rename is non-replacing on the Windows target platform.
        if target.exists():
            raise FileExistsError(f"La banque existe déjà et sera préservée : {target}")
        os.rename(temporary_path, target)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def build_category_b1_bank(
    category: str,
    *,
    feature_extractor=None,
    splits_path: str | Path | None = None,
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    project_dir: str | Path = PROJECT_DIR,
    batch_size: int = BATCH_SIZE,
    seed: int = B1_DEFAULT_SEED,
    coreset_ratio: float = B1_CORESET_RATIO,
) -> MemoryBankBuild:
    """Build or validate one category bank using only its CSV ``reference`` split.

    Existing banks are validated and returned without invoking the extractor or
    writing to disk. New banks use the validated B1 protocol and are never
    allowed to replace an existing artifact.
    """
    category = str(category).lower()
    if category not in CATEGORIES:
        raise ValueError(f"Catégorie non prise en charge : {category!r}.")
    if coreset_ratio != B1_CORESET_RATIO:
        raise ValueError(f"Le ratio de coreset B1 est fixé à {B1_CORESET_RATIO:.0%}.")
    if seed != B1_DEFAULT_SEED:
        raise ValueError(f"La seed B1 est fixée à {B1_DEFAULT_SEED}.")

    project_dir = Path(project_dir).resolve()
    artifacts_dir = Path(artifacts_dir)
    splits_path = Path(splits_path) if splits_path is not None else (
        artifacts_dir / f"{category}_splits.csv"
    )
    reference_paths = get_split_images("reference", splits_path, project_dir)
    if not reference_paths:
        raise ValueError(f"Le split reference est vide pour {category}.")

    allowed_root = (project_dir / "data" / "mvtec_ad" / category / "train" / "good").resolve()
    resolved_reference = [Path(path).resolve() for path in reference_paths]
    if len(resolved_reference) != len(set(resolved_reference)):
        raise ValueError(f"Le split reference contient des chemins dupliqués pour {category}.")
    for path in resolved_reference:
        if not path.is_relative_to(allowed_root):
            raise ValueError(
                f"Chemin hors des images normales train/good de {category} dans reference: {path}"
            )
        if not path.is_file():
            raise FileNotFoundError(f"Image reference absente : {path}")

    full_patch_count = (
        len(resolved_reference) * VIEWS_PER_REFERENCE_IMAGE * PATCHES_PER_IMAGE
    )
    expected_rows = int(full_patch_count * B1_CORESET_RATIO)
    target = artifacts_dir / f"{category}_memory_bank_b1.pt"
    if target.exists():
        existing = torch.load(target, map_location="cpu", weights_only=True)
        bank = _validate_bank(existing, expected_rows, target)
        return MemoryBankBuild(
            category, target, len(resolved_reference), full_patch_count,
            len(bank), bank, False,
        )

    if feature_extractor is None:
        feature_extractor = load_feature_extractor()
    full_bank = build_invariant_memory_bank(
        resolved_reference, feature_extractor, batch_size=batch_size, seed=seed
    )
    if tuple(full_bank.shape) != (full_patch_count, FEATURE_DIM):
        raise ValueError(
            f"Extraction B1 incohérente pour {category}: {tuple(full_bank.shape)}, "
            f"attendu ({full_patch_count}, {FEATURE_DIM})."
        )
    if full_bank.dtype != torch.float32 or not torch.isfinite(full_bank).all():
        raise ValueError("L'extraction B1 doit être finie et de type torch.float32.")

    bank = select_coreset(full_bank, ratio=B1_CORESET_RATIO, seed=seed)
    bank = _validate_bank(bank, expected_rows, target)
    _atomic_save_without_overwrite(bank, target)
    return MemoryBankBuild(
        category, target, len(resolved_reference), full_patch_count,
        len(bank), bank, True,
    )
