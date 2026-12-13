"""Strict partition verification and anti-leakage guards for B1 finalisation.

This module intentionally preserves ``src/b3_pipeline.py`` unmodified while
providing a two-stage leakage guard:

1. ``verify_calibration_splits`` validates the five train partitions
   (``reference``, ``validation``, ``calibration_source``, ``target_b2``,
   ``target_b3``) and proves structural disjointness from the ``test/``
   directory purely via resolved path containment — without opening,
   enumerating, or reading any test image pixels, labels, or scores.
2. ``verify_test_splits`` is invoked exclusively during authorized final test
   evaluation and additionally proves explicit set disjointness against all
   train/calibration splits as well as mask completeness.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from src.b3_pipeline import EXPECTED_SPLIT_COUNTS, SPLITS
from src.config import ARTIFACTS_DIR, CATEGORIES, DATA_DIR, PROJECT_DIR, get_split_images
from src.metrics import load_ground_truth

EXPECTED_TEST_COUNTS = {"bottle": 83, "grid": 78, "toothbrush": 42}
EXPECTED_TEST_NORMAL_COUNTS = {"bottle": 20, "grid": 21, "toothbrush": 12}
EXPECTED_TEST_DEFECT_COUNTS = {"bottle": 63, "grid": 57, "toothbrush": 30}
FEATURE_DIM = 384
VIEWS_PER_REFERENCE_IMAGE = 2
PATCHES_PER_IMAGE = 28 * 28
B1_CORESET_RATIO = 0.05


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_posix(path: str | Path, project_dir: str | Path = PROJECT_DIR) -> str:
    """Return a repository-relative POSIX path string."""
    return Path(path).resolve().relative_to(Path(project_dir).resolve()).as_posix()


def verify_calibration_splits(
    category: str,
    splits_path: str | Path | None = None,
    *,
    project_dir: str | Path = PROJECT_DIR,
    data_dir: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
) -> dict[str, list[Path]]:
    """Validate train/calibration partitions WITHOUT accessing the test tree.

    Guarantees:
    - Exact expected counts for all five splits in ``SPLITS``.
    - Zero duplicate paths within or across splits.
    - Every split path resides strictly inside ``<data_dir>/<category>/train/good``.
    - No split path resides inside ``<data_dir>/<category>/test`` (proven by
      pure path containment without calling ``glob``/``rglob``/``stat`` on ``test/``).
    - Exact 1-to-1 coverage of ``train/good/*.png``.
    """
    category = str(category).lower()
    if category not in CATEGORIES:
        raise ValueError(f"Catégorie inconnue : {category!r}")

    project_root = Path(project_dir).resolve()
    data_root = Path(data_dir).resolve() if data_dir is not None else (project_root / "data" / "mvtec_ad")
    art_root = Path(artifacts_dir).resolve() if artifacts_dir is not None else (project_root / "artifacts")
    csv_path = Path(splits_path) if splits_path is not None else (art_root / f"{category}_splits.csv")
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV de partitions absent : {csv_path}")

    train_good_root = (data_root / category / "train" / "good").resolve()
    # data_root is already resolved; avoid calling .resolve() on test_root so even stat() never touches test/.
    test_root = data_root / category / "test"

    groups: dict[str, list[Path]] = {
        name: [Path(p).resolve() for p in get_split_images(name, csv_path, project_root)]
        for name in SPLITS
    }

    expected = EXPECTED_SPLIT_COUNTS[category]
    observed = {name: len(groups[name]) for name in SPLITS}
    if observed != expected:
        raise ValueError(f"Effectifs des partitions inattendus pour {category}: {observed} != {expected}")

    all_paths: list[Path] = []
    seen: set[Path] = set()
    for split_name, paths in groups.items():
        for path in paths:
            if path in seen:
                raise ValueError(f"Doublon ou recouvrement détecté dans les partitions ({split_name}) : {path}")
            # Pure path-tree containment proof: never touches test_root on disk.
            if path == test_root or path.is_relative_to(test_root):
                raise ValueError(f"Fuite test détectée dans le split {split_name} : {path}")
            if not path.is_relative_to(train_good_root):
                raise ValueError(
                    f"Chemin hors de train/good dans le split {split_name} : {path}"
                )
            if not path.is_file():
                raise FileNotFoundError(f"Image absente du disque ({split_name}) : {path}")
            seen.add(path)
            all_paths.append(path)

    train_normal = {p.resolve() for p in train_good_root.glob("*.png")}
    if seen != train_normal:
        raise ValueError(
            f"Les partitions {category} ne couvrent pas exactement train/good "
            f"(partition={len(seen)}, train/good={len(train_normal)})."
        )

    # Explicitly assert independence of target_b2 and target_b3
    if set(groups["target_b2"]) & set(groups["target_b3"]):
        raise ValueError(f"Fuite entre target_b2 et target_b3 pour {category}.")

    return groups


def verify_test_splits(
    category: str,
    train_groups: Mapping[str, list[Path]],
    *,
    project_dir: str | Path = PROJECT_DIR,
    data_dir: str | Path | None = None,
    verify_masks: bool = True,
) -> tuple[list[Path], np.ndarray, list[str], np.ndarray | None]:
    """Validate test images, zero train/test overlap, and ground-truth masks.

    Must ONLY be called during authorized final test evaluation (never during
    memory-bank construction, B2 fitting, or threshold/conformal calibration).
    """
    category = str(category).lower()
    if category not in CATEGORIES:
        raise ValueError(f"Catégorie inconnue : {category!r}")

    project_root = Path(project_dir).resolve()
    data_root = Path(data_dir).resolve() if data_dir is not None else (project_root / "data" / "mvtec_ad")
    test_root = (data_root / category / "test").resolve()
    if not test_root.is_dir():
        raise FileNotFoundError(f"Dossier test absent : {test_root}")

    test_paths = sorted((p.resolve() for p in test_root.rglob("*.png")), key=lambda p: p.as_posix().lower())
    if len(test_paths) != EXPECTED_TEST_COUNTS[category]:
        raise ValueError(
            f"Effectif test inattendu pour {category} : {len(test_paths)} != {EXPECTED_TEST_COUNTS[category]}"
        )

    train_set = {Path(p).resolve() for paths in train_groups.values() for p in paths}
    test_set = set(test_paths)
    if len(test_set) != len(test_paths):
        raise ValueError(f"Doublons dans les chemins test pour {category}.")
    overlap = train_set & test_set
    if overlap:
        raise ValueError(f"Fuite détectée entre train/calibration et test ({category}) : {next(iter(overlap))}")

    defect_types = [p.parent.name for p in test_paths]
    labels = np.asarray([int(d != "good") for d in defect_types], dtype=np.uint8)
    n_normal = int((labels == 0).sum())
    n_defect = int((labels == 1).sum())
    if n_normal != EXPECTED_TEST_NORMAL_COUNTS[category] or n_defect != EXPECTED_TEST_DEFECT_COUNTS[category]:
        raise ValueError(
            f"Répartition normal/défaut inattendue pour {category}: "
            f"{n_normal}/{n_defect} != {EXPECTED_TEST_NORMAL_COUNTS[category]}/{EXPECTED_TEST_DEFECT_COUNTS[category]}"
        )

    masks: np.ndarray | None = None
    if verify_masks:
        gt_dir = data_root / category / "ground_truth"
        loaded_masks = []
        for path, lbl in zip(test_paths, labels):
            mask = load_ground_truth(path, gt_dir)
            if mask.shape != (224, 224) or not np.isfinite(mask).all():
                raise ValueError(f"Masque invalide pour {path}")
            if lbl == 0 and np.any(mask):
                raise ValueError(f"Masque non nul pour image normale : {path}")
            if lbl == 1 and not np.any(mask):
                raise ValueError(f"Masque vide pour image défectueuse : {path}")
            loaded_masks.append(mask)
        masks = np.stack(loaded_masks, axis=0)

    return test_paths, labels, defect_types, masks


def verify_b1_bank(
    category: str,
    expected_reference_images: int | None = None,
    *,
    artifacts_dir: str | Path = ARTIFACTS_DIR,
) -> tuple[torch.Tensor, Path, str, dict]:
    """Load and validate an existing B1 memory bank against equal-budget invariants."""
    category = str(category).lower()
    if category not in CATEGORIES:
        raise ValueError(f"Catégorie inconnue : {category!r}")
    if expected_reference_images is None:
        expected_reference_images = EXPECTED_SPLIT_COUNTS[category]["reference"]

    art_dir = Path(artifacts_dir)
    b1_path = art_dir / f"{category}_memory_bank_b1.pt"
    vanilla_path = art_dir / f"{category}_memory_bank.pt"
    if not b1_path.is_file():
        raise FileNotFoundError(f"Banque mémoire B1 absente : {b1_path}")

    expected_rows = int(
        expected_reference_images * VIEWS_PER_REFERENCE_IMAGE * PATCHES_PER_IMAGE * B1_CORESET_RATIO
    )
    b1_sha = sha256_file(b1_path)
    bank = torch.load(b1_path, map_location="cpu", weights_only=True)
    if not isinstance(bank, torch.Tensor) or bank.ndim != 2:
        raise ValueError(f"Banque B1 invalide (tenseur 2D attendu) : {b1_path}")
    if tuple(bank.shape) != (expected_rows, FEATURE_DIM):
        raise ValueError(
            f"Forme B1 inattendue pour {category}: {tuple(bank.shape)} != {(expected_rows, FEATURE_DIM)}"
        )
    if bank.dtype != torch.float32:
        raise TypeError(f"Dtype B1 attendu float32, obtenu {bank.dtype}")
    if not torch.isfinite(bank).all():
        raise ValueError(f"Valeurs non finies dans la banque B1 : {b1_path}")

    equal_budget_as_vanilla = None
    vanilla_shape = None
    if vanilla_path.is_file():
        v_bank = torch.load(vanilla_path, map_location="cpu", weights_only=True)
        vanilla_shape = list(v_bank.shape)
        equal_budget_as_vanilla = (list(bank.shape) == vanilla_shape)
        if not equal_budget_as_vanilla:
            raise ValueError(
                f"Budget mémoire inégal B1 vs Vanilla pour {category}: {list(bank.shape)} != {vanilla_shape}"
            )
        if torch.equal(bank, v_bank):
            raise ValueError(f"La banque B1 est identique à la banque Vanilla pour {category} !")

    metadata = {
        "category": category,
        "bank_path": str(b1_path),
        "bank_sha256": b1_sha,
        "shape": list(bank.shape),
        "dtype": str(bank.dtype),
        "memory_mib": round(bank.numel() * bank.element_size() / 1024**2, 4),
        "equal_budget_as_vanilla": equal_budget_as_vanilla,
        "vanilla_shape": vanilla_shape,
    }
    return bank.contiguous(), b1_path, b1_sha, metadata
