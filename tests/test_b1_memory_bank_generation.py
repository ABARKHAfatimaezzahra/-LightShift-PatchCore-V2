"""Offline unit tests for category-aware B1 bank generation."""

import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

import src.b1_memory_bank as b1_memory
import src.b1_b2_b3_pipeline as combined_pipeline
from src.config import CATEGORIES


class B1MemoryBankGenerationTests(unittest.TestCase):
    def _write_split(self, project: Path, category: str, references: int = 2) -> Path:
        good_dir = project / "data" / "mvtec_ad" / category / "train" / "good"
        good_dir.mkdir(parents=True, exist_ok=True)
        split_path = project / "artifacts" / f"{category}_splits.csv"
        split_path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for index in range(references):
            relative = Path("data") / "mvtec_ad" / category / "train" / "good" / f"{index}.png"
            (project / relative).touch()
            rows.append((f"{index}.png", relative.as_posix(), "reference"))
        rows.append(("heldout.png", f"data/mvtec_ad/{category}/train/good/heldout.png", "validation"))
        rows.append(("test.png", f"data/mvtec_ad/{category}/test/good/test.png", "test"))
        with split_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image", "path", "split"))
            writer.writerows(rows)
        return split_path

    @staticmethod
    def _fake_full_bank(paths, feature_extractor, batch_size, seed):
        generator = torch.Generator().manual_seed(seed)
        return torch.rand(
            len(paths) * b1_memory.VIEWS_PER_REFERENCE_IMAGE
            * b1_memory.PATCHES_PER_IMAGE,
            b1_memory.FEATURE_DIM,
            generator=generator,
        )

    def test_generates_each_supported_category_from_reference_only(self):
        for category in CATEGORIES:
            with self.subTest(category=category), tempfile.TemporaryDirectory() as tmp:
                project = Path(tmp)
                splits = self._write_split(project, category, references=2)
                extractor = object()
                with mock.patch.object(
                    b1_memory, "build_invariant_memory_bank", side_effect=self._fake_full_bank
                ) as build_full:
                    result = b1_memory.build_category_b1_bank(
                        category, feature_extractor=extractor, splits_path=splits,
                        artifacts_dir=project / "artifacts", project_dir=project,
                    )
                passed_paths = build_full.call_args.args[0]
                self.assertEqual(len(passed_paths), 2)
                self.assertTrue(all("train" in path.parts and "good" in path.parts for path in passed_paths))
                self.assertTrue(all(path.name != "heldout.png" for path in passed_paths))
                self.assertEqual(result.reference_images, 2)
                self.assertEqual(result.full_patch_count, 3136)
                self.assertEqual(result.coreset_patch_count, int(3136 * 0.05))
                self.assertEqual(tuple(result.bank.shape), (156, 384))
                self.assertEqual(result.bank.dtype, torch.float32)
                self.assertTrue(torch.isfinite(result.bank).all())
                self.assertTrue(result.created)

    def test_fixed_ratio_seed_and_feature_dimension(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            split = self._write_split(project, "grid", references=1)
            first_dir, second_dir = project / "artifacts_a", project / "artifacts_b"
            with mock.patch.object(
                b1_memory, "build_invariant_memory_bank", side_effect=self._fake_full_bank
            ) as build_full:
                first = b1_memory.build_category_b1_bank(
                    "grid", feature_extractor=object(), splits_path=split,
                    artifacts_dir=first_dir, project_dir=project,
                )
                second = b1_memory.build_category_b1_bank(
                    "grid", feature_extractor=object(), splits_path=split,
                    artifacts_dir=second_dir, project_dir=project,
                )
            self.assertEqual(build_full.call_args.kwargs["seed"], 42)
            self.assertTrue(torch.equal(first.bank, second.bank))
            self.assertEqual(tuple(first.bank.shape), (78, 384))
            with self.assertRaisesRegex(ValueError, "ratio de coreset B1"):
                b1_memory.build_category_b1_bank(
                    "grid", splits_path=split, artifacts_dir=project / "bad_ratio",
                    project_dir=project, coreset_ratio=0.10,
                )

    def test_existing_category_bank_is_validated_and_never_rebuilt(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            split = self._write_split(project, "toothbrush", references=1)
            artifacts = project / "artifacts"
            artifacts.mkdir(exist_ok=True)
            target = artifacts / "toothbrush_memory_bank_b1.pt"
            torch.save(torch.ones(78, 384), target)
            before = hashlib.sha256(target.read_bytes()).digest()
            with mock.patch.object(b1_memory, "build_invariant_memory_bank") as builder:
                result = b1_memory.build_category_b1_bank(
                    "toothbrush", splits_path=split, artifacts_dir=artifacts,
                    project_dir=project,
                )
            builder.assert_not_called()
            self.assertFalse(result.created)
            self.assertEqual(hashlib.sha256(target.read_bytes()).digest(), before)

    def test_existing_bottle_bank_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            split = self._write_split(project, "bottle", references=99)
            artifacts = project / "artifacts"
            artifacts.mkdir(exist_ok=True)
            target = artifacts / "bottle_memory_bank_b1.pt"
            torch.save(torch.zeros(7761, 384), target)
            before = hashlib.sha256(target.read_bytes()).digest()
            with mock.patch.object(b1_memory, "build_invariant_memory_bank") as builder:
                result = b1_memory.build_category_b1_bank(
                    "bottle", splits_path=split, artifacts_dir=artifacts,
                    project_dir=project,
                )
            builder.assert_not_called()
            self.assertFalse(result.created)
            self.assertEqual(tuple(result.bank.shape), (7761, 384))
            self.assertEqual(hashlib.sha256(target.read_bytes()).digest(), before)

    def test_combined_pipeline_loads_each_category_bank_with_derived_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = Path(tmp)
            with mock.patch.object(combined_pipeline, "ARTIFACTS_DIR", artifacts):
                for category, references in zip(CATEGORIES, (99, 154, 26)):
                    expected_rows = int(references * 2 * 784 * 0.05)
                    path = artifacts / f"{category}_memory_bank_b1.pt"
                    torch.save(torch.zeros(expected_rows, 384), path)
                    bank, actual_path, _ = combined_pipeline._load_b1_memory_bank(
                        category, expected_reference_images=references
                    )
                    self.assertEqual(actual_path, path)
                    self.assertEqual(tuple(bank.shape), (expected_rows, 384))
                    self.assertEqual(bank.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
