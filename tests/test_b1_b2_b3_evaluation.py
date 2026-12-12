"""Synthetic unit tests for final B1+B2+B3 evaluation helpers."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

import src.b1_b2_b3_evaluation as evaluation
import src.b1_b2_b3_pipeline as calibration_pipeline


class B1B2B3EvaluationUnitTests(unittest.TestCase):
    def test_loads_category_specific_b1_bank_and_checks_dtype_shape(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts = root / "artifacts"
            artifacts.mkdir()
            bank_path = artifacts / "grid_memory_bank_b1.pt"
            torch.save(torch.zeros((78, 384), dtype=torch.float32), bank_path)
            # A Vanilla bank is present as a trap; the B1 loader must not select it.
            torch.save(torch.ones((78, 384), dtype=torch.float32), artifacts / "grid_memory_bank.pt")
            with mock.patch.object(calibration_pipeline, "ARTIFACTS_DIR", artifacts):
                bank, loaded_path, digest = evaluation._load_b1_memory_bank("grid", 1)
            self.assertEqual(loaded_path, bank_path)
            self.assertEqual(tuple(bank.shape), (78, 384))
            self.assertEqual(bank.dtype, torch.float32)
            self.assertTrue(torch.isfinite(bank).all())
            self.assertTrue(digest)

    def _make_calibration(self, root: Path, variant: str):
        category = "bottle"
        bank_path = root / "artifacts" / "bottle_memory_bank_b1.pt"
        bank_path.parent.mkdir(parents=True, exist_ok=True)
        bank_path.write_bytes(b"synthetic bank identity")
        bank_hash = evaluation._sha256(bank_path)
        reference = [root / "data" / "train" / "good" / "ref.png"]
        target_b2 = [root / "data" / "train" / "good" / "b2.png"]
        target_b3 = [root / "data" / "train" / "good" / f"b3_{index}.png"
                     for index in range(19)]
        splits = {"reference": reference, "target_b2": target_b2, "target_b3": target_b3}
        condition = [("Brightness", factor, lambda image, _factor: image,
                      f"brightness_{str(factor).replace('.', 'p')}") for factor in (0.5, 0.7)]
        calibration = root / "results" / "b1_b2_b3" / category
        (calibration / variant / "alignment_stats").mkdir(parents=True)
        config = {
            "category": category, "phase": "calibrate", "alpha": evaluation.ALPHA,
            "seed": evaluation.SEED, "test_data_opened": False,
            "variants": list(evaluation.VARIANTS), "methods": evaluation.METHOD_NAMES,
            "memory_bank_path": bank_path.relative_to(root).as_posix(),
            "memory_bank_sha256": bank_hash, "memory_bank_shape": [78, 384],
            "memory_bank_dtype": "torch.float32",
            "conditions": [{"transformation": name, "factor": factor}
                           for name, factor, _, _ in condition],
        }
        (calibration / "calibration_config.json").write_text(json.dumps(config), encoding="utf-8")
        target_fit_split = "target_b2" if variant != "b2_b" else None
        provenance = {
            "variant": variant, "source_split": "reference", "target_fit_split": target_fit_split,
            "calibration_split": "target_b3", "test_data_opened": False,
            "memory_bank_path": bank_path.relative_to(root).as_posix(),
            "memory_bank_sha256": bank_hash,
            "memory_bank_shape": [78, 384], "memory_bank_dtype": "torch.float32",
            "memory_bank_transformed_by_b2": False,
            "reference_paths": [path.relative_to(root).as_posix() for path in reference],
            "target_b2_paths": [path.relative_to(root).as_posix() for path in target_b2] if target_fit_split else [],
            "target_b3_paths": [path.relative_to(root).as_posix() for path in target_b3],
        }
        variant_dir = calibration / variant
        (variant_dir / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
        base_threshold = {"b2_a": 0.71, "b2_b": 0.82, "b2_c": 0.93}[variant]
        pd.DataFrame([{
            "category": category, "variant": variant, "transformation": "Brightness",
            "method": evaluation.METHOD_NAMES[variant],
            "factor": factor, "alpha": evaluation.ALPHA, "n": 19,
            "rank_ascending_1based": 19, "threshold": base_threshold + index * 0.01,
            "threshold_is_infinite": False, "decision_rule": "anomaly_score > threshold",
            "seed": evaluation.SEED,
        } for index, factor in enumerate((0.5, 0.7))]).to_csv(
            variant_dir / "conformal_thresholds.csv", index=False)
        stats_dir = variant_dir / "alignment_stats"
        if variant == "b2_c":
            source = {layer: (torch.zeros(channels), torch.eye(channels))
                      for layer, channels in (("layer2", 128), ("layer3", 256))}
        else:
            source = {layer: {"mean": torch.zeros(channels), "std": torch.ones(channels)}
                      for layer, channels in (("layer2", 128), ("layer3", 256))}
        torch.save(source, stats_dir / "source_stats.pt")
        if variant != "b2_b":
            if variant == "b2_c":
                target = {layer: (torch.zeros(channels), torch.eye(channels))
                          for layer, channels in (("layer2", 128), ("layer3", 256))}
            else:
                target = {layer: {"mean": torch.zeros(channels), "std": torch.ones(channels)}
                          for layer, channels in (("layer2", 128), ("layer3", 256))}
            torch.save(target, stats_dir / "target_b2_brightness_0p5.pt")
            torch.save(target, stats_dir / "target_b2_brightness_0p7.pt")
        return category, condition, bank_path, splits

    def test_each_variant_loads_its_own_condition_threshold_and_saved_stats(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for variant, expected, expected2 in (("b2_a", (0.71, True), 0.72),
                                                  ("b2_b", (0.82, False), 0.83),
                                                  ("b2_c", (0.93, True), 0.94)):
                category, conditions, bank_path, splits = self._make_calibration(root, variant)
                with mock.patch.object(evaluation, "PROJECT_DIR", root), \
                     mock.patch.object(evaluation, "RESULTS_DIR", root / "results"):
                    thresholds, source, targets, provenance = evaluation._load_calibration(
                        category, variant, conditions, bank_path,
                        evaluation._sha256(bank_path), [78, 384], splits)
                self.assertEqual(thresholds[("Brightness", 0.5)], expected[0])
                self.assertAlmostEqual(thresholds[("Brightness", 0.7)], expected2)
                self.assertEqual(source.keys(), {"layer2", "layer3"})
                self.assertEqual(targets["brightness_0p5"][0] is not None, expected[1])
                self.assertTrue(provenance["threshold_sha256"])

    def test_condition_transformation_is_the_registered_callable(self):
        conditions = evaluation._conditions()
        name, factor, transform, slug = next(item for item in conditions
                                               if item[0] == "Brightness" and item[1] == 0.5)
        from PIL import Image
        image = Image.new("RGB", (4, 4), color=(100, 100, 100))
        self.assertEqual(slug, "brightness_0p5")
        self.assertTrue(np.asarray(transform(image, factor)).mean() < np.asarray(image).mean())

    def test_map_mask_shape_validation_rejects_mismatch_and_nonfinite_data(self):
        masks = np.zeros((2, 224, 224), dtype=np.uint8)
        evaluation._validate_maps_masks(masks, np.zeros_like(masks, dtype=np.float32))
        with self.assertRaises(ValueError):
            evaluation._validate_maps_masks(masks, np.zeros((2, 28, 28), dtype=np.float32))
        bad = np.zeros_like(masks, dtype=np.float32)
        bad[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            evaluation._validate_maps_masks(masks, bad)

    def test_image_metrics_use_continuous_scores_and_strict_threshold(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.4, 0.6, 0.9])
        predictions = evaluation._strict_prediction(scores, 0.5)
        self.assertEqual(predictions.tolist(), [0, 0, 1, 1])
        masks = np.zeros((4, 224, 224), dtype=np.uint8)
        masks[2:, 80:100, 80:100] = 1
        maps = masks.astype(np.float32) * 0.8
        maps[labels == 0] = 0.1
        metrics = evaluation._metrics(labels, scores, predictions, masks, maps)
        self.assertEqual(metrics["image_auroc"], 1.0)
        self.assertEqual(metrics["average_precision"], 1.0)
        self.assertEqual(metrics["tp"], 2)

    def test_nonfinite_scores_and_thresholds_are_rejected(self):
        with self.assertRaises(ValueError):
            evaluation._strict_prediction([0.1, np.nan], 0.2)
        with self.assertRaises(ValueError):
            evaluation._strict_prediction([0.1], np.inf)

    def test_test_scores_do_not_recalibrate_threshold(self):
        scores = np.array([0.1, 0.9])
        calibrated_threshold = 0.5
        with mock.patch("src.b3_calibration.conformal_threshold", side_effect=AssertionError):
            predictions = evaluation._strict_prediction(scores, calibrated_threshold)
        self.assertEqual(predictions.tolist(), [0, 1])

    def test_result_writer_refuses_to_overwrite_different_existing_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "checkpoint.csv"
            target.write_bytes(b"original")
            with self.assertRaises(FileExistsError):
                evaluation._atomic_bytes(target, b"replacement")
            self.assertEqual(target.read_bytes(), b"original")
            evaluation._atomic_bytes(target, b"original")

    def test_category_output_directory_is_never_replaced_without_resume_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "results" / "bottle"
            output.mkdir(parents=True)
            sentinel = output / "old-result.txt"
            sentinel.write_text("preserve", encoding="utf-8")
            bank_path = root / "artifacts" / "bottle_memory_bank_b1.pt"
            bank_path.parent.mkdir(parents=True)
            bank_path.write_bytes(b"bank")
            calibration = {
                variant: ({(name, factor): 0.5 for name, factor, _, _ in evaluation._conditions()},
                          {}, {slug: (None, None) for _, _, _, slug in evaluation._conditions()}, {})
                for variant in evaluation.VARIANTS
            }
            splits = {name: [] for name in ("reference", "validation", "calibration_source", "target_b2", "target_b3")}
            with mock.patch.object(evaluation, "PROJECT_DIR", root), \
                 mock.patch.object(evaluation, "EVALUATION_ROOT", root / "results"), \
                 mock.patch.object(evaluation, "verified_splits", return_value=splits), \
                 mock.patch.object(evaluation, "_validate_partitions"), \
                 mock.patch.object(evaluation, "_test_paths", return_value=[root / "test.png"]), \
                 mock.patch.object(evaluation, "_load_b1_memory_bank",
                                   return_value=(torch.zeros((1, 384)), bank_path, "hash")), \
                 mock.patch.object(evaluation, "_load_calibration", side_effect=[calibration[v] for v in evaluation.VARIANTS]):
                with self.assertRaises(FileExistsError):
                    evaluation.run_evaluation("bottle")
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")


if __name__ == "__main__":
    unittest.main()
