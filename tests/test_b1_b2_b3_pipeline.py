"""Focused lightweight checks for the B1+B2+B3 calibration helpers."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import src.b1_b2_b3_pipeline as b1_b2_b3
import src.b3_pipeline as b3_pipeline


class B1B2B3TimingTests(unittest.TestCase):
    def test_variant_timings_are_measured_in_separate_windows(self):
        features = {
            "layer2": torch.zeros(1, 1, 2, 2),
            "layer3": torch.zeros(1, 1, 2, 2),
        }
        patches = torch.zeros(1, b1_b2_b3.FEATURE_DIM)
        with (
            mock.patch.object(b1_b2_b3, "perf_counter", side_effect=[10.0, 12.0, 100.0, 105.0]),
            mock.patch.object(b1_b2_b3, "_align_features", return_value=features),
            mock.patch.object(b1_b2_b3, "features_to_patches", return_value=patches),
            mock.patch.object(
                b1_b2_b3, "score_patches",
                return_value=(1.0, np.array([1.0], dtype=np.float64)),
            ),
        ):
            _, _, elapsed_a = b1_b2_b3._score_variant(
                "b2_a", features, None, None, None, object(), "condition/image-a"
            )
            _, _, elapsed_b = b1_b2_b3._score_variant(
                "b2_b", features, None, None, None, object(), "condition/image-b"
            )
        self.assertEqual(elapsed_a, 2.0)
        self.assertEqual(elapsed_b, 5.0)


class StrictSplitVerificationTests(unittest.TestCase):
    @unittest.expectedFailure
    def test_verified_splits_never_enumerates_test_directory(self):
        """Provenance: latifa-audit/latifa@f802bbb.

        Expected incompatibility with frozen historical src/b3_pipeline.py:74, which
        enumerates ``data/<category>/test`` via ``.rglob('*.png')`` to assert train/test
        disjointness and is intentionally preserved unmodified per Phase C protocol.

        Active non-regressive guarantee for the B1 pipeline:
        ``src.b1_partition_guard.verified_train_splits_no_test_access`` enforces both
        partition integrity and zero syscalls on ``test/`` (verified across bottle,
        grid, and toothbrush by
        ``tests/test_b1_finalisation.py::test_b1_calibration_pipeline_never_touches_test_tree_including_stat_exists_open``).
        """
        split_names = b3_pipeline.SPLITS
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "data"
            train_dir = data_dir / "bottle" / "train" / "good"
            train_dir.mkdir(parents=True)
            groups = {}
            index = 0
            for split_name in split_names:
                path = train_dir / f"{index}.png"
                path.touch()
                groups[split_name] = [path]
                index += 1

            test_root = (data_dir / "bottle" / "test").resolve()

            def guard_path_method(method_name):
                original_method = getattr(Path, method_name)

                def guarded(path, *args, **kwargs):
                    if path == test_root or test_root in path.parents:
                        raise AssertionError(
                            f"verified_splits accessed the test tree via {method_name}"
                        )
                    return original_method(path, *args, **kwargs)

                return guarded

            with (
                mock.patch.object(b3_pipeline, "CATEGORIES", ["bottle"]),
                mock.patch.object(
                    b3_pipeline, "EXPECTED_SPLIT_COUNTS",
                    {"bottle": {name: 1 for name in split_names}},
                ),
                mock.patch.object(b3_pipeline, "DATA_DIR", data_dir),
                mock.patch.object(
                    b3_pipeline, "get_split_images",
                    side_effect=lambda name, _csv: groups[name],
                ),
                mock.patch.object(Path, "glob", guard_path_method("glob")),
                mock.patch.object(Path, "rglob", guard_path_method("rglob")),
                mock.patch.object(Path, "iterdir", guard_path_method("iterdir")),
                mock.patch.object(Path, "open", guard_path_method("open")),
                mock.patch.object(Path, "is_file", guard_path_method("is_file")),
                mock.patch.object(Path, "exists", guard_path_method("exists")),
                mock.patch.object(Path, "stat", guard_path_method("stat")),
            ):
                verified = b3_pipeline.verified_splits("bottle", root / "unused.csv")

        self.assertEqual(set(verified), set(split_names))
        all_paths = [path.resolve() for paths in verified.values() for path in paths]
        self.assertEqual(len(all_paths), len(set(all_paths)))


if __name__ == "__main__":
    unittest.main()
