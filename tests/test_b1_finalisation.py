"""Comprehensive unit and scientific integrity tests for B1 finalisation."""

from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from src.b1_ablation_and_stats import (
    _holm_bonferroni,
    compute_factorial_ablations,
    run_sixteen_method_bootstrap,
)
from src.b1_augmentation import B1_DEFAULT_SEED, assign_balanced_augmentations
from src.b1_partition_guard import (
    EXPECTED_TEST_COUNTS,
    verify_b1_bank,
    verify_calibration_splits,
    verify_test_splits,
)
from src.b1_sixteen_pipeline import (
    METHOD_FACTORS,
    SIXTEEN_METHODS,
    aggregate_metrics_table,
    method_budget_record,
)
from src.b1_source_calibration import (
    B1_SCORING_VARIANTS,
    all_conditions,
    load_b2_alignment_bundle,
    score_image_all_b1_variants,
)
from src.b3_calibration import conformal_order_rank, conformal_predict, conformal_threshold, json_safe_threshold
from src.config import ALPHA, ARTIFACTS_DIR, CATEGORIES, RESULTS_DIR


class B1BankIntegrityTests(unittest.TestCase):
    def test_all_three_b1_banks_exist_finite_float32_equal_budget_and_distinct_from_vanilla(self):
        expected_rows = {"bottle": 7761, "grid": 12073, "toothbrush": 2038}
        for cat in CATEGORIES:
            with self.subTest(category=cat):
                bank, path, sha, meta = verify_b1_bank(cat)
                self.assertTrue(path.is_file())
                self.assertEqual(tuple(bank.shape), (expected_rows[cat], 384))
                self.assertEqual(bank.dtype, torch.float32)
                self.assertTrue(torch.isfinite(bank).all())
                self.assertTrue(meta["equal_budget_as_vanilla"])
                self.assertEqual(len(sha), 64)

    def test_b1_augmentation_assignment_reproducible_and_balanced(self):
        fake_paths = [Path(f"img_{i:03d}.png") for i in range(99)]
        a1 = assign_balanced_augmentations(fake_paths, seed=B1_DEFAULT_SEED)
        a2 = assign_balanced_augmentations(fake_paths, seed=B1_DEFAULT_SEED)
        self.assertEqual(a1, a2)
        counts = {}
        for item in a1:
            key = (item.transformation, item.factor)
            counts[key] = counts.get(key, 0) + 1
        self.assertEqual(len(counts), 10)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)


class PartitionGuardAntiLeakageTests(unittest.TestCase):
    def test_verify_calibration_splits_passes_all_categories_without_accessing_test_tree(self):
        for cat in CATEGORIES:
            with self.subTest(category=cat):
                test_root = (Path("data") / "mvtec_ad" / cat / "test").resolve()

                def guard(method_name):
                    orig = getattr(Path, method_name)

                    def wrapped(path, *args, **kwargs):
                        resolved = path.resolve()
                        if resolved == test_root or resolved.is_relative_to(test_root):
                            raise AssertionError(f"Calibration accessed test tree via {method_name}: {path}")
                        return orig(path, *args, **kwargs)

                    return wrapped

                with (
                    mock.patch.object(Path, "glob", guard("glob")),
                    mock.patch.object(Path, "rglob", guard("rglob")),
                    mock.patch.object(Path, "iterdir", guard("iterdir")),
                    mock.patch.object(Path, "open", guard("open")),
                ):
                    groups = verify_calibration_splits(cat)
                self.assertEqual(set(groups["target_b2"]) & set(groups["target_b3"]), set())
                self.assertEqual(set(groups["reference"]) & set(groups["target_b3"]), set())
                self.assertEqual(set(groups["calibration_source"]) & set(groups["target_b3"]), set())

    def test_verify_calibration_splits_rejects_test_path_leakage_in_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir = root / "data" / "mvtec_ad" / "toothbrush" / "train" / "good"
            test_dir = root / "data" / "mvtec_ad" / "toothbrush" / "test" / "good"
            train_dir.mkdir(parents=True)
            test_dir.mkdir(parents=True)
            leaked_test = test_dir / "000.png"
            leaked_test.touch()
            rows = []
            idx = 0
            for split_name, count in (("reference", 26), ("validation", 5), ("calibration_source", 5), ("target_b2", 5), ("target_b3", 19)):
                for j in range(count):
                    if split_name == "target_b3" and j == 0:
                        rel = "data/mvtec_ad/toothbrush/test/good/000.png"
                    else:
                        p = train_dir / f"{idx:03d}.png"
                        p.touch()
                        rel = f"data/mvtec_ad/toothbrush/train/good/{idx:03d}.png"
                        idx += 1
                    rows.append((Path(rel).name, rel, split_name))
            csv_path = root / "artifacts" / "toothbrush_splits.csv"
            csv_path.parent.mkdir(parents=True)
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(("image", "path", "split"))
                w.writerows(rows)
            with self.assertRaisesRegex(ValueError, "Fuite test"):
                verify_calibration_splits("toothbrush", splits_path=csv_path, project_dir=root)

    def test_verify_test_splits_counts_disjointness_and_masks(self):
        for cat in CATEGORIES:
            with self.subTest(category=cat):
                train_groups = verify_calibration_splits(cat)
                test_paths, labels, defects, masks = verify_test_splits(cat, train_groups, verify_masks=True)
                self.assertEqual(len(test_paths), EXPECTED_TEST_COUNTS[cat])
                self.assertEqual(masks.shape, (EXPECTED_TEST_COUNTS[cat], 224, 224))
                self.assertEqual(set(test_paths) & {p for ps in train_groups.values() for p in ps}, set())


class ConformalAndScoringInvarianceTests(unittest.TestCase):
    def test_conformal_rank_infinite_threshold_and_strict_rule(self):
        # n=18 at alpha=0.05 -> k=19 > 18 -> +inf
        self.assertEqual(conformal_order_rank(18, 0.05), 19)
        self.assertTrue(math.isinf(conformal_threshold(np.linspace(1.0, 2.0, 18), 0.05)))
        self.assertIsNone(json_safe_threshold(math.inf))
        # n=19 -> k=19 -> max score
        scores19 = np.linspace(1.0, 2.0, 19)
        t19 = conformal_threshold(scores19, 0.05)
        self.assertAlmostEqual(t19, 2.0)
        # Strict decision: score == threshold must be 0 (normal)
        preds = conformal_predict([1.999, 2.0, 2.0001], t19)
        self.assertEqual(preds.tolist(), [False, False, True])
        # n=50 -> k=49
        self.assertEqual(conformal_order_rank(50, 0.05), 49)

    def test_batched_four_variant_scoring_matches_individual_calls(self):
        from PIL import Image
        from src.b2_alignment import align_coral, align_features, align_features_b2b
        from src.patchcore import features_to_patches, fit_knn, score_patches

        rng = torch.Generator().manual_seed(7)
        bank = torch.randn(40, 384, generator=rng)
        knn = fit_knn(bank)
        fake_feats = {
            "layer2": torch.randn(1, 128, 28, 28, generator=rng),
            "layer3": torch.randn(1, 256, 14, 14, generator=rng),
        }
        src_ab = {
            "layer2": {"mean": torch.zeros(128), "std": torch.ones(128)},
            "layer3": {"mean": torch.zeros(256), "std": torch.ones(256)},
        }
        tgt_a = {
            "layer2": {"mean": torch.full((128,), 0.2), "std": torch.full((128,), 1.3)},
            "layer3": {"mean": torch.full((256,), -0.1), "std": torch.full((256,), 0.8)},
        }
        coral_params = {
            "layer2": (torch.zeros(128), torch.zeros(128), torch.eye(128)),
            "layer3": (torch.zeros(256), torch.zeros(256), torch.eye(256)),
        }
        bundle = {"source_ab": src_ab, "target_a": tgt_a, "coral_params": coral_params}
        dummy_img = Image.new("RGB", (224, 224), color=(120, 120, 120))

        with mock.patch("src.b1_source_calibration.extract_features", return_value=fake_feats):
            scores_batched, patches_batched, _ = score_image_all_b1_variants(
                dummy_img, object(), knn, bundle, return_patch_scores=True
            )

        expected_feats = {
            "b1": fake_feats,
            "b1_b2_a": align_features(fake_feats, src_ab, tgt_a),
            "b1_b2_b": align_features_b2b(fake_feats, src_ab),
            "b1_b2_c": align_coral(fake_feats, coral_params),
        }
        for v in B1_SCORING_VARIANTS:
            s_ref, p_ref = score_patches(features_to_patches(expected_feats[v]), knn)
            self.assertAlmostEqual(scores_batched[v], s_ref, places=6)
            np.testing.assert_allclose(patches_batched[v], p_ref, rtol=1e-6, atol=1e-6)

    def test_historical_b2_alignment_bundle_loads_for_all_categories(self):
        for cat in CATEGORIES:
            bundle = load_b2_alignment_bundle(cat, "brightness_0p7", source_stats_mode="original_reference")
            self.assertEqual(set(bundle["source_ab"]), {"layer2", "layer3"})
            self.assertEqual(set(bundle["target_a"]), {"layer2", "layer3"})
            self.assertEqual(set(bundle["coral_params"]), {"layer2", "layer3"})
            self.assertTrue(bundle["provenance"]["reused_historical"])


class AggregationAblationAndBootstrapTests(unittest.TestCase):
    def _synthetic_16_method_data(self):
        conds = all_conditions()[:4]  # 2 perturbed + 1 neutral etc.; ensure both neutral and perturbed
        conds = [c for c in all_conditions() if c[3] in ("brightness_0p5", "brightness_1", "contrast_0p5", "gamma_1")]
        metric_rows = []
        pred_rows = []
        rng = np.random.default_rng(123)
        for cat in CATEGORIES:
            paths = [f"{cat}/good/{i}.png" for i in range(6)] + [f"{cat}/defect/{i}.png" for i in range(6)]
            labels = [0] * 6 + [1] * 6
            for m_idx, method in enumerate(SIXTEEN_METHODS):
                bank, align, use_b3 = METHOD_FACTORS[method]
                for name, factor, _, slug, is_neutral in conds:
                    base_scores = np.array([0.2 + 0.05 * i for i in range(6)] + [0.8 + 0.05 * i for i in range(6)])
                    thr = 0.55 if use_b3 else 0.40
                    preds = (base_scores > thr).astype(int)
                    tp = int(((preds == 1) & (np.array(labels) == 1)).sum())
                    fp = int(((preds == 1) & (np.array(labels) == 0)).sum())
                    tn = int(((preds == 0) & (np.array(labels) == 0)).sum())
                    fn = int(((preds == 0) & (np.array(labels) == 1)).sum())
                    fpr = fp / (fp + tn)
                    rec = tp / (tp + fn)
                    prec = tp / (tp + fp) if (tp + fp) else 0.0
                    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
                    metric_rows.append({
                        "category": cat, "method": method, "memory_bank": bank, "alignment": align, "uses_b3": use_b3,
                        "transformation": name, "factor": factor, "condition_slug": slug, "neutral": is_neutral,
                        "severity_order": 0 if is_neutral else 2, "threshold": thr, "threshold_is_infinite": False,
                        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                        "accuracy": (tp + tn) / 12.0, "precision": prec, "recall": rec, "f1_score": f1,
                        "fpr": fpr, "fnr": 1.0 - rec, "specificity": 1.0 - fpr,
                        "image_auroc": 0.95 + 0.001 * (m_idx % 4), "average_precision": 0.96,
                        "pixel_auroc": 0.94, "aupro": 0.85,
                        "fpr_minus_alpha": fpr - ALPHA, "abs_fpr_minus_alpha": abs(fpr - ALPHA),
                    })
                    for p, lbl, sc, pr in zip(paths, labels, base_scores, preds):
                        pred_rows.append({
                            "category": cat, "method": method, "memory_bank": bank, "alignment": align, "uses_b3": use_b3,
                            "transformation": name, "factor": factor, "condition_slug": slug, "neutral": is_neutral,
                            "severity_order": 0 if is_neutral else 2, "image": Path(p).name, "path": p,
                            "defect_type": "good" if lbl == 0 else "defect", "label": lbl,
                            "score": float(sc), "threshold": thr, "prediction": int(pr),
                        })
        return pd.DataFrame(metric_rows), pd.DataFrame(pred_rows)

    def test_aggregation_ablations_and_bootstrap_reproducibility(self):
        m_df, p_df = self._synthetic_16_method_data()
        g_sum, c_sum, f_sum, s_sum = aggregate_metrics_table(m_df)
        self.assertEqual(set(g_sum["scope"]), {"photometric_shifts", "all_conditions", "neutral_conditions"})
        self.assertEqual(len(g_sum[g_sum["scope"] == "photometric_shifts"]), 16)

        ab = compute_factorial_ablations(g_sum, c_sum)
        # B3 contribution must have delta_image_auroc == 0 by construction
        b3_rows = ab["ablations"][ab["ablations"]["ablation_block"] == "B3_contribution"]
        self.assertTrue(np.allclose(b3_rows["delta_image_auroc"].to_numpy(float), 0.0))

        b1 = run_sixteen_method_bootstrap(p_df, n_replicates=200, seed=99, scopes=("photometric_shifts",))
        b2 = run_sixteen_method_bootstrap(p_df, n_replicates=200, seed=99, scopes=("photometric_shifts",))
        pd.testing.assert_frame_equal(b1["method_cis"], b2["method_cis"])
        pd.testing.assert_frame_equal(b1["contrasts"], b2["contrasts"])

    def test_holm_bonferroni_monotonicity_and_bounds(self):
        raw = [0.001, 0.04, 0.03, 0.20]
        adj = _holm_bonferroni(raw)
        self.assertEqual(len(adj), 4)
        self.assertAlmostEqual(adj[0], 0.004)
        self.assertAlmostEqual(adj[2], 0.09)
        self.assertAlmostEqual(adj[1], 0.09)  # step-down monotonicity enforced
        self.assertAlmostEqual(adj[3], 0.20)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in adj))

    def test_budget_records_distinguish_b2_b3_and_bank_sizes(self):
        b_b1 = method_budget_record("bottle", "B1")
        b_b1_b2a_b3 = method_budget_record("bottle", "B1+B2-A+B3")
        b_b1_b2b_b3 = method_budget_record("bottle", "B1+B2-B+B3")
        self.assertEqual(b_b1["n_total_target"], 0)
        self.assertEqual(b_b1["n_reference_views_for_bank"], 198)
        self.assertEqual(b_b1_b2a_b3["n_target_b2"], 20)
        self.assertEqual(b_b1_b2a_b3["n_target_b3"], 50)
        self.assertEqual(b_b1_b2a_b3["n_total_target"], 70)
        self.assertEqual(b_b1_b2b_b3["n_target_b2"], 0)
        self.assertEqual(b_b1_b2b_b3["n_total_target"], 50)


class HistoricalIntegrityBaselineTests(unittest.TestCase):
    def test_historical_sha256_baseline_exists_and_protects_key_artifacts(self):
        baseline_path = RESULTS_DIR / "b1_finalisation" / "historical_integrity_baseline.json"
        self.assertTrue(baseline_path.is_file())
        data = json.loads(baseline_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(data["protected_file_count"], 1000)
        for cat in CATEGORIES:
            self.assertIn(f"artifacts/{cat}_memory_bank.pt", data["files"])
            self.assertIn(f"artifacts/{cat}_threshold.json", data["files"])
            self.assertIn(f"artifacts/{cat}_splits.csv", data["files"])


class B1CalibrationAntiLeakageAndCheckpointResumeTests(unittest.TestCase):
    """Addresses Latifa's strict non-enumeration test on the new B1 pipeline
    WITHOUT removing historical train/test protections in src/b3_pipeline.py."""

    def test_b1_calibration_pipeline_never_touches_test_tree_including_stat_exists_open(self):
        """Proves verify_calibration_splits never opens, enumerates, stats, or checks test/."""
        import os

        for cat in CATEGORIES:
            with self.subTest(category=cat):
                test_root_norm = os.path.normcase(os.path.abspath(str(Path("data") / "mvtec_ad" / cat / "test")))

                def guard(method_name):
                    orig = getattr(Path, method_name)

                    def wrapped(path, *args, **kwargs):
                        p_norm = os.path.normcase(os.path.abspath(str(path)))
                        if p_norm == test_root_norm or p_norm.startswith(test_root_norm + os.sep):
                            raise AssertionError(
                                f"B1 calibration guard accessed test tree via {method_name}: {path}"
                            )
                        return orig(path, *args, **kwargs)

                    return wrapped

                with (
                    mock.patch.object(Path, "glob", guard("glob")),
                    mock.patch.object(Path, "rglob", guard("rglob")),
                    mock.patch.object(Path, "iterdir", guard("iterdir")),
                    mock.patch.object(Path, "open", guard("open")),
                    mock.patch.object(Path, "is_file", guard("is_file")),
                    mock.patch.object(Path, "exists", guard("exists")),
                    mock.patch.object(Path, "stat", guard("stat")),
                ):
                    groups = verify_calibration_splits(cat)
                self.assertEqual(set(groups.keys()), {"reference", "validation", "calibration_source", "target_b2", "target_b3"})

    def test_checkpoint_resume_reuses_and_avoids_duplicate_rows_and_invalidates_on_alpha_change(self):
        from src.b1_source_calibration import run_b1_shared_conformal_calibration

        single_cond = [c for c in all_conditions() if c[3] == "brightness_1"]
        call_counter = {"n": 0}

        def fake_score(*args, **kwargs):
            call_counter["n"] += 1
            v = 1.0 + 0.01 * call_counter["n"]
            return (
                {"b1": v, "b1_b2_a": v + 0.1, "b1_b2_b": v + 0.2, "b1_b2_c": v + 0.3},
                None,
                {"cnn_ms": 1.0, "align_and_patches_ms": 0.5, "knn_ms": 0.5, "total_ms": 2.0},
            )

        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            with (
                mock.patch("src.b1_source_calibration.score_image_all_b1_variants", side_effect=fake_score),
                mock.patch("src.b1_source_calibration.load_feature_extractor", return_value=object()),
                mock.patch("src.b1_source_calibration.fit_knn", return_value=object()),
            ):
                r1 = run_b1_shared_conformal_calibration(
                    "toothbrush",
                    output_root=out_root,
                    conditions_subset=single_cond,
                    max_calibration_images=5,
                    alpha=0.05,
                    progress=False,
                )
                calls_after_first = call_counter["n"]
                # 5 calibration_source + 5 target_b3 = 10 calls
                self.assertEqual(calls_after_first, 10)
                self.assertEqual(r1["config"]["fresh_conditions_computed"], 1)
                self.assertEqual(r1["config"]["reused_checkpoint_conditions"], 0)
                self.assertTrue(bool(r1["thresholds"]["threshold_is_infinite"].all()))

                # Second run with identical config must reuse checkpoint (only 5 cal_source calls, 0 target_b3)
                r2 = run_b1_shared_conformal_calibration(
                    "toothbrush",
                    output_root=out_root,
                    conditions_subset=single_cond,
                    max_calibration_images=5,
                    alpha=0.05,
                    progress=False,
                )
                self.assertEqual(call_counter["n"], calls_after_first + 5)
                self.assertEqual(r2["config"]["reused_checkpoint_conditions"], 1)
                self.assertEqual(len(r2["scores"]), 5)
                self.assertFalse(r2["scores"].duplicated(["condition_slug", "path"]).any())

                # Third run with different alpha must NOT reuse checkpoint blindly
                r3 = run_b1_shared_conformal_calibration(
                    "toothbrush",
                    output_root=out_root,
                    conditions_subset=single_cond,
                    max_calibration_images=5,
                    alpha=0.20,
                    progress=False,
                )
                self.assertEqual(r3["config"]["reused_checkpoint_conditions"], 0)
                self.assertEqual(r3["config"]["fresh_conditions_computed"], 1)


class PhaseCRealDataConsistencyTests(unittest.TestCase):
    """Real-data validation tests (clearly separated from synthetic unit tests).
    Runs automatically once Phase C outputs exist under results/b1_finalisation/."""

    def _require_phase_c(self):
        if not (RESULTS_DIR / "b1_finalisation" / "sixteen_methods" / "metrics_by_condition_16_methods.csv").is_file():
            self.skipTest("Phase C real-data outputs not yet generated.")

    def test_real_calibration_volumes_and_conformal_ranks(self):
        self._require_phase_c()
        cal_root = RESULTS_DIR / "b1_finalisation" / "calibration" / "original_reference"
        total_src = 0
        total_b3_pairs = 0
        total_thrs = 0
        expected_n = {"bottle": 50, "grid": 50, "toothbrush": 19}
        expected_k = {"bottle": 49, "grid": 49, "toothbrush": 19}
        for cat in CATEGORIES:
            src_df = pd.read_csv(cal_root / cat / f"{cat}_b1_calibration_source_scores.csv")
            cal_df = pd.read_csv(cal_root / cat / "calibration_scores.csv")
            thr_df = pd.read_csv(cal_root / cat / "conformal_thresholds.csv")
            total_src += len(src_df)
            total_b3_pairs += len(cal_df)
            total_thrs += len(thr_df)
            self.assertEqual(len(cal_df), expected_n[cat] * 25)
            self.assertEqual(len(thr_df), 100)
            self.assertTrue((thr_df["rank_ascending_1based"] == expected_k[cat]).all())
            self.assertFalse(thr_df["threshold_is_infinite"].any())
        self.assertEqual(total_src, 45)
        self.assertEqual(total_b3_pairs, 2975)
        self.assertEqual(total_thrs, 300)

    def test_real_sixteen_methods_volumes_pairing_and_b3_score_invariance(self):
        self._require_phase_c()
        s16 = RESULTS_DIR / "b1_finalisation" / "sixteen_methods"
        m_df = pd.read_csv(s16 / "metrics_by_condition_16_methods.csv")
        p_df = pd.read_csv(s16 / "predictions_long_16_methods.csv")
        self.assertEqual(len(m_df), 1200)
        self.assertEqual(len(p_df), 81200)
        self.assertFalse(m_df.duplicated(["category", "method", "condition_slug"]).any())
        self.assertFalse(p_df.duplicated(["category", "method", "condition_slug", "path"]).any())
        self.assertEqual(set(m_df["method"].unique()), set(SIXTEEN_METHODS))

        # Verify exact equality of scores and threshold-free metrics between no-B3 and +B3 pairs
        for base in ("Vanilla", "Vanilla+B2-A", "Vanilla+B2-B", "Vanilla+B2-C", "B1", "B1+B2-A", "B1+B2-B", "B1+B2-C"):
            b3 = f"{base}+B3"
            m0 = m_df[m_df["method"] == base].sort_values(["category", "condition_slug"]).reset_index(drop=True)
            m1 = m_df[m_df["method"] == b3].sort_values(["category", "condition_slug"]).reset_index(drop=True)
            for col in ("image_auroc", "average_precision", "pixel_auroc", "aupro"):
                np.testing.assert_allclose(m0[col].to_numpy(float), m1[col].to_numpy(float), rtol=0.0, atol=1e-12)
            p0 = p_df[p_df["method"] == base].sort_values(["category", "condition_slug", "path"]).reset_index(drop=True)
            p1 = p_df[p_df["method"] == b3].sort_values(["category", "condition_slug", "path"]).reset_index(drop=True)
            np.testing.assert_allclose(p0["score"].to_numpy(float), p1["score"].to_numpy(float), rtol=0.0, atol=1e-12)

    def test_real_rfc8259_json_conformance_and_manifest_integrity(self):
        self._require_phase_c()
        from src.b1_finalisation_runner import verify_rfc8259_json_tree
        from src.b1_partition_guard import sha256_file

        base = RESULTS_DIR / "b1_finalisation"
        res = verify_rfc8259_json_tree(base)
        self.assertTrue(res["all_rfc8259_valid"])
        self.assertGreaterEqual(res["json_files_checked"], 10)

        manifest_p = base / "manifest.json"
        self.assertTrue(manifest_p.is_file())
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        self.assertEqual(manifest["total_files"], len(manifest["files"]))
        for entry in manifest["files"]:
            for key in ("path", "role", "format", "size_bytes", "sha256", "provenance", "scientific_scope"):
                self.assertIn(key, entry)
            full_p = Path(entry["path"])
            self.assertTrue(full_p.is_file(), f"Missing manifest file: {entry['path']}")
            self.assertEqual(full_p.stat().st_size, entry["size_bytes"])
            self.assertEqual(sha256_file(full_p), entry["sha256"])


if __name__ == "__main__":
    unittest.main()
