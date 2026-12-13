"""Unit and scientific integrity tests for the B3 extended validation suite."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.b3_bootstrap import (
    ALL_EIGHT_METHODS,
    compute_category_clustered_bootstrap,
)
from src.b3_calibration import conformal_order_rank, conformal_predict, conformal_threshold
from src.b3_extended_runner import snapshot_protected_hashes, verify_protected_hashes
from src.b3_robustness import exact_contamination_count, simulate_contamination_cell
from src.b3_sensitivity import (
    AVAILABLE_TARGET_B3,
    CONFORMAL_METHODS,
    binary_metrics_from_decisions,
    draw_paired_image_subsamples,
    evaluate_conformal_budget_explicit,
    load_saved_calibration_scores,
    load_saved_test_predictions,
)
from src.b3_statistics import (
    beta_binomial_finite_test_summary,
    beta_conditional_fpr_summary,
    minimum_finite_sample_size,
    simulate_conformal_monte_carlo,
)
from src.config import ALPHA, ARTIFACTS_DIR, CATEGORIES, RESULTS_DIR


class B3ExtendedRankAndThresholdTests(unittest.TestCase):
    def test_minimum_finite_sample_size(self):
        self.assertEqual(minimum_finite_sample_size(0.05), 19)
        self.assertEqual(minimum_finite_sample_size(0.10), 9)
        self.assertEqual(minimum_finite_sample_size(0.20), 4)
        self.assertEqual(minimum_finite_sample_size(0.01), 99)

    def test_explicit_n_zero_and_insufficient_budgets(self):
        y = np.array([0, 0, 0, 1, 1], dtype=np.int8)
        scores = np.array([0.5, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)

        res0 = evaluate_conformal_budget_explicit(np.array([], dtype=np.float64), scores, y, alpha=0.05)
        self.assertEqual(res0["n_b3_calibration"], 0)
        self.assertEqual(res0["rank_ascending_1based"], 1)
        self.assertTrue(res0["threshold_is_infinite"])
        self.assertTrue(math.isinf(res0["threshold"]))
        self.assertEqual(res0["regime"], "b3_insufficient_budget")
        self.assertEqual(res0["fpr"], 0.0)
        self.assertEqual(res0["recall"], 0.0)
        self.assertEqual(res0["f1_score"], 0.0)
        self.assertEqual(res0["FP"], 0)
        self.assertEqual(res0["FN"], 2)

        for n_small in (1, 5, 10, 18):
            res = evaluate_conformal_budget_explicit(np.arange(1, n_small + 1, dtype=float), scores, y, alpha=0.05)
            self.assertTrue(res["threshold_is_infinite"])
            self.assertEqual(res["regime"], "b3_insufficient_budget")
            self.assertEqual(res["fpr"], 0.0)
            self.assertEqual(res["recall"], 0.0)

        res19 = evaluate_conformal_budget_explicit(np.linspace(0.1, 2.5, 19), scores, y, alpha=0.05)
        self.assertFalse(res19["threshold_is_infinite"])
        self.assertEqual(res19["regime"], "b3_finite_conformal")
        self.assertEqual(res19["rank_ascending_1based"], 19)
        self.assertAlmostEqual(res19["threshold"], 2.5, places=12)

    def test_ties_produce_conservative_strict_decisions(self):
        tied_cal = np.full(25, 2.0, dtype=np.float64)
        thr = conformal_threshold(tied_cal, 0.05)
        self.assertEqual(thr, 2.0)
        preds = conformal_predict(np.array([1.9, 2.0, 2.0, 2.1]), thr)
        self.assertEqual(preds.tolist(), [False, False, False, True])


class B3ExtendedBetaStatisticsTests(unittest.TestCase):
    def test_exact_beta_n19_and_n50(self):
        b19 = beta_conditional_fpr_summary(19, 0.05)
        self.assertTrue(b19["beta_applicable"])
        self.assertEqual(b19["beta_a"], 1)
        self.assertEqual(b19["beta_b"], 19)
        self.assertAlmostEqual(b19["mean"], 1.0 / 20.0, places=12)
        self.assertAlmostEqual(b19["marginal_conformal_bound"], 0.05, places=12)
        self.assertAlmostEqual(b19["prob_exceed_alpha"], 0.95 ** 19, places=12)
        self.assertAlmostEqual(b19["q95"], 1.0 - (0.05 ** (1.0 / 19.0)), places=12)
        self.assertAlmostEqual(b19["q975"], 1.0 - (0.025 ** (1.0 / 19.0)), places=12)

        b50 = beta_conditional_fpr_summary(50, 0.05)
        self.assertEqual(b50["rank_k"], 49)
        self.assertEqual(b50["beta_a"], 2)
        self.assertEqual(b50["beta_b"], 49)
        self.assertAlmostEqual(b50["mean"], 2.0 / 51.0, places=12)
        expected_var = (2 * 49) / ((51 ** 2) * 52)
        self.assertAlmostEqual(b50["variance"], expected_var, places=12)
        self.assertAlmostEqual(b50["std"], math.sqrt(expected_var), places=12)

    def test_beta_not_applied_when_threshold_infinite_or_ties_present(self):
        for n_inf in (0, 1, 5, 18):
            res = beta_conditional_fpr_summary(n_inf, 0.05)
            self.assertTrue(res["threshold_is_infinite"])
            self.assertFalse(res["beta_applicable"])
            self.assertEqual(res["regime"], "infinite_threshold_degenerate_zero")
            self.assertIsNone(res["beta_a"])
            self.assertIsNone(res["beta_b"])
            self.assertEqual(res["prob_exceed_alpha"], 0.0)

        tied = beta_conditional_fpr_summary(50, 0.05, has_ties=True)
        self.assertFalse(tied["beta_applicable"])
        self.assertEqual(tied["regime"], "beta_upper_bound_with_ties")

    def test_beta_binomial_and_monte_carlo_agreement(self):
        bb = beta_binomial_finite_test_summary(19, 12, 0.05)
        self.assertAlmostEqual(bb["fpr_resolution_step"], 1.0 / 12.0, places=12)
        self.assertAlmostEqual(bb["expected_fpr"], 0.05, places=12)
        # For m=12, 0 FP has FPR=0 <= 0.05, any >=1 FP has FPR >= 1/12 > 0.05
        self.assertAlmostEqual(bb["prob_empirical_fpr_gt_alpha"], 1.0 - bb["prob_zero_fp"], places=12)

        row, cond_fprs, _ = simulate_conformal_monte_carlo(50, 0.05, repetitions=2000, seed=1234)
        self.assertEqual(len(cond_fprs), 2000)
        self.assertAlmostEqual(row["mc_cond_fpr_mean"], row["theory_beta_mean"], delta=0.005)

    def test_invalid_inputs_rejected(self):
        for bad_n in (-1, 1.5, True, "10"):
            with self.subTest(n=bad_n), self.assertRaises(ValueError):
                beta_conditional_fpr_summary(bad_n, 0.05)
        for bad_alpha in (0.0, 1.0, -0.1, math.nan, math.inf):
            with self.subTest(alpha=bad_alpha), self.assertRaises(ValueError):
                beta_conditional_fpr_summary(50, bad_alpha)
        with self.assertRaises(ValueError):
            beta_binomial_finite_test_summary(50, 0, 0.05)
        with self.assertRaises(ValueError):
            exact_contamination_count(50, -0.05)
        with self.assertRaises(ValueError):
            exact_contamination_count(50, 1.0)


class B3ExtendedSubsamplingAndBootstrapTests(unittest.TestCase):
    def test_subsampling_reproducibility_and_budget_bounds(self):
        paths = [f"img_{i:03d}.png" for i in range(19)]
        sub_a = draw_paired_image_subsamples(paths, (0, 1, 5, 10, 19), seeds=(42, 101, 202))
        sub_b = draw_paired_image_subsamples(list(reversed(paths)), (0, 1, 5, 10, 19), seeds=(42, 101, 202))
        self.assertEqual(sub_a, sub_b)
        self.assertEqual(sub_a[(0, 42)], [])
        self.assertEqual(len(sub_a[(19, 42)]), 19)
        # Nested within each seed: subset(5) is a prefix of subset(10)
        for seed in (42, 101, 202):
            self.assertEqual(sub_a[(5, seed)], sub_a[(10, seed)][:5])
            self.assertEqual(len(set(sub_a[(10, seed)])), 10)
        # Exceeding available budget must raise ValueError
        with self.assertRaises(ValueError):
            draw_paired_image_subsamples(paths, (0, 20), seeds=(42,))

    def test_paired_bootstrap_determinism_pairing_and_stratification(self):
        # Synthetic paired table with 10 normal + 10 anomaly images x 3 conditions
        rows = []
        rng = np.random.default_rng(7)
        for img_idx in range(20):
            label = 0 if img_idx < 10 else 1
            for fac in (0.5, 1.0, 1.5):
                v_pred = int(rng.random() < (0.4 if label == 0 else 0.9))
                b3_pred = int(rng.random() < (0.05 if label == 0 else 0.85))
                rows.append({
                    "path": f"img_{img_idx:02d}.png",
                    "label": label,
                    "transformation": "Brightness",
                    "factor": fac,
                    "neutral": fac == 1.0,
                    "vanilla_pred": v_pred,
                    "vanilla_b3_pred": b3_pred,
                    "b2_a_pred": v_pred,
                    "b2_a_b3_pred": v_pred,  # deliberately identical to b2_a_pred
                    "b2_b_pred": b3_pred,
                    "b2_b_b3_pred": b3_pred,
                    "b2_c_pred": v_pred,
                    "b2_c_b3_pred": b3_pred,
                })
        df = pd.DataFrame(rows)
        r1 = compute_category_clustered_bootstrap(df, scope="photometric_shifts", n_replicates=300, seed=99)
        r2 = compute_category_clustered_bootstrap(df, scope="photometric_shifts", n_replicates=300, seed=99)
        for m in ALL_EIGHT_METHODS:
            for k in ("fpr", "recall", "precision", "f1_score"):
                np.testing.assert_array_equal(r1["replicates"][m][k], r2["replicates"][m][k])
                self.assertTrue(np.isfinite(r1["replicates"][m][k]).all())
        # Identical paired methods must yield exact zero paired difference across every replicate
        diff = r1["replicates"]["Vanilla+B2-A+B3"]["f1_score"] - r1["replicates"]["Vanilla+B2-A"]["f1_score"]
        np.testing.assert_array_equal(diff, np.zeros(300))

    def test_contamination_budget_preservation_and_monotonic_threshold(self):
        clean = simulate_contamination_cell(50, 0.0, mu_anom=3.0, repetitions=1000, seed=55)
        cont20 = simulate_contamination_cell(50, 0.20, mu_anom=3.0, repetitions=1000, seed=55)
        self.assertEqual(clean["n_clean_normal"] + clean["n_contaminating_anomaly"], 50)
        self.assertEqual(cont20["n_clean_normal"] + cont20["n_contaminating_anomaly"], 50)
        self.assertEqual(cont20["n_contaminating_anomaly"], 10)
        self.assertGreater(cont20["threshold_mean"], clean["threshold_mean"])
        self.assertLess(cont20["recall_mean"], clean["recall_mean"])


class B3ExtendedHistoricalConsistencyAndLeakageTests(unittest.TestCase):
    def test_no_train_test_leakage_in_loaded_scores(self):
        for cat in CATEGORIES:
            splits = pd.read_csv(ARTIFACTS_DIR / f"{cat}_splits.csv")
            test_df = load_saved_test_predictions(cat)
            train_paths = set(splits["path"].astype(str))
            test_paths = set(test_df["path"].astype(str))
            self.assertFalse(train_paths & test_paths)
            for method in CONFORMAL_METHODS:
                cal_df = load_saved_calibration_scores(cat, method)
                self.assertEqual(cal_df["path"].nunique(), AVAILABLE_TARGET_B3[cat])
                self.assertFalse(set(cal_df["path"].astype(str)) & test_paths)

    def test_metric_consistency_with_historical_8_method_summary(self):
        for cat in CATEGORIES:
            test_df = load_saved_test_predictions(cat)
            hist_summary = pd.read_csv(RESULTS_DIR / "b2_b3" / cat / "test_evaluation" / "summary_metrics.csv")
            boot = compute_category_clustered_bootstrap(test_df, scope="photometric_shifts", n_replicates=100, seed=42)
            sub = hist_summary[hist_summary["scope"] == "photometric_shifts"].set_index("method")
            for method in ALL_EIGHT_METHODS:
                for metric in ("fpr", "recall", "precision", "f1_score"):
                    self.assertAlmostEqual(
                        boot["observed"][method][metric],
                        float(sub.loc[method, metric]),
                        places=12,
                    )

    def test_sha256_integrity_guard_detects_tampering(self):
        snap = snapshot_protected_hashes()
        self.assertGreater(len(snap), 100)
        report = verify_protected_hashes(snap, dict(snap))
        self.assertTrue(report["verified"])

        tampered = dict(snap)
        first_key = next(iter(tampered))
        tampered[first_key] = "0" * 64
        with self.assertRaises(RuntimeError):
            verify_protected_hashes(snap, tampered)

    def test_extended_outputs_match_historical_at_full_budget_and_alpha005(self):
        ext_root = RESULTS_DIR / "b3_extended"
        if not (ext_root / "manifest.json").is_file():
            self.skipTest("results/b3_extended non encore généré.")
        manifest = json.loads((ext_root / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["historical_integrity_verified"])

        # Contamination must strictly certify zero MVTec test anomaly usage
        contam_cfg = json.loads((ext_root / "contamination" / "config.json").read_text(encoding="utf-8"))
        self.assertFalse(contam_cfg["mvtec_test_anomalies_used"])

        # Sample size at n=N_max and alpha=0.05 must match historical summary_metrics.csv
        ss = pd.read_csv(ext_root / "sample_size" / "sample_size_aggregated_by_category.csv")
        al = pd.read_csv(ext_root / "alpha_sensitivity" / "alpha_sensitivity_by_category.csv")
        for cat in CATEGORIES:
            hist = pd.read_csv(RESULTS_DIR / "b2_b3" / cat / "test_evaluation" / "summary_metrics.csv")
            hist = hist[hist["scope"] == "photometric_shifts"].set_index("method")
            n_max = AVAILABLE_TARGET_B3[cat]
            for method in CONFORMAL_METHODS:
                row_ss = ss[
                    (ss["scope"] == "photometric_shifts")
                    & (ss["category"] == cat)
                    & (ss["method"] == method)
                    & (ss["n_b3_calibration"] == n_max)
                ].iloc[0]
                row_al = al[
                    (al["scope"] == "photometric_shifts")
                    & (al["category"] == cat)
                    & (al["method"] == method)
                    & np.isclose(al["alpha"], ALPHA)
                ].iloc[0]
                for metric in ("fpr", "recall", "precision", "f1_score"):
                    self.assertAlmostEqual(float(row_ss[f"{metric}_mean"]), float(hist.loc[method, metric]), places=12)
                    self.assertAlmostEqual(float(row_al[metric]), float(hist.loc[method, metric]), places=12)


if __name__ == "__main__":
    unittest.main()
