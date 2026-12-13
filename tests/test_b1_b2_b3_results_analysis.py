"""Synthetic checks for offline B1+B2+B3 aggregation helpers."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.b1_b2_b3_results_analysis import METRICS, summarize_tables, _write_csv


def _fixture():
    rows = []
    for category, base in (("bottle", 0.0), ("grid", 10.0)):
        for condition in range(25):
            rows.append({
                "category": category, "variant": "b2_a",
                "transformation": "synthetic", "factor": float(condition),
                "condition_slug": f"condition_{condition}", "n_images": 4,
                "image_auroc": base + condition / 100,
                "average_precision": base + condition / 100,
                "precision": base + condition / 100,
                "recall": base + condition / 100,
                "f1_score": base + condition / 100,
                "pixel_auroc": base + condition / 100,
                "aupro": base + condition / 100,
                "tn": 2, "fp": 1, "fn": 3, "tp": 4,
            })
    return pd.DataFrame(rows)


class ResultsAnalysisAggregationTests(unittest.TestCase):
    def test_summaries_keep_categories_separate_and_compute_condition_stats(self):
        global_table, confusion, stability, extremes = summarize_tables(_fixture())
        self.assertEqual(len(global_table), 2)
        self.assertEqual(set(global_table.category), {"bottle", "grid"})
        bottle = global_table.set_index("category").loc["bottle"]
        self.assertAlmostEqual(bottle.image_auroc_mean, 0.12)
        self.assertAlmostEqual(bottle.image_auroc_std_conditions, pd.Series([i / 100 for i in range(25)]).std())
        self.assertEqual(int(bottle.image_auroc_min * 100), 0)
        self.assertEqual(int(round(bottle.image_auroc_max * 100)), 24)
        self.assertEqual(int(bottle.tn_sum_over_conditions), 50)
        self.assertEqual(int(bottle.fp_sum_over_conditions), 25)
        self.assertEqual(int(bottle.fn_sum_over_conditions), 75)
        self.assertEqual(int(bottle.tp_sum_over_conditions), 100)
        self.assertEqual(len(confusion), 2)
        self.assertEqual(len(stability), 2 * len(METRICS))
        self.assertEqual(len(extremes), 2 * len(METRICS))
        self.assertTrue(stability.std_interpretation.str.contains("not a confidence interval").all())

    def test_condition_extremes_and_range_are_recorded(self):
        _, _, stability, extremes = summarize_tables(_fixture())
        row = stability[(stability.category == "bottle") & (stability.metric == "f1_score")].iloc[0]
        self.assertEqual(row.condition_at_min, "condition_0")
        self.assertEqual(row.condition_at_max, "condition_24")
        self.assertAlmostEqual(row.range, 0.24)
        extreme = extremes[(extremes.category == "grid") & (extremes.metric == "aupro")].iloc[0]
        self.assertEqual(extreme.best_condition, "condition_24")
        self.assertEqual(extreme.worst_condition, "condition_0")

    def test_duplicate_category_variant_condition_is_rejected(self):
        data = _fixture()
        data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            summarize_tables(data)

    def test_analysis_writer_preserves_existing_different_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "summary.csv"
            path.write_text("old\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                _write_csv(path, pd.DataFrame({"value": [1]}))
            self.assertEqual(path.read_text(encoding="utf-8"), "old\n")


if __name__ == "__main__":
    unittest.main()
