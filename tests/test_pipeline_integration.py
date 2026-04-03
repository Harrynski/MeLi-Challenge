import json
import tempfile
import unittest
from pathlib import Path

from src.pipeline import run


class PipelineIntegrationTests(unittest.TestCase):
    def test_pipeline_outputs_schema_and_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = Path(tmp_dir) / "test_config.yaml"
            cfg_path.write_text(
                "\n".join(
                    [
                        "paths:",
                        "  data_dir: data",
                        f"  artifacts_dir: {tmp_dir}/artifacts",
                        "  catalog_file: MLA_150K_2025.json",
                        "  user_glob: user*_activity.json",
                        "split:",
                        "  cutoff_date: '2025-02-01'",
                        "  eval_end_date: '2025-03-01'",
                        "slot1:",
                        "  min_days_since_last_buy: 3",
                        "  min_prob_threshold: 0.55",
                        "discovery:",
                        "  w_behavior: 0.20",
                        "  w_content: 0.60",
                        "  w_price: 0.15",
                        "  w_quality: 0.10",
                        "  w_freshness: 0.05",
                        "  mmr_lambda: 0.75",
                        "  max_same_category_in_4: 2",
                        "  near_duplicate_title_threshold: 0.9",
                        "  recent_window_days: 14",
                        "  max_profile_events: 50",
                        "  max_candidates: 1000",
                        "  per_category_limit: 200",
                        "  global_quality_fallback: 500",
                        "evaluation:",
                        "  buy_gain: 3.0",
                        "  view_gain: 1.0",
                    ]
                ),
                encoding="utf-8",
            )

            run(str(cfg_path))

            rec_path = Path(tmp_dir) / "artifacts" / "recommendations.json"
            metrics_path = Path(tmp_dir) / "artifacts" / "metrics.json"
            self.assertTrue(rec_path.exists())
            self.assertTrue(metrics_path.exists())

            recs = json.loads(rec_path.read_text(encoding="utf-8"))
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

            self.assertEqual(len(recs), 5)
            for row in recs:
                self.assertIn("user_id", row)
                self.assertIn("recommended_items", row)
                self.assertEqual(len(row["recommended_items"]), 5)

            self.assertIn("macro", metrics)
            for key in ["slot1_hit@1", "hit@4", "recall@4", "ndcg@4", "ild@4"]:
                self.assertIn(key, metrics["macro"])


if __name__ == "__main__":
    unittest.main()
