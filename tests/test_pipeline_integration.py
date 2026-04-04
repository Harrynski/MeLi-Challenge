import json
import tempfile
import unittest
from pathlib import Path

from src.pipeline import run
from src.slot1_catboost import CATBOOST_AVAILABLE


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
            retrieval_path = Path(tmp_dir) / "artifacts" / "retrieval_metrics.json"
            slot1_model_report = Path(tmp_dir) / "artifacts" / "slot1_model_report.json"
            runs_dir = Path(tmp_dir) / "artifacts" / "runs"
            self.assertTrue(rec_path.exists())
            self.assertTrue(metrics_path.exists())
            self.assertTrue(retrieval_path.exists())
            self.assertTrue(slot1_model_report.exists())
            self.assertTrue(runs_dir.exists())
            run_dirs = [p for p in runs_dir.iterdir() if p.is_dir()]
            self.assertEqual(len(run_dirs), 1)
            self.assertTrue((run_dirs[0] / "recommendations.json").exists())
            self.assertTrue((run_dirs[0] / "metrics.json").exists())
            self.assertTrue((run_dirs[0] / "retrieval_metrics.json").exists())
            self.assertTrue((run_dirs[0] / "slot1_model_report.json").exists())

            recs = json.loads(rec_path.read_text(encoding="utf-8"))
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertIn("run_id", metrics)

            self.assertEqual(len(recs), 5)
            for row in recs:
                self.assertIn("user_id", row)
                self.assertIn("recommended_items", row)
                self.assertEqual(len(row["recommended_items"]), 5)

            self.assertIn("macro", metrics)
            for key in ["slot1_hit@1", "hit@4", "recall@4", "ndcg@4", "ild@4"]:
                self.assertIn(key, metrics["macro"])

    def test_pipeline_with_embeddings_writes_embedding_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir) / "data"
            artifacts_dir = Path(tmp_dir) / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            catalog_rows = [
                {
                    "item_id": 1,
                    "title": "red apple fresh fruit",
                    "category_id": 10,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["fruit"],
                    "price": {"price": 10.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 12}, "buys": {"2024-12": 3}},
                },
                {
                    "item_id": 2,
                    "title": "green apple organic fruit",
                    "category_id": 10,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["fruit", "organic"],
                    "price": {"price": 11.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 9}, "buys": {"2024-12": 2}},
                },
                {
                    "item_id": 3,
                    "title": "power drill heavy duty",
                    "category_id": 20,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["tools"],
                    "price": {"price": 250.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 4}, "buys": {"2024-12": 1}},
                },
            ]
            catalog_path = data_dir / "mini_catalog.json"
            with catalog_path.open("w", encoding="utf-8") as f:
                for row in catalog_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            user_events = [
                {"date": "2025-01-10", "type": "buy", "item_id": 1},
                {"date": "2025-01-15", "type": "view", "item_id": 2},
                {"date": "2025-02-10", "type": "buy", "item_id": 2},
            ]
            (data_dir / "user1_activity.json").write_text(json.dumps(user_events), encoding="utf-8")

            cfg_path = Path(tmp_dir) / "embeddings_config.yaml"
            cfg_path.write_text(
                "\n".join(
                    [
                        "paths:",
                        f"  data_dir: {data_dir}",
                        f"  artifacts_dir: {artifacts_dir}",
                        "  catalog_file: mini_catalog.json",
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
                        "  max_profile_events: 20",
                        "  max_candidates: 20",
                        "  per_category_limit: 20",
                        "  global_quality_fallback: 20",
                        "embeddings:",
                        "  enabled: true",
                        "  provider: tfidf_svd",
                        "  force_rebuild: true",
                        "  semantic_top_k: 3",
                        "  content_blend_weight: 0.45",
                        "  buy_base_weight: 1.0",
                        "  view_base_weight: 0.35",
                        "  buy_decay_days: 45.0",
                        "  view_decay_days: 21.0",
                        "  recent_item_top_n: 5",
                        "  providers:",
                        "    tfidf_svd:",
                        "      min_df: 1",
                        "      max_features: 64",
                        "      ngram_max: 2",
                        "      n_components: 4",
                        "evaluation:",
                        "  buy_gain: 3.0",
                        "  view_gain: 1.0",
                    ]
                ),
                encoding="utf-8",
            )

            run(str(cfg_path))

            self.assertTrue((artifacts_dir / "item_embeddings.npy").exists())
            self.assertTrue((artifacts_dir / "item_embedding_index.json").exists())
            self.assertTrue((artifacts_dir / "retrieval_metrics.json").exists())
            self.assertGreater((artifacts_dir / "item_embeddings.npy").stat().st_size, 0)
            self.assertGreater((artifacts_dir / "item_embedding_index.json").stat().st_size, 0)

    def test_pipeline_catboost_mode_runs_or_raises_clear_dependency_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = Path(tmp_dir) / "test_catboost_config.yaml"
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
                        "  model: catboost",
                        "  min_days_since_last_buy: 3",
                        "  min_prob_threshold: 0.0",
                        "slot1_catboost:",
                        "  tune: false",
                        "  default_iterations: 25",
                        "  default_learning_rate: 0.1",
                        "  default_depth: 3",
                        "  default_l2_leaf_reg: 1.0",
                        "  default_min_data_in_leaf: 1",
                        "  default_auto_class_weights: Balanced",
                        "  thread_count: 1",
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

            if not CATBOOST_AVAILABLE:
                with self.assertRaisesRegex(RuntimeError, "catboost"):
                    run(str(cfg_path))
                return

            run(str(cfg_path))

            report_path = Path(tmp_dir) / "artifacts" / "slot1_model_report.json"
            self.assertTrue(report_path.exists())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["requested_model"], "catboost")
            self.assertEqual(report["active_model"], "catboost_classifier")


if __name__ == "__main__":
    unittest.main()
