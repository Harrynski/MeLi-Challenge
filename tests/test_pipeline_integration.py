import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.pipeline import run
from src.slot1_catboost import CATBOOST_AVAILABLE


class _FakeSentenceTransformer:
    def __init__(self, model_name, device=None, local_files_only=False):
        self.model_name = model_name
        self.device = device
        self.local_files_only = local_files_only

    def encode(
        self,
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=False,
    ):
        del batch_size, show_progress_bar
        rows = []
        bias = float((sum(ord(ch) for ch in self.model_name) % 13) + 1)
        for text in texts:
            text = str(text).lower()
            rows.append(
                [
                    float(len(text)),
                    float(text.count("apple")),
                    float(text.count("juice")),
                    float((sum(ord(ch) for ch in text) % 89) + bias),
                ]
            )
        matrix = np.asarray(rows, dtype=np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            matrix = matrix / norms
        if convert_to_numpy:
            return matrix
        return matrix.tolist()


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

    def test_pipeline_with_mocked_sentence_transformers_provider_runs_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir) / "data"
            artifacts_dir = Path(tmp_dir) / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            catalog_rows = [
                {
                    "item_id": 1,
                    "title": "red apple juice pack",
                    "category_id": 10,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["juice"],
                    "price": {"price": 10.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 12}, "buys": {"2024-12": 3}},
                },
                {
                    "item_id": 2,
                    "title": "green apple juice organic",
                    "category_id": 10,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["juice", "organic"],
                    "price": {"price": 11.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 9}, "buys": {"2024-12": 2}},
                },
                {
                    "item_id": 3,
                    "title": "orange juice pack",
                    "category_id": 10,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["juice"],
                    "price": {"price": 12.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 8}, "buys": {"2024-12": 2}},
                },
                {
                    "item_id": 4,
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

            cfg_path = Path(tmp_dir) / "sentence_transformers_config.yaml"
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
                        "  provider: sentence_transformers",
                        "  force_rebuild: true",
                        "  semantic_top_k: 3",
                        "  content_blend_weight: 0.45",
                        "  buy_base_weight: 1.0",
                        "  view_base_weight: 0.35",
                        "  buy_decay_days: 45.0",
                        "  view_decay_days: 21.0",
                        "  recent_item_top_n: 5",
                        "  providers:",
                        "    sentence_transformers:",
                        "      model: intfloat/multilingual-e5-small",
                        "      batch_size: 2",
                        "      device: cpu",
                        "      normalize_embeddings: true",
                        "      local_files_only: true",
                        "evaluation:",
                        "  buy_gain: 3.0",
                        "  view_gain: 1.0",
                    ]
                ),
                encoding="utf-8",
            )

            with patch("src.embeddings.SentenceTransformer", _FakeSentenceTransformer):
                run(str(cfg_path))

            self.assertTrue((artifacts_dir / "item_embeddings.npy").exists())
            self.assertTrue((artifacts_dir / "item_embedding_index.json").exists())
            self.assertTrue((artifacts_dir / "recommendations.json").exists())
            self.assertTrue((artifacts_dir / "metrics.json").exists())

            index_payload = json.loads((artifacts_dir / "item_embedding_index.json").read_text(encoding="utf-8"))
            self.assertEqual(index_payload["metadata"]["provider"], "sentence_transformers")
            self.assertEqual(index_payload["metadata"]["model_name"], "intfloat/multilingual-e5-small")

    def test_pipeline_logistic_mode_writes_supervised_model_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = Path(tmp_dir) / "test_logistic_config.yaml"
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
                        "  model: logistic",
                        "  min_days_since_last_buy: 3",
                        "  min_prob_threshold: 0.55",
                        "rolling_windows:",
                        "  label_horizon_days: 28",
                        "  horizon_grid_days: [21, 28]",
                        "  snapshot_start_date: '2024-06-01'",
                        "  validation_start_date: '2024-09-01'",
                        "  snapshot_cadence: monthly",
                        "slot1_validation:",
                        "  candidate_pool: repeat_only",
                        "  selection_metric: slot1_hit@1",
                        "  tie_break_metric: average_precision",
                        "slot1_logistic:",
                        "  tune: false",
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

            summary = run(str(cfg_path))

            report_path = Path(tmp_dir) / "artifacts" / "slot1_model_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            run_dir = Path(summary["run_artifacts_dir"])
            model_path = run_dir / "models" / "slot1_model.joblib"

            self.assertTrue(model_path.exists())
            self.assertFalse((Path(tmp_dir) / "artifacts" / "slot1_model.joblib").exists())
            self.assertEqual(report["requested_model"], "logistic")
            self.assertEqual(report["active_model"], "logistic_regression")
            self.assertTrue(report["model_artifact"]["created"])
            self.assertEqual(report["model_artifact"]["format"], "joblib")
            self.assertEqual(Path(report["model_artifact"]["path"]), model_path.resolve())
            self.assertTrue(summary["slot1"]["model_artifact"]["created"])
            self.assertEqual(summary["slot1"]["model_artifact"]["path"], str(model_path.resolve()))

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
                        "slot1_supervised:",
                        "  label_horizon_days: 28",
                        "  horizon_grid_days: [21, 28]",
                        "  snapshot_start_date: '2024-06-01'",
                        "  validation_start_date: '2024-09-01'",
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

            summary = run(str(cfg_path))

            report_path = Path(tmp_dir) / "artifacts" / "slot1_model_report.json"
            horizon_report_path = Path(tmp_dir) / "artifacts" / "slot1_horizon_report.json"
            run_dir = Path(summary["run_artifacts_dir"])
            model_path = run_dir / "models" / "slot1_model.cbm"
            self.assertTrue(report_path.exists())
            self.assertTrue(horizon_report_path.exists())
            self.assertTrue(model_path.exists())
            self.assertFalse((Path(tmp_dir) / "artifacts" / "slot1_model.cbm").exists())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["requested_model"], "catboost")
            self.assertEqual(report["active_model"], "catboost_classifier")
            self.assertEqual(report["configured_horizon_days"], 28)
            self.assertTrue(report["model_artifact"]["created"])
            self.assertEqual(report["model_artifact"]["format"], "cbm")
            self.assertEqual(Path(report["model_artifact"]["path"]), model_path.resolve())

    def test_pipeline_slot1_uses_horizon_specific_eval_window_while_discovery_uses_full_month(self) -> None:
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
                {"date": "2025-02-25", "type": "buy", "item_id": 1},
                {"date": "2025-02-27", "type": "view", "item_id": 2},
            ]
            (data_dir / "user1_activity.json").write_text(json.dumps(user_events), encoding="utf-8")

            cfg_path = Path(tmp_dir) / "horizon_eval_config.yaml"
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
                        "slot1_supervised:",
                        "  label_horizon_days: 21",
                        "  horizon_grid_days: [21, 28]",
                        "  snapshot_start_date: '2024-06-01'",
                        "  validation_start_date: '2024-09-01'",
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
                        "  enabled: false",
                        "evaluation:",
                        "  buy_gain: 3.0",
                        "  view_gain: 1.0",
                    ]
                ),
                encoding="utf-8",
            )

            run(str(cfg_path))

            metrics = json.loads((artifacts_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["slot1_eval_end_date"], "2025-02-22")
            self.assertEqual(metrics["slot1_horizon_days"], 21)
            self.assertEqual(metrics["per_user"][0]["slot1_future_buy_count"], 0)
            self.assertEqual(metrics["per_user"][0]["future_relevant_count"], 2)

    def test_pipeline_keeps_configured_horizon_even_when_report_recommends_other_one(self) -> None:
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
            ]
            catalog_path = data_dir / "mini_catalog.json"
            with catalog_path.open("w", encoding="utf-8") as f:
                for row in catalog_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            user_events = [
                {"date": "2025-01-10", "type": "buy", "item_id": 1},
                {"date": "2025-02-10", "type": "buy", "item_id": 1},
            ]
            (data_dir / "user1_activity.json").write_text(json.dumps(user_events), encoding="utf-8")

            cfg_path = Path(tmp_dir) / "manual_horizon_config.yaml"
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
                        "  model: catboost",
                        "  min_days_since_last_buy: 3",
                        "  min_prob_threshold: 0.0",
                        "slot1_supervised:",
                        "  label_horizon_days: 28",
                        "  horizon_grid_days: [21, 28]",
                        "  snapshot_start_date: '2024-06-01'",
                        "  validation_start_date: '2024-09-01'",
                        "slot1_catboost:",
                        "  tune: false",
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
                        "  max_profile_events: 20",
                        "  max_candidates: 20",
                        "  per_category_limit: 20",
                        "  global_quality_fallback: 20",
                        "embeddings:",
                        "  enabled: false",
                        "evaluation:",
                        "  buy_gain: 3.0",
                        "  view_gain: 1.0",
                    ]
                ),
                encoding="utf-8",
            )

            mocked_bundle = {
                "enabled": False,
                "reason": "mocked_bundle",
                "recommended_horizon_days": 21,
                "slot1_horizon_days": 28,
                "slot1_eval_end_date": "2025-03-01",
                "horizon_report": {
                    "configured_horizon_days": 28,
                    "recommended_horizon_days": 21,
                    "selection_metric": "slot1_hit@1",
                    "tie_break_metric": "average_precision",
                    "candidate_pool": "repeat_only",
                    "snapshot_cadence": "monthly",
                    "snapshot_start_date": "2024-06-01",
                    "validation_start_date": "2024-09-01",
                    "final_holdout_start_date": "2025-02-01",
                    "final_holdout_end_date": "2025-03-01",
                    "slot1_eval_end_date": "2025-03-01",
                    "label_window_semantics": "[cutoff_date, label_end_date)",
                    "cv_strategy": "forward_chaining_time_series",
                    "horizons": [],
                },
            }

            with patch("src.pipeline.train_slot1_catboost_model", return_value=mocked_bundle):
                run(str(cfg_path))

            metrics = json.loads((artifacts_dir / "metrics.json").read_text(encoding="utf-8"))
            report = json.loads((artifacts_dir / "slot1_model_report.json").read_text(encoding="utf-8"))
            horizon_report = json.loads((artifacts_dir / "slot1_horizon_report.json").read_text(encoding="utf-8"))

            self.assertEqual(metrics["configured_horizon_days"], 28)
            self.assertEqual(metrics["recommended_horizon_days"], 21)
            self.assertEqual(metrics["slot1_eval_end_date"], "2025-03-01")
            self.assertEqual(report["configured_horizon_days"], 28)
            self.assertEqual(report["recommended_horizon_days"], 21)
            self.assertEqual(horizon_report["recommended_horizon_days"], 21)

    def test_pipeline_learned_discovery_weights_mode_uses_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifacts_dir = Path(tmp_dir) / "artifacts"
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            weights_payload = {
                "version": 1,
                "config": {
                    "embeddings_provider": "tfidf_svd",
                    "label_horizon_days": 28,
                },
                "weights": {
                    "component_weights": {
                        "w_behavior": 0.20,
                        "w_content": 0.60,
                        "w_price": 0.15,
                        "w_quality": 0.03,
                        "w_freshness": 0.02,
                    },
                    "semantic_feature_weights": {
                        "sim_user_embedding": 0.30,
                        "sim_buy_embedding": 0.20,
                        "sim_view_embedding": 0.10,
                        "sim_recent_buys_max": 0.15,
                        "sim_recent_views_max": 0.10,
                        "sim_recent_interactions_mean": 0.10,
                        "semantic_similarity": 0.05,
                    },
                    "content_blend_weight": 0.45,
                },
            }
            (artifacts_dir / "discovery_weights.json").write_text(
                json.dumps(weights_payload),
                encoding="utf-8",
            )

            cfg_path = Path(tmp_dir) / "learned_weights_config.yaml"
            cfg_path.write_text(
                "\n".join(
                    [
                        "paths:",
                        "  data_dir: data",
                        f"  artifacts_dir: {artifacts_dir}",
                        "  catalog_file: MLA_150K_2025.json",
                        "  user_glob: user*_activity.json",
                        "split:",
                        "  cutoff_date: '2025-02-01'",
                        "  eval_end_date: '2025-03-01'",
                        "rolling_windows:",
                        "  label_horizon_days: 28",
                        "  horizon_grid_days: [21, 28]",
                        "  snapshot_start_date: '2024-06-01'",
                        "  validation_start_date: '2024-09-01'",
                        "  snapshot_cadence: monthly",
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
                        "embeddings:",
                        "  enabled: false",
                        "discovery_weights:",
                        "  mode: learned",
                        "  learned_weights_path: discovery_weights.json",
                        "evaluation:",
                        "  buy_gain: 3.0",
                        "  view_gain: 1.0",
                    ]
                ),
                encoding="utf-8",
            )

            run(str(cfg_path))
            report_payload = json.loads((artifacts_dir / "discovery_weights_report.json").read_text(encoding="utf-8"))
            active = report_payload["active_weights"]
            self.assertEqual(active["mode"], "learned")
            self.assertTrue(str(active["source"]).endswith("discovery_weights.json"))
            self.assertAlmostEqual(float(active["component_weights"]["w_content"]), 0.60, places=6)

    def test_pipeline_learned_discovery_weights_mode_fails_without_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifacts_dir = Path(tmp_dir) / "artifacts"
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            cfg_path = Path(tmp_dir) / "missing_learned_weights.yaml"
            cfg_path.write_text(
                "\n".join(
                    [
                        "paths:",
                        "  data_dir: data",
                        f"  artifacts_dir: {artifacts_dir}",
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
                        "embeddings:",
                        "  enabled: false",
                        "discovery_weights:",
                        "  mode: learned",
                        "  learned_weights_path: discovery_weights.json",
                        "evaluation:",
                        "  buy_gain: 3.0",
                        "  view_gain: 1.0",
                    ]
                ),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                run(str(cfg_path))


if __name__ == "__main__":
    unittest.main()
