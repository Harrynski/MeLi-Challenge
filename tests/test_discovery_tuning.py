from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.discovery_tuning import tune_discovery_weights


def _write_catalog(path: Path) -> None:
    rows = [
        {
            "item_id": 1,
            "title": "red apple juice",
            "category_id": 10,
            "condition": "new",
            "listing_type": "gold_special",
            "shipping_type": "drop_off",
            "status": "active",
            "seller_info": {"seller_reputation": "green"},
            "tags": ["juice"],
            "price": {"price": 10.0, "currency_id": "ARS"},
            "stats": {"views": {"2024-12": 20}, "buys": {"2024-12": 5}},
        },
        {
            "item_id": 2,
            "title": "green apple organic",
            "category_id": 10,
            "condition": "new",
            "listing_type": "gold_special",
            "shipping_type": "drop_off",
            "status": "active",
            "seller_info": {"seller_reputation": "green"},
            "tags": ["fruit"],
            "price": {"price": 11.0, "currency_id": "ARS"},
            "stats": {"views": {"2024-12": 18}, "buys": {"2024-12": 4}},
        },
        {
            "item_id": 3,
            "title": "organic coffee beans",
            "category_id": 11,
            "condition": "new",
            "listing_type": "gold_special",
            "shipping_type": "drop_off",
            "status": "active",
            "seller_info": {"seller_reputation": "green"},
            "tags": ["coffee"],
            "price": {"price": 28.0, "currency_id": "ARS"},
            "stats": {"views": {"2024-12": 10}, "buys": {"2024-12": 2}},
        },
        {
            "item_id": 4,
            "title": "cordless power drill",
            "category_id": 12,
            "condition": "new",
            "listing_type": "gold_special",
            "shipping_type": "drop_off",
            "status": "active",
            "seller_info": {"seller_reputation": "green"},
            "tags": ["tools"],
            "price": {"price": 250.0, "currency_id": "ARS"},
            "stats": {"views": {"2024-12": 8}, "buys": {"2024-12": 1}},
        },
    ]
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_user_events(path: Path) -> None:
    payload = [
        {"date": "2024-06-10", "type": "buy", "item_id": 1},
        {"date": "2024-07-12", "type": "view", "item_id": 2},
        {"date": "2024-09-10", "type": "buy", "item_id": 2},
        {"date": "2024-10-14", "type": "view", "item_id": 3},
        {"date": "2024-11-20", "type": "buy", "item_id": 1},
        {"date": "2024-12-10", "type": "view", "item_id": 4},
        {"date": "2025-01-15", "type": "buy", "item_id": 2},
        {"date": "2025-02-10", "type": "view", "item_id": 3},
        {"date": "2025-02-18", "type": "buy", "item_id": 1},
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")


class DiscoveryTuningTests(unittest.TestCase):
    def test_tune_discovery_weights_writes_expected_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir) / "data"
            artifacts_dir = Path(tmp_dir) / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)
            artifacts_dir.mkdir(parents=True, exist_ok=True)

            _write_catalog(data_dir / "mini_catalog.json")
            _write_user_events(data_dir / "user1_activity.json")

            cfg_path = Path(tmp_dir) / "config.yaml"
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
                        "rolling_windows:",
                        "  label_horizon_days: 28",
                        "  horizon_grid_days: [21, 28]",
                        "  snapshot_start_date: '2024-06-01'",
                        "  validation_start_date: '2024-09-01'",
                        "  snapshot_cadence: monthly",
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
                        "  max_profile_events: 60",
                        "  max_candidates: 2000",
                        "  per_category_limit: 300",
                        "  global_quality_fallback: 700",
                        "embeddings:",
                        "  enabled: true",
                        "  provider: tfidf_svd",
                        "  force_rebuild: true",
                        "  semantic_top_k: 50",
                        "  content_blend_weight: 0.45",
                        "  providers:",
                        "    tfidf_svd:",
                        "      min_df: 1",
                        "      max_features: 128",
                        "      ngram_max: 2",
                        "      n_components: 8",
                        "discovery_tuning:",
                        "  enabled: true",
                        "  guardrails:",
                        "    max_candidate_recall_regression: 0.05",
                        "    min_ild_absolute: 0.0",
                        "  search:",
                        "    num_trials: 4",
                        "    seed: 7",
                        "evaluation:",
                        "  buy_gain: 3.0",
                        "  view_gain: 1.0",
                    ]
                ),
                encoding="utf-8",
            )

            result = tune_discovery_weights(str(cfg_path), run_id="tuning_test")
            self.assertEqual(result["run_id"], "tuning_test")
            weights_path = artifacts_dir / "discovery_weights.json"
            weights_report_path = artifacts_dir / "discovery_weights_report.json"
            horizon_report_path = artifacts_dir / "discovery_horizon_report.json"

            self.assertTrue(weights_path.exists())
            self.assertTrue(weights_report_path.exists())
            self.assertTrue(horizon_report_path.exists())

            weights_payload = json.loads(weights_path.read_text(encoding="utf-8"))
            self.assertIn("weights", weights_payload)
            self.assertIn("component_weights", weights_payload["weights"])
            self.assertIn("semantic_feature_weights", weights_payload["weights"])
            self.assertIn("content_blend_weight", weights_payload["weights"])
            self.assertEqual(weights_payload["config"]["label_horizon_days"], 28)


if __name__ == "__main__":
    unittest.main()
