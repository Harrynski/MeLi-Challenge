import json
import tempfile
import unittest
from pathlib import Path

from src.pipeline import run


class EmbeddingScopePipelineTests(unittest.TestCase):
    def test_train_candidate_union_scope_reduces_embedding_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir) / "data"
            artifacts_dir = Path(tmp_dir) / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            catalog_rows = [
                {
                    "item_id": 1,
                    "title": "apple juice pack",
                    "category_id": 10,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["juice"],
                    "price": {"price": 10.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 30}, "buys": {"2024-12": 9}},
                },
                {
                    "item_id": 2,
                    "title": "orange juice pack",
                    "category_id": 10,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["juice"],
                    "price": {"price": 11.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 20}, "buys": {"2024-12": 6}},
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
                    "stats": {"views": {"2024-12": 10}, "buys": {"2024-12": 4}},
                },
                {
                    "item_id": 4,
                    "title": "garden hose 20m",
                    "category_id": 30,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["garden"],
                    "price": {"price": 40.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 1}, "buys": {"2024-12": 0}},
                },
            ]
            catalog_path = data_dir / "mini_catalog.json"
            with catalog_path.open("w", encoding="utf-8") as f:
                for row in catalog_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            user_events = [
                {"date": "2025-01-10", "type": "view", "item_id": 1},
                {"date": "2025-01-15", "type": "view", "item_id": 2},
                {"date": "2025-02-10", "type": "buy", "item_id": 2},
            ]
            (data_dir / "user1_activity.json").write_text(json.dumps(user_events), encoding="utf-8")

            cfg_path = Path(tmp_dir) / "scope_config.yaml"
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
                        "  max_candidates: 2",
                        "  per_category_limit: 1",
                        "  global_quality_fallback: 1",
                        "embeddings:",
                        "  enabled: true",
                        "  provider: tfidf_svd",
                        "  scope: train_candidate_union",
                        "  force_rebuild: true",
                        "  semantic_top_k: 1",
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

            index_payload = json.loads((artifacts_dir / "item_embedding_index.json").read_text(encoding="utf-8"))
            embedded_item_ids = [row["item_id"] for row in index_payload["items"]]

            self.assertLess(len(embedded_item_ids), len(catalog_rows))
            self.assertEqual(set(embedded_item_ids), {1})

    def test_train_candidate_union_scope_honors_scope_max_items(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir) / "data"
            artifacts_dir = Path(tmp_dir) / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            catalog_rows = [
                {
                    "item_id": 1,
                    "title": "apple juice pack",
                    "category_id": 10,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["juice"],
                    "price": {"price": 10.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 30}, "buys": {"2024-12": 9}},
                },
                {
                    "item_id": 2,
                    "title": "orange juice pack",
                    "category_id": 10,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["juice"],
                    "price": {"price": 11.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 20}, "buys": {"2024-12": 6}},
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
                    "stats": {"views": {"2024-12": 10}, "buys": {"2024-12": 4}},
                },
            ]
            catalog_path = data_dir / "mini_catalog.json"
            with catalog_path.open("w", encoding="utf-8") as f:
                for row in catalog_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            user_events = [
                {"date": "2025-01-10", "type": "view", "item_id": 1},
                {"date": "2025-01-12", "type": "view", "item_id": 2},
                {"date": "2025-01-15", "type": "view", "item_id": 3},
                {"date": "2025-02-10", "type": "buy", "item_id": 2},
            ]
            (data_dir / "user1_activity.json").write_text(json.dumps(user_events), encoding="utf-8")

            cfg_path = Path(tmp_dir) / "scope_limited_config.yaml"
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
                        "  max_candidates: 3",
                        "  per_category_limit: 3",
                        "  global_quality_fallback: 0",
                        "embeddings:",
                        "  enabled: true",
                        "  provider: tfidf_svd",
                        "  scope: train_candidate_union",
                        "  scope_max_items: 2",
                        "  force_rebuild: true",
                        "  semantic_top_k: 1",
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

            index_payload = json.loads((artifacts_dir / "item_embedding_index.json").read_text(encoding="utf-8"))
            embedded_item_ids = [row["item_id"] for row in index_payload["items"]]

            self.assertEqual(len(embedded_item_ids), 2)
            self.assertEqual(embedded_item_ids, [1, 2])


if __name__ == "__main__":
    unittest.main()
