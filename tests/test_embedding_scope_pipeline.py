import json
import tempfile
import unittest
from pathlib import Path

from src.pipeline import run


def _write_catalog(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_config(
    path: Path,
    data_dir: Path,
    artifacts_dir: Path,
    discovery_extra_lines: list[str],
    embedding_extra_lines: list[str],
) -> None:
    lines = [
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
        *discovery_extra_lines,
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
        *embedding_extra_lines,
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
    path.write_text("\n".join(lines), encoding="utf-8")


def _read_embedded_item_ids(artifacts_dir: Path) -> list[int]:
    payload = json.loads((artifacts_dir / "item_embedding_index.json").read_text(encoding="utf-8"))
    return [int(row["item_id"]) for row in payload["items"]]


class EmbeddingScopePipelineTests(unittest.TestCase):
    def test_train_candidate_union_scope_reduces_embedding_catalog_and_keeps_train_interaction_seeds(self) -> None:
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
            _write_catalog(data_dir / "mini_catalog.json", catalog_rows)
            (data_dir / "user1_activity.json").write_text(
                json.dumps(
                    [
                        {"date": "2025-01-10", "type": "view", "item_id": 1},
                        {"date": "2025-01-15", "type": "view", "item_id": 2},
                        {"date": "2025-02-10", "type": "buy", "item_id": 2},
                    ]
                ),
                encoding="utf-8",
            )

            cfg_path = Path(tmp_dir) / "scope_config.yaml"
            _write_config(
                cfg_path,
                data_dir,
                artifacts_dir,
                discovery_extra_lines=[
                    "  max_candidates: 2",
                    "  per_category_limit: 1",
                    "  global_quality_fallback: 1",
                ],
                embedding_extra_lines=[],
            )

            run(str(cfg_path))

            embedded_item_ids = _read_embedded_item_ids(artifacts_dir)
            self.assertLess(len(embedded_item_ids), len(catalog_rows))
            self.assertEqual(embedded_item_ids, [1, 2])

    def test_train_candidate_union_scope_honors_scope_max_items_after_reserving_train_interactions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir) / "data"
            artifacts_dir = Path(tmp_dir) / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            catalog_rows = [
                {
                    "item_id": 1,
                    "title": "apple juice premium",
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
                    "title": "apple juice standard",
                    "category_id": 10,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["juice"],
                    "price": {"price": 11.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 18}, "buys": {"2024-12": 4}},
                },
                {
                    "item_id": 3,
                    "title": "garden hose 20m",
                    "category_id": 30,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["garden"],
                    "price": {"price": 40.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 2}, "buys": {"2024-12": 0}},
                },
            ]
            _write_catalog(data_dir / "mini_catalog.json", catalog_rows)
            (data_dir / "user1_activity.json").write_text(
                json.dumps(
                    [
                        {"date": "2025-01-15", "type": "view", "item_id": 3},
                        {"date": "2025-02-10", "type": "buy", "item_id": 1},
                    ]
                ),
                encoding="utf-8",
            )

            cfg_path = Path(tmp_dir) / "scope_limited_config.yaml"
            _write_config(
                cfg_path,
                data_dir,
                artifacts_dir,
                discovery_extra_lines=[
                    "  max_candidates: 3",
                    "  per_category_limit: 3",
                    "  global_quality_fallback: 2",
                ],
                embedding_extra_lines=[
                    "  scope_max_items: 2",
                ],
            )

            run(str(cfg_path))

            embedded_item_ids = _read_embedded_item_ids(artifacts_dir)
            self.assertEqual(embedded_item_ids, [3, 1])

    def test_train_candidate_union_scope_rejects_cap_smaller_than_train_interaction_seed_set(self) -> None:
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
            _write_catalog(data_dir / "mini_catalog.json", catalog_rows)
            (data_dir / "user1_activity.json").write_text(
                json.dumps(
                    [
                        {"date": "2025-01-10", "type": "view", "item_id": 1},
                        {"date": "2025-01-12", "type": "view", "item_id": 2},
                        {"date": "2025-01-15", "type": "view", "item_id": 3},
                    ]
                ),
                encoding="utf-8",
            )

            cfg_path = Path(tmp_dir) / "scope_too_small_config.yaml"
            _write_config(
                cfg_path,
                data_dir,
                artifacts_dir,
                discovery_extra_lines=[
                    "  max_candidates: 3",
                    "  per_category_limit: 3",
                    "  global_quality_fallback: 0",
                ],
                embedding_extra_lines=[
                    "  scope_max_items: 2",
                ],
            )

            with self.assertRaisesRegex(
                ValueError,
                r"scope_max_items=2.*mandatory train-interaction seeds require 3 items",
            ):
                run(str(cfg_path))

    def test_scoped_embeddings_do_not_limit_full_catalog_discovery_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir) / "data"
            artifacts_dir = Path(tmp_dir) / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            catalog_rows = [
                {
                    "item_id": 1,
                    "title": "apple juice starter",
                    "category_id": 10,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["juice"],
                    "price": {"price": 10.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 4}, "buys": {"2024-12": 1}},
                },
                {
                    "item_id": 2,
                    "title": "apple juice premium",
                    "category_id": 10,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["juice"],
                    "price": {"price": 11.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 40}, "buys": {"2024-12": 10}},
                },
                {
                    "item_id": 3,
                    "title": "garden shovel heavy duty",
                    "category_id": 20,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["garden"],
                    "price": {"price": 20.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 30}, "buys": {"2024-12": 8}},
                },
                {
                    "item_id": 4,
                    "title": "paper clips box",
                    "category_id": 30,
                    "condition": "new",
                    "listing_type": "gold_special",
                    "shipping_type": "drop_off",
                    "status": "active",
                    "seller_info": {"seller_reputation": "green"},
                    "tags": ["office"],
                    "price": {"price": 3.0, "currency_id": "ARS"},
                    "stats": {"views": {"2024-12": 1}, "buys": {"2024-12": 0}},
                },
            ]
            _write_catalog(data_dir / "mini_catalog.json", catalog_rows)
            (data_dir / "user1_activity.json").write_text(
                json.dumps(
                    [
                        {"date": "2025-01-10", "type": "view", "item_id": 1},
                        {"date": "2025-02-10", "type": "buy", "item_id": 2},
                    ]
                ),
                encoding="utf-8",
            )

            cfg_path = Path(tmp_dir) / "scope_regression_config.yaml"
            _write_config(
                cfg_path,
                data_dir,
                artifacts_dir,
                discovery_extra_lines=[
                    "  max_candidates: 4",
                    "  per_category_limit: 2",
                    "  global_quality_fallback: 2",
                ],
                embedding_extra_lines=[
                    "  scope_max_items: 2",
                ],
            )

            run(str(cfg_path))

            embedded_item_ids = _read_embedded_item_ids(artifacts_dir)
            recommendations = json.loads((artifacts_dir / "recommendations.json").read_text(encoding="utf-8"))
            retrieval_metrics = json.loads((artifacts_dir / "retrieval_metrics.json").read_text(encoding="utf-8"))

            self.assertEqual(embedded_item_ids, [1, 2])
            self.assertLessEqual(retrieval_metrics["macro"]["candidate_count"], 4)
            self.assertGreater(retrieval_metrics["macro"]["candidate_count"], len(embedded_item_ids))
            self.assertIn(3, recommendations[0]["recommended_items"])
            self.assertNotIn(3, embedded_item_ids)


if __name__ == "__main__":
    unittest.main()
