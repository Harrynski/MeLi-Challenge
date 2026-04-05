from __future__ import annotations

import unittest
from types import SimpleNamespace

import pandas as pd

from src.discovery import mmr_rerank_topk, retrieve_candidates, score_discovery_candidates


class _FakeItemStore:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def topk(self, vector, top_k: int, exclude_ids: set[int] | None = None) -> pd.DataFrame:
        del vector
        excluded = {int(item_id) for item_id in (exclude_ids or set())}
        kept = [row for row in self.rows if int(row["item_id"]) not in excluded]
        return pd.DataFrame(kept[:top_k])


class DiscoveryTests(unittest.TestCase):
    def test_component_ranges_and_monotonicity(self) -> None:
        candidates = pd.DataFrame(
            [
                {
                    "item_id": 1,
                    "title": "coffee beans premium",
                    "title_clean": "coffee beans premium",
                    "category_id": 10,
                    "price_value": 100.0,
                    "quality_prior": 0.9,
                },
                {
                    "item_id": 2,
                    "title": "coffee beans budget",
                    "title_clean": "coffee beans budget",
                    "category_id": 10,
                    "price_value": 100.0,
                    "quality_prior": 0.2,
                },
            ]
        )
        intent = {
            "buy_cat_signal": {10: 1.0},
            "view_cat_signal": {10: 1.0},
            "top_categories": [10],
            "median_price": 100.0,
            "iqr_price": 20.0,
            "recent_view_items": set(),
            "recent_buy_items": set(),
            "recent_categories": set(),
            "profile_titles": [],
        }
        cfg = {
            "discovery": {
                "w_behavior": 0.40,
                "w_content": 0.25,
                "w_price": 0.15,
                "w_quality": 0.15,
                "w_freshness": 0.05,
            }
        }

        scored = score_discovery_candidates(candidates, intent, pd.DataFrame(), pd.DataFrame(), cfg)
        for col in ["B", "C", "P", "Q", "F"]:
            self.assertTrue(((scored[col] >= 0.0) & (scored[col] <= 1.0)).all())

        # Same setup except quality_prior, so higher quality should rank higher.
        self.assertGreater(float(scored.iloc[0]["score"]), float(scored.iloc[1]["score"]))
        self.assertEqual(int(scored.iloc[0]["item_id"]), 1)

    def test_mmr_constraints_category_and_duplicates(self) -> None:
        scored = pd.DataFrame(
            [
                {"item_id": 1, "title": "iphone case clear", "category_id": 100, "score": 0.95},
                {"item_id": 2, "title": "iphone case clear", "category_id": 100, "score": 0.90},
                {"item_id": 3, "title": "iphone cable", "category_id": 100, "score": 0.89},
                {"item_id": 4, "title": "android charger", "category_id": 200, "score": 0.85},
                {"item_id": 5, "title": "laptop stand", "category_id": 300, "score": 0.80},
            ]
        )

        cfg = {
            "discovery": {
                "mmr_lambda": 0.75,
                "max_same_category_in_4": 2,
                "near_duplicate_title_threshold": 0.9,
            }
        }

        result = mmr_rerank_topk(scored, pd.DataFrame(), 4, cfg)
        self.assertLessEqual(len(result), 4)

        cat_counts = result["category_id"].value_counts().to_dict()
        self.assertTrue(all(v <= 2 for v in cat_counts.values()))

        titles = result["title"].tolist()
        self.assertEqual(len(titles), len(set(titles)))

    def test_retrieve_candidates_caps_final_pool_and_keeps_highest_priority_rows(self) -> None:
        catalog = pd.DataFrame(
            [
                {"item_id": 1, "category_id": 10, "quality_prior": 0.95},
                {"item_id": 2, "category_id": 10, "quality_prior": 0.90},
                {"item_id": 3, "category_id": 10, "quality_prior": 0.70},
                {"item_id": 4, "category_id": 20, "quality_prior": 0.65},
            ]
        )
        intent = {"top_categories": [10], "bought_items": set()}
        cfg = {
            "discovery": {
                "max_candidates": 3,
                "per_category_limit": 3,
                "global_quality_fallback": 0,
            },
            "embeddings": {"semantic_top_k": 2},
        }
        item_store = _FakeItemStore(
            [
                {"item_id": 4, "semantic_similarity": 0.99},
                {"item_id": 2, "semantic_similarity": 0.60},
            ]
        )
        embedding_profile = SimpleNamespace(buy_embedding=None, overall_embedding=object())

        candidates = retrieve_candidates(
            user_id="user1",
            user_train_df=pd.DataFrame(),
            catalog_df=catalog,
            intent=intent,
            cfg=cfg,
            item_store=item_store,
            embedding_profile=embedding_profile,
        )

        self.assertEqual(candidates["item_id"].astype(int).tolist(), [2, 1, 3])
        self.assertEqual(len(candidates), 3)

    def test_retrieve_candidates_uses_item_id_tiebreak_for_final_cap(self) -> None:
        catalog = pd.DataFrame(
            [
                {"item_id": 7, "category_id": 30, "quality_prior": 0.50},
                {"item_id": 8, "category_id": 30, "quality_prior": 0.50},
            ]
        )
        intent = {"top_categories": [], "bought_items": set()}
        cfg = {
            "discovery": {
                "max_candidates": 1,
                "per_category_limit": 0,
                "global_quality_fallback": 0,
            },
            "embeddings": {"semantic_top_k": 2},
        }
        item_store = _FakeItemStore(
            [
                {"item_id": 8, "semantic_similarity": 0.80},
                {"item_id": 7, "semantic_similarity": 0.80},
            ]
        )
        embedding_profile = SimpleNamespace(buy_embedding=None, overall_embedding=object())

        candidates = retrieve_candidates(
            user_id="user1",
            user_train_df=pd.DataFrame(),
            catalog_df=catalog,
            intent=intent,
            cfg=cfg,
            item_store=item_store,
            embedding_profile=embedding_profile,
        )

        self.assertEqual(candidates["item_id"].astype(int).tolist(), [7])

    def test_retrieve_candidates_excludes_bought_items_before_final_cap(self) -> None:
        catalog = pd.DataFrame(
            [
                {"item_id": 1, "category_id": 10, "quality_prior": 0.99},
                {"item_id": 2, "category_id": 10, "quality_prior": 0.90},
                {"item_id": 3, "category_id": 10, "quality_prior": 0.80},
            ]
        )
        intent = {"top_categories": [10], "bought_items": {1}}
        cfg = {
            "discovery": {
                "max_candidates": 2,
                "per_category_limit": 3,
                "global_quality_fallback": 0,
            },
            "embeddings": {"semantic_top_k": 0},
        }

        candidates = retrieve_candidates(
            user_id="user1",
            user_train_df=pd.DataFrame(),
            catalog_df=catalog,
            intent=intent,
            cfg=cfg,
        )

        self.assertEqual(candidates["item_id"].astype(int).tolist(), [2, 3])
        self.assertNotIn(1, candidates["item_id"].astype(int).tolist())


if __name__ == "__main__":
    unittest.main()
