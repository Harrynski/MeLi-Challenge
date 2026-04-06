from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.discovery import mmr_rerank_topk, retrieve_candidates, score_discovery_candidates
from src.discovery_weights import DiscoveryWeightProfile


class _FakeItemStore:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.item_to_row = {}
        self.dim = 0
        self.embeddings = np.zeros((0, 0), dtype=np.float32)

    def topk(self, vector, top_k: int, exclude_ids: set[int] | None = None) -> pd.DataFrame:
        del vector
        excluded = {int(item_id) for item_id in (exclude_ids or set())}
        kept = [row for row in self.rows if int(row["item_id"]) not in excluded]
        return pd.DataFrame(kept[:top_k])

    def get_matrix(self, item_ids):  # noqa: ANN001
        del item_ids
        return np.zeros((0, self.dim), dtype=np.float32)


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

    def test_score_discovery_candidates_applies_provided_weight_profile(self) -> None:
        candidates = pd.DataFrame(
            [
                {
                    "item_id": 1,
                    "title": "coffee beans premium",
                    "title_clean": "coffee beans premium",
                    "category_id": 10,
                    "price_value": 100.0,
                    "quality_prior": 0.9,
                    "semantic_similarity": 0.2,
                },
                {
                    "item_id": 2,
                    "title": "tea green fresh",
                    "title_clean": "tea green fresh",
                    "category_id": 20,
                    "price_value": 300.0,
                    "quality_prior": 0.1,
                    "semantic_similarity": 0.9,
                },
            ]
        )
        intent = {
            "buy_cat_signal": {10: 1.0, 20: 0.0},
            "view_cat_signal": {10: 1.0, 20: 0.0},
            "top_categories": [10],
            "median_price": 100.0,
            "iqr_price": 20.0,
            "recent_view_items": set(),
            "recent_buy_items": set(),
            "recent_categories": set(),
            "profile_titles": ["coffee beans premium"],
        }
        cfg = {"discovery": {}, "embeddings": {"content_blend_weight": 0.45}}
        profile = DiscoveryWeightProfile(
            mode="static",
            source="test",
            component_weights={
                "w_behavior": 0.0,
                "w_content": 1.0,
                "w_price": 0.0,
                "w_quality": 0.0,
                "w_freshness": 0.0,
            },
            semantic_feature_weights={
                "sim_user_embedding": 0.0,
                "sim_buy_embedding": 0.0,
                "sim_view_embedding": 0.0,
                "sim_recent_buys_max": 0.0,
                "sim_recent_views_max": 0.0,
                "sim_recent_interactions_mean": 0.0,
                "semantic_similarity": 1.0,
            },
            content_blend_weight=1.0,
            metadata={},
        )
        embedding_profile = SimpleNamespace(
            overall_embedding=np.asarray([1.0], dtype=np.float32),
            buy_embedding=None,
            view_embedding=None,
            recent_buy_item_ids=[],
            recent_view_item_ids=[],
            recent_interaction_item_ids=[],
        )

        scored = score_discovery_candidates(
            candidates_df=candidates,
            intent=intent,
            user_train_df=pd.DataFrame(),
            catalog_df=pd.DataFrame(),
            cfg=cfg,
            item_store=_FakeItemStore([]),
            embedding_profile=embedding_profile,
            weight_profile=profile,
        )
        self.assertEqual(int(scored.iloc[0]["item_id"]), 2)
        self.assertAlmostEqual(float(scored.iloc[0]["score"]), float(scored.iloc[0]["semantic_similarity"]), places=6)


if __name__ == "__main__":
    unittest.main()
