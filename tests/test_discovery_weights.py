from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.discovery_weights import (
    COMPONENT_WEIGHT_KEYS,
    SEMANTIC_FEATURE_WEIGHT_KEYS,
    resolve_runtime_discovery_weight_profile,
)


class DiscoveryWeightsTests(unittest.TestCase):
    def test_legacy_runtime_profile_preserves_existing_behavior(self) -> None:
        cfg = {
            "discovery": {
                "w_behavior": 2.0,
                "w_content": 1.0,
                "w_price": 0.5,
                "w_quality": 0.2,
                "w_freshness": 0.1,
            },
            "embeddings": {
                "content_blend_weight": 0.63,
            },
        }
        profile = resolve_runtime_discovery_weight_profile(cfg)
        self.assertEqual(profile.mode, "static")
        self.assertEqual(profile.source, "legacy_defaults")
        self.assertEqual(profile.component_weights["w_behavior"], 2.0)
        self.assertEqual(profile.component_weights["w_content"], 1.0)
        self.assertEqual(profile.component_weights["w_price"], 0.5)
        self.assertAlmostEqual(profile.content_blend_weight, 0.63)

    def test_static_profile_normalizes_component_and_semantic_weights(self) -> None:
        cfg = {
            "discovery": {
                "w_behavior": 0.20,
                "w_content": 0.60,
                "w_price": 0.15,
                "w_quality": 0.10,
                "w_freshness": 0.05,
            },
            "embeddings": {
                "content_blend_weight": 0.45,
            },
            "discovery_weights": {
                "mode": "static",
                "component_weights": {
                    "w_behavior": 2.0,
                    "w_content": 2.0,
                    "w_price": 1.0,
                    "w_quality": 1.0,
                    "w_freshness": 0.0,
                },
                "semantic_feature_weights": {
                    "sim_user_embedding": 3.0,
                    "sim_buy_embedding": 1.0,
                    "sim_view_embedding": 0.0,
                    "sim_recent_buys_max": 0.0,
                    "sim_recent_views_max": 0.0,
                    "sim_recent_interactions_mean": 0.0,
                    "semantic_similarity": 0.0,
                },
                "content_blend_weight": 0.40,
            },
        }
        profile = resolve_runtime_discovery_weight_profile(cfg)
        self.assertEqual(profile.mode, "static")
        self.assertEqual(profile.source, "discovery_weights_static")
        self.assertAlmostEqual(sum(profile.component_weights.values()), 1.0)
        self.assertAlmostEqual(sum(profile.semantic_feature_weights.values()), 1.0)
        self.assertAlmostEqual(profile.content_blend_weight, 0.40)
        self.assertEqual(set(profile.component_weights.keys()), set(COMPONENT_WEIGHT_KEYS))
        self.assertEqual(set(profile.semantic_feature_weights.keys()), set(SEMANTIC_FEATURE_WEIGHT_KEYS))

    def test_learned_profile_loads_from_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifacts_dir = Path(tmp_dir) / "artifacts"
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = artifacts_dir / "discovery_weights.json"
            payload = {
                "version": 1,
                "config": {
                    "embeddings_provider": "tfidf_svd",
                    "label_horizon_days": 28,
                },
                "weights": {
                    "component_weights": {
                        "w_behavior": 0.2,
                        "w_content": 0.6,
                        "w_price": 0.1,
                        "w_quality": 0.05,
                        "w_freshness": 0.05,
                    },
                    "semantic_feature_weights": {
                        "sim_user_embedding": 0.2,
                        "sim_buy_embedding": 0.2,
                        "sim_view_embedding": 0.1,
                        "sim_recent_buys_max": 0.2,
                        "sim_recent_views_max": 0.1,
                        "sim_recent_interactions_mean": 0.1,
                        "semantic_similarity": 0.1,
                    },
                    "content_blend_weight": 0.45,
                },
            }
            artifact_path.write_text(json.dumps(payload), encoding="utf-8")
            cfg = {
                "paths": {"artifacts_dir": str(artifacts_dir)},
                "embeddings": {"provider": "tfidf_svd"},
                "rolling_windows": {"label_horizon_days": 28},
                "discovery_weights": {
                    "mode": "learned",
                    "learned_weights_path": "discovery_weights.json",
                },
            }
            profile = resolve_runtime_discovery_weight_profile(cfg, artifacts_dir=artifacts_dir)
            self.assertEqual(profile.mode, "learned")
            self.assertTrue(profile.source.endswith("discovery_weights.json"))
            self.assertAlmostEqual(profile.content_blend_weight, 0.45)
            self.assertAlmostEqual(sum(profile.component_weights.values()), 1.0)
            self.assertAlmostEqual(sum(profile.semantic_feature_weights.values()), 1.0)

    def test_learned_profile_raises_on_provider_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifacts_dir = Path(tmp_dir) / "artifacts"
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = artifacts_dir / "discovery_weights.json"
            payload = {
                "config": {
                    "embeddings_provider": "openai_compatible",
                    "label_horizon_days": 28,
                },
                "weights": {
                    "component_weights": {
                        "w_behavior": 0.2,
                        "w_content": 0.6,
                        "w_price": 0.1,
                        "w_quality": 0.05,
                        "w_freshness": 0.05,
                    },
                    "semantic_feature_weights": {
                        "sim_user_embedding": 0.2,
                        "sim_buy_embedding": 0.2,
                        "sim_view_embedding": 0.1,
                        "sim_recent_buys_max": 0.2,
                        "sim_recent_views_max": 0.1,
                        "sim_recent_interactions_mean": 0.1,
                        "semantic_similarity": 0.1,
                    },
                    "content_blend_weight": 0.45,
                },
            }
            artifact_path.write_text(json.dumps(payload), encoding="utf-8")
            cfg = {
                "paths": {"artifacts_dir": str(artifacts_dir)},
                "embeddings": {"provider": "tfidf_svd"},
                "rolling_windows": {"label_horizon_days": 28},
                "discovery_weights": {
                    "mode": "learned",
                    "learned_weights_path": "discovery_weights.json",
                },
            }
            with self.assertRaises(ValueError):
                resolve_runtime_discovery_weight_profile(cfg, artifacts_dir=artifacts_dir)


if __name__ == "__main__":
    unittest.main()
