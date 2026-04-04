import copy
import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

import pandas as pd

from src.discovery import build_user_intent, retrieve_candidates
from src.embeddings import build_user_embedding_profile, candidate_embedding_features, ensure_item_embeddings
from src.io_utils import prepare_catalog_features


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class EmbeddingsTests(unittest.TestCase):
    def setUp(self) -> None:
        raw_catalog = pd.DataFrame(
            [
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
                    "price": {"price": 10.0},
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
                    "price": {"price": 11.0},
                    "stats": {"views": {"2024-12": 10}, "buys": {"2024-12": 2}},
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
                    "price": {"price": 250.0},
                    "stats": {"views": {"2024-12": 4}, "buys": {"2024-12": 1}},
                },
            ]
        )
        self.catalog = prepare_catalog_features(raw_catalog)
        self.cfg = {
            "embeddings": {
                "enabled": True,
                "provider": "tfidf_svd",
                "force_rebuild": True,
                "semantic_top_k": 3,
                "content_blend_weight": 0.45,
                "buy_base_weight": 1.0,
                "view_base_weight": 0.35,
                "buy_decay_days": 45.0,
                "view_decay_days": 21.0,
                "recent_item_top_n": 5,
                "providers": {
                    "tfidf_svd": {
                        "min_df": 1,
                        "max_features": 64,
                        "ngram_max": 2,
                        "n_components": 4,
                    }
                },
            },
            "discovery": {
                "recent_window_days": 14,
                "max_profile_events": 20,
                "max_candidates": 20,
                "per_category_limit": 20,
                "global_quality_fallback": 20,
            },
        }

    def test_embedding_artifacts_preserve_row_to_item_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = ensure_item_embeddings(self.catalog, tmp_dir, self.cfg)

            self.assertIsNotNone(store)
            self.assertEqual(store.item_ids.tolist(), self.catalog["item_id"].tolist())

            index_payload = json.loads(Path(tmp_dir, "item_embedding_index.json").read_text(encoding="utf-8"))
            mapped_item_ids = [row["item_id"] for row in index_payload["items"]]
            self.assertEqual(mapped_item_ids, self.catalog["item_id"].tolist())
            self.assertEqual(index_payload["metadata"]["item_count"], len(self.catalog))

            reuse_cfg = dict(self.cfg)
            reuse_cfg["embeddings"] = dict(self.cfg["embeddings"])
            reuse_cfg["embeddings"]["force_rebuild"] = False
            reloaded = ensure_item_embeddings(self.catalog, tmp_dir, reuse_cfg)
            self.assertEqual(reloaded.item_ids.tolist(), store.item_ids.tolist())
            self.assertEqual(reloaded.metadata["catalog_signature"], store.metadata["catalog_signature"])

    def test_user_embedding_uses_only_pre_cutoff_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = ensure_item_embeddings(self.catalog, tmp_dir, self.cfg)

            events = pd.DataFrame(
                [
                    {"user_id": "user1", "date": "2025-01-10", "type": "buy", "item_id": 1},
                    {"user_id": "user1", "date": "2025-02-10", "type": "buy", "item_id": 3},
                ]
            )

            profile = build_user_embedding_profile(events, pd.Timestamp("2025-02-01"), store, self.cfg)
            sims = candidate_embedding_features([1, 3], store, profile).set_index("item_id")

            self.assertEqual(profile.recent_buy_item_ids, [1])
            self.assertGreater(float(sims.loc[1, "sim_buy_embedding"]), float(sims.loc[3, "sim_buy_embedding"]))

    def test_semantic_candidates_deduplicate_and_tag_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = ensure_item_embeddings(self.catalog, tmp_dir, self.cfg)

            train = pd.DataFrame(
                [
                    {"user_id": "user1", "date": "2025-01-10", "type": "buy", "item_id": 1},
                    {"user_id": "user1", "date": "2025-01-15", "type": "view", "item_id": 2},
                ]
            )

            ref_date = pd.Timestamp("2025-02-01")
            intent = build_user_intent(train, self.catalog, ref_date=ref_date, cfg=self.cfg)
            profile = build_user_embedding_profile(train, ref_date, store, self.cfg)

            cands = retrieve_candidates(
                user_id="user1",
                user_train_df=train,
                catalog_df=self.catalog,
                intent=intent,
                cfg=self.cfg,
                item_store=store,
                embedding_profile=profile,
            )

            self.assertEqual(len(cands), cands["item_id"].nunique())
            self.assertNotIn(1, cands["item_id"].tolist())

            apple_neighbor = cands[cands["item_id"] == 2].iloc[0]
            self.assertEqual(int(apple_neighbor["heuristic_candidate"]), 1)
            self.assertEqual(int(apple_neighbor["semantic_candidate"]), 1)

    def test_openai_compatible_provider_batches_requests_and_reuses_cache(self) -> None:
        env_name = "TEST_EMBEDDING_API_KEY"
        prior_env = os.environ.get(env_name)
        requests_log: list[dict] = []

        def fake_urlopen(req, timeout=0):  # type: ignore[no-untyped-def]
            payload = json.loads(req.data.decode("utf-8"))
            batch = payload.get("input", [])
            if isinstance(batch, str):
                batch = [batch]

            requests_log.append(
                {
                    "url": req.full_url,
                    "timeout": timeout,
                    "headers": dict(req.header_items()),
                    "payload": payload,
                }
            )

            data = []
            for idx, text in enumerate(batch):
                text = str(text)
                vector = [
                    float(len(text)),
                    float(text.lower().count("apple")),
                    float(text.lower().count("drill")),
                    float((sum(ord(ch) for ch in text) % 97) + 1),
                ]
                data.append({"index": idx, "embedding": vector})

            return _FakeHTTPResponse({"data": data, "model": payload.get("model")})

        try:
            os.environ[env_name] = "unit-test-key"

            with tempfile.TemporaryDirectory() as tmp_dir, mock.patch("src.embeddings.request.urlopen", side_effect=fake_urlopen):
                cfg = copy.deepcopy(self.cfg)
                cfg["embeddings"]["provider"] = "openai_compatible"
                cfg["embeddings"]["providers"]["openai_compatible"] = {
                    "endpoint_url": "https://example.test/v1/embeddings",
                    "model": "mock-embedding-v1",
                    "dimensions": 4,
                    "batch_size": 2,
                    "timeout_seconds": 5.0,
                    "max_retries": 0,
                    "retry_backoff_seconds": 0.0,
                    "api_key_env": env_name,
                }

                store = ensure_item_embeddings(self.catalog, tmp_dir, cfg)

                self.assertEqual(store.metadata["provider"], "openai_compatible")
                self.assertEqual(store.metadata["model_name"], "mock-embedding-v1")
                self.assertEqual(int(store.metadata["embedding_dimension"]), 4)
                self.assertEqual(len(requests_log), 2)

                total_inputs = sum(len(req["payload"]["input"]) for req in requests_log)
                self.assertEqual(total_inputs, len(self.catalog))

                first_request = requests_log[0]
                self.assertEqual(first_request["url"], "https://example.test/v1/embeddings")
                self.assertEqual(first_request["headers"]["Authorization"], "Bearer unit-test-key")
                self.assertEqual(first_request["payload"]["model"], "mock-embedding-v1")
                self.assertEqual(first_request["payload"]["dimensions"], 4)
                self.assertEqual(first_request["payload"]["encoding_format"], "float")

                requests_log.clear()
                cached_cfg = copy.deepcopy(cfg)
                cached_cfg["embeddings"]["force_rebuild"] = False
                reloaded = ensure_item_embeddings(self.catalog, tmp_dir, cached_cfg)
                self.assertEqual(reloaded.item_ids.tolist(), store.item_ids.tolist())
                self.assertEqual(requests_log, [])
        finally:
            if prior_env is None:
                os.environ.pop(env_name, None)
            else:
                os.environ[env_name] = prior_env

    def test_openai_compatible_provider_honors_retry_hint_on_429(self) -> None:
        env_name = "TEST_EMBEDDING_API_KEY"
        prior_env = os.environ.get(env_name)
        attempts = {"count": 0}

        def flaky_urlopen(req, timeout=0):  # type: ignore[no-untyped-def]
            attempts["count"] += 1
            payload = json.loads(req.data.decode("utf-8"))
            batch = payload.get("input", [])
            if isinstance(batch, str):
                batch = [batch]

            if attempts["count"] == 1:
                message = (
                    "Quota exceeded for metric. "
                    "Please retry in 1.5s."
                )
                raise HTTPError(
                    req.full_url,
                    429,
                    "Too Many Requests",
                    hdrs=None,
                    fp=BytesIO(json.dumps({"error": {"message": message}}).encode("utf-8")),
                )

            data = []
            for idx, text in enumerate(batch):
                text = str(text)
                vector = [
                    float(len(text)),
                    float(text.lower().count("apple")),
                    float(text.lower().count("drill")),
                    float((sum(ord(ch) for ch in text) % 97) + 1),
                ]
                data.append({"index": idx, "embedding": vector})
            return _FakeHTTPResponse({"data": data, "model": payload.get("model")})

        try:
            os.environ[env_name] = "unit-test-key"

            with tempfile.TemporaryDirectory() as tmp_dir, mock.patch(
                "src.embeddings.request.urlopen",
                side_effect=flaky_urlopen,
            ), mock.patch("src.embeddings.time.sleep") as sleep_mock:
                cfg = copy.deepcopy(self.cfg)
                cfg["embeddings"]["provider"] = "openai_compatible"
                cfg["embeddings"]["providers"]["openai_compatible"] = {
                    "endpoint_url": "https://example.test/v1/embeddings",
                    "model": "mock-embedding-v1",
                    "dimensions": 4,
                    "batch_size": 10,
                    "timeout_seconds": 5.0,
                    "max_retries": 2,
                    "retry_backoff_seconds": 0.1,
                    "api_key_env": env_name,
                }

                store = ensure_item_embeddings(self.catalog, tmp_dir, cfg)

                self.assertIsNotNone(store)
                self.assertEqual(attempts["count"], 2)
                sleep_mock.assert_called_once()
                self.assertGreaterEqual(float(sleep_mock.call_args.args[0]), 1.5)
        finally:
            if prior_env is None:
                os.environ.pop(env_name, None)
            else:
                os.environ[env_name] = prior_env

    def test_openai_compatible_provider_resumes_from_partial_checkpoint(self) -> None:
        env_name = "TEST_EMBEDDING_API_KEY"
        prior_env = os.environ.get(env_name)
        requests_log: list[dict] = []
        fail_after_first_batch = {"enabled": True}

        def resumable_urlopen(req, timeout=0):  # type: ignore[no-untyped-def]
            payload = json.loads(req.data.decode("utf-8"))
            batch = payload.get("input", [])
            if isinstance(batch, str):
                batch = [batch]
            requests_log.append({"batch_size": len(batch), "payload": payload})

            if fail_after_first_batch["enabled"] and len(requests_log) == 2:
                raise HTTPError(
                    req.full_url,
                    500,
                    "Internal Server Error",
                    hdrs=None,
                    fp=BytesIO(json.dumps({"error": {"message": "temporary failure"}}).encode("utf-8")),
                )

            data = []
            for idx, text in enumerate(batch):
                text = str(text)
                vector = [
                    float(len(text)),
                    float(text.lower().count("apple")),
                    float(text.lower().count("drill")),
                    float((sum(ord(ch) for ch in text) % 97) + 1),
                ]
                data.append({"index": idx, "embedding": vector})
            return _FakeHTTPResponse({"data": data, "model": payload.get("model")})

        try:
            os.environ[env_name] = "unit-test-key"

            with tempfile.TemporaryDirectory() as tmp_dir, mock.patch(
                "src.embeddings.request.urlopen",
                side_effect=resumable_urlopen,
            ):
                cfg = copy.deepcopy(self.cfg)
                cfg["embeddings"]["provider"] = "openai_compatible"
                cfg["embeddings"]["providers"]["openai_compatible"] = {
                    "endpoint_url": "https://example.test/v1/embeddings",
                    "model": "mock-embedding-v1",
                    "dimensions": 4,
                    "batch_size": 2,
                    "timeout_seconds": 5.0,
                    "max_retries": 0,
                    "retry_backoff_seconds": 0.0,
                    "api_key_env": env_name,
                }

                with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
                    ensure_item_embeddings(self.catalog, tmp_dir, cfg)

                partial_meta = json.loads(Path(tmp_dir, "item_embedding_partial.json").read_text(encoding="utf-8"))
                self.assertEqual(int(partial_meta["completed_rows"]), 2)
                self.assertTrue(Path(tmp_dir, "item_embeddings.partial.npy").exists())

                fail_after_first_batch["enabled"] = False
                requests_log.clear()

                resumed_cfg = copy.deepcopy(cfg)
                resumed_cfg["embeddings"]["force_rebuild"] = False
                store = ensure_item_embeddings(self.catalog, tmp_dir, resumed_cfg)

                self.assertEqual(store.item_ids.tolist(), [1, 2, 3])
                self.assertEqual(len(requests_log), 1)
                self.assertEqual(int(requests_log[0]["batch_size"]), 1)
                self.assertFalse(Path(tmp_dir, "item_embedding_partial.json").exists())
                self.assertFalse(Path(tmp_dir, "item_embeddings.partial.npy").exists())
        finally:
            if prior_env is None:
                os.environ.pop(env_name, None)
            else:
                os.environ[env_name] = prior_env


if __name__ == "__main__":
    unittest.main()
