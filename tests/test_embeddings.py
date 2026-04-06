import copy
import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

import numpy as np
import pandas as pd

from src.discovery import build_user_intent, retrieve_candidates
from src.embeddings import (
    _canonical_provider_name,
    _sentence_transformers_provider_settings,
    build_user_embedding_profile,
    candidate_embedding_features,
    ensure_item_embeddings,
)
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


class _FakeSentenceTransformer:
    init_calls: list[dict] = []
    encode_calls: list[dict] = []

    def __init__(self, model_name: str, device=None, local_files_only: bool = False) -> None:
        self.model_name = model_name
        self.device = device
        self.local_files_only = local_files_only
        type(self).init_calls.append(
            {
                "model_name": model_name,
                "device": device,
                "local_files_only": local_files_only,
            }
        )

    @classmethod
    def reset(cls) -> None:
        cls.init_calls = []
        cls.encode_calls = []

    def encode(
        self,
        texts,
        batch_size: int = 32,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = False,
        show_progress_bar: bool = False,
    ):
        type(self).encode_calls.append(
            {
                "batch_size": batch_size,
                "convert_to_numpy": convert_to_numpy,
                "normalize_embeddings": normalize_embeddings,
                "show_progress_bar": show_progress_bar,
                "text_count": len(texts),
            }
        )
        rows = []
        model_bias = float((sum(ord(ch) for ch in self.model_name) % 17) + 1)
        for text in texts:
            text = str(text).lower()
            rows.append(
                [
                    float(len(text)),
                    float(text.count("apple")),
                    float(text.count("drill")),
                    float((sum(ord(ch) for ch in text) % 101) + model_bias),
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

    def test_sentence_transformers_provider_alias_resolution(self) -> None:
        self.assertEqual(_canonical_provider_name("sentence_transformers"), "sentence_transformers")
        self.assertEqual(_canonical_provider_name("sentence-transformers"), "sentence_transformers")

    def test_sentence_transformers_provider_settings_defaults(self) -> None:
        settings = _sentence_transformers_provider_settings({"embeddings": {"providers": {}}})
        self.assertEqual(settings["model"], "intfloat/multilingual-e5-small")
        self.assertEqual(settings["batch_size"], 64)
        self.assertEqual(settings["device"], "cpu")
        self.assertTrue(settings["normalize_embeddings"])
        self.assertFalse(settings["local_files_only"])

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

    def test_sentence_transformers_provider_builds_and_reuses_cache(self) -> None:
        _FakeSentenceTransformer.reset()
        with tempfile.TemporaryDirectory() as tmp_dir, mock.patch(
            "src.embeddings.SentenceTransformer",
            _FakeSentenceTransformer,
        ):
            cfg = copy.deepcopy(self.cfg)
            cfg["embeddings"]["provider"] = "sentence_transformers"
            cfg["embeddings"]["providers"]["sentence_transformers"] = {
                "model": "intfloat/multilingual-e5-small",
                "batch_size": 2,
                "device": "cpu",
                "normalize_embeddings": True,
                "local_files_only": True,
            }

            store = ensure_item_embeddings(self.catalog, tmp_dir, cfg)
            self.assertEqual(store.metadata["provider"], "sentence_transformers")
            self.assertEqual(store.metadata["model_name"], "intfloat/multilingual-e5-small")
            self.assertEqual(int(store.metadata["embedding_dimension"]), 4)
            self.assertEqual(len(_FakeSentenceTransformer.init_calls), 1)
            self.assertEqual(_FakeSentenceTransformer.encode_calls[0]["text_count"], len(self.catalog))

            cached_cfg = copy.deepcopy(cfg)
            cached_cfg["embeddings"]["force_rebuild"] = False
            reloaded = ensure_item_embeddings(self.catalog, tmp_dir, cached_cfg)
            self.assertEqual(reloaded.item_ids.tolist(), store.item_ids.tolist())
            self.assertEqual(len(_FakeSentenceTransformer.init_calls), 1)

    def test_sentence_transformers_provider_cache_invalidates_on_model_change(self) -> None:
        _FakeSentenceTransformer.reset()
        with tempfile.TemporaryDirectory() as tmp_dir, mock.patch(
            "src.embeddings.SentenceTransformer",
            _FakeSentenceTransformer,
        ):
            cfg = copy.deepcopy(self.cfg)
            cfg["embeddings"]["provider"] = "sentence_transformers"
            cfg["embeddings"]["providers"]["sentence_transformers"] = {
                "model": "intfloat/multilingual-e5-small",
                "batch_size": 2,
                "device": "cpu",
            }
            cfg["embeddings"]["force_rebuild"] = True
            ensure_item_embeddings(self.catalog, tmp_dir, cfg)

            rebuilt_cfg = copy.deepcopy(cfg)
            rebuilt_cfg["embeddings"]["force_rebuild"] = False
            rebuilt_cfg["embeddings"]["providers"]["sentence_transformers"]["model"] = "intfloat/multilingual-e5-base"
            ensure_item_embeddings(self.catalog, tmp_dir, rebuilt_cfg)

            self.assertEqual(len(_FakeSentenceTransformer.init_calls), 2)
            self.assertEqual(_FakeSentenceTransformer.init_calls[1]["model_name"], "intfloat/multilingual-e5-base")

    def test_sentence_transformers_provider_missing_dependency_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir, mock.patch("src.embeddings.SentenceTransformer", None):
            cfg = copy.deepcopy(self.cfg)
            cfg["embeddings"]["provider"] = "sentence_transformers"
            cfg["embeddings"]["providers"]["sentence_transformers"] = {}

            with self.assertRaisesRegex(RuntimeError, "sentence-transformers"):
                ensure_item_embeddings(self.catalog, tmp_dir, cfg)

    def test_sentence_transformers_profile_and_candidate_features_work(self) -> None:
        _FakeSentenceTransformer.reset()
        with tempfile.TemporaryDirectory() as tmp_dir, mock.patch(
            "src.embeddings.SentenceTransformer",
            _FakeSentenceTransformer,
        ):
            cfg = copy.deepcopy(self.cfg)
            cfg["embeddings"]["provider"] = "sentence_transformers"
            cfg["embeddings"]["providers"]["sentence_transformers"] = {
                "model": "intfloat/multilingual-e5-small",
                "batch_size": 2,
                "device": "cpu",
            }
            store = ensure_item_embeddings(self.catalog, tmp_dir, cfg)

            train = pd.DataFrame(
                [
                    {"user_id": "user1", "date": "2025-01-10", "type": "buy", "item_id": 1},
                    {"user_id": "user1", "date": "2025-01-15", "type": "view", "item_id": 2},
                ]
            )
            ref_date = pd.Timestamp("2025-02-01")
            profile = build_user_embedding_profile(train, ref_date, store, cfg)
            feats = candidate_embedding_features([2, 3], store, profile).set_index("item_id")

            self.assertIsNotNone(profile)
            self.assertIsNotNone(profile.overall_embedding)
            self.assertGreater(float(feats.loc[2, "sim_user_embedding"]), 0.0)
            self.assertGreater(float(feats.loc[2, "sim_recent_interactions_mean"]), 0.0)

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
