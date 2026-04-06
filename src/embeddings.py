from __future__ import annotations

"""
Embeddings layer for discovery ranking.

This module provides three things:

1) Item embeddings + artifact caching
   - Builds a dense embedding matrix for catalog items using one of:
       - `tfidf_svd` (local, deterministic baseline)
       - `sentence_transformers` (local dense model via SentenceTransformers)
       - `openai_compatible` (API-backed embeddings via an OpenAI-compatible endpoint)
   - Persists artifacts under `artifacts/`:
       - `item_embeddings.npy` (row-normalized float32 vectors)
       - `item_embedding_index.json` (row_index -> item_id mapping + metadata)
   - Uses a catalog signature + provider settings + source text recipe to decide when rebuilds are needed.

2) Train-only user embedding profiles
   - Builds a user vector as a time-decayed weighted mean of the user's interacted item vectors.
   - Produces separate overall/buy/view vectors and lists of recent item ids.
   - Enforces temporal hygiene: only events strictly before `ref_date` are used.

3) Candidate embedding similarity features
   - Computes cosine-similarity features between candidate items and the user profile vectors and
     recent interacted items. These features feed into discovery scoring (`src/discovery.py`).
"""

import hashlib
import json
import os
import re
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib import error, request

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - exercised via dependency error path
    SentenceTransformer = None

from src.io_utils import EMBEDDING_TEXT_RECIPE
from src.slot1 import _dedupe_buy_same_day

PARTIAL_EMBEDDING_MATRIX_FILENAME = "item_embeddings.partial.npy"
PARTIAL_EMBEDDING_META_FILENAME = "item_embedding_partial.json"


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row (safe for NaNs/infs) to support cosine similarity via dot product."""
    arr = np.asarray(matrix, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return (arr / norms).astype(np.float32, copy=False)


def _normalize_vector(vector: np.ndarray | None) -> np.ndarray | None:
    """L2-normalize a single vector; returns None for empty/zero vectors."""
    if vector is None:
        return None
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(arr))
    if norm <= 0:
        return None
    return (arr / norm).astype(np.float32, copy=False)


def _cosine_to_unit_interval(values: np.ndarray) -> np.ndarray:
    """Clamp cosine-like values into [0,1] (we treat negative as 0 for downstream blending)."""
    return np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)


def _catalog_signature(catalog_df: pd.DataFrame) -> str:
    """
    Stable hash of the embedding source text for the catalog.

    If the signature changes, cached item embeddings are treated as stale and rebuilt.
    """
    digest = hashlib.sha1()
    sample = catalog_df[["item_id", "embedding_text"]].drop_duplicates(subset=["item_id"]).sort_values("item_id")
    for row in sample.itertuples(index=False):
        digest.update(str(int(row.item_id)).encode("utf-8"))
        digest.update(b"\t")
        digest.update(str(row.embedding_text).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass
class ItemEmbeddingStore:
    """
    In-memory embedding index.

    - `embeddings` are row-normalized, so cosine similarity is a dot product.
    - `topk()` returns nearest neighbors for a query vector.
    """
    item_ids: np.ndarray
    embeddings: np.ndarray
    metadata: dict

    def __post_init__(self) -> None:
        self.item_ids = np.asarray(self.item_ids, dtype=np.int64)
        self.embeddings = _normalize_rows(self.embeddings)
        self.item_to_row = {int(item_id): idx for idx, item_id in enumerate(self.item_ids.tolist())}

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 else 0

    def get_vector(self, item_id: int) -> np.ndarray | None:
        row = self.item_to_row.get(int(item_id))
        if row is None:
            return None
        return self.embeddings[row]

    def get_matrix(self, item_ids: list[int] | set[int] | tuple[int, ...]) -> np.ndarray:
        rows = [self.item_to_row[int(item_id)] for item_id in item_ids if int(item_id) in self.item_to_row]
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.embeddings[rows]

    def topk(self, vector: np.ndarray | None, top_k: int, exclude_ids: set[int] | None = None) -> pd.DataFrame:
        """
        Return the top-k nearest items by cosine similarity (dot product on unit vectors).

        `exclude_ids` can be used to filter out already-interacted items.
        """
        if vector is None or top_k <= 0 or self.embeddings.size == 0:
            return pd.DataFrame(columns=["item_id", "semantic_similarity"])

        vector = _normalize_vector(vector)
        if vector is None:
            return pd.DataFrame(columns=["item_id", "semantic_similarity"])

        scores = np.sum(self.embeddings * vector, axis=1, dtype=np.float64)
        if exclude_ids:
            for item_id in exclude_ids:
                row = self.item_to_row.get(int(item_id))
                if row is not None:
                    scores[row] = -np.inf

        finite = np.isfinite(scores)
        if not finite.any():
            return pd.DataFrame(columns=["item_id", "semantic_similarity"])

        valid_idx = np.flatnonzero(finite)
        valid_scores = scores[valid_idx]
        k = min(int(top_k), len(valid_idx))
        top_idx = valid_idx[np.argpartition(-valid_scores, k - 1)[:k]]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        return pd.DataFrame(
            {
                "item_id": self.item_ids[top_idx].astype(np.int64),
                "semantic_similarity": _cosine_to_unit_interval(scores[top_idx]),
            }
        )


@dataclass
class UserEmbeddingProfile:
    """User-level embedding vectors + recent interaction lists (used for similarity features)."""
    overall_embedding: np.ndarray | None
    buy_embedding: np.ndarray | None
    view_embedding: np.ndarray | None
    recent_buy_item_ids: list[int]
    recent_view_item_ids: list[int]
    recent_interaction_item_ids: list[int]


def _canonical_provider_name(provider: str | None) -> str:
    """Normalize provider aliases to internal provider ids."""
    name = str(provider or "").strip().lower()
    aliases = {
        "openai": "openai_compatible",
        "openai_api": "openai_compatible",
        "openai_compatible": "openai_compatible",
        "sentence-transformers": "sentence_transformers",
        "sentence_transformers": "sentence_transformers",
        "tfidf": "tfidf_svd",
        "tfidf_svd": "tfidf_svd",
    }
    return aliases.get(name, name)


def _safe_embedding_texts(catalog_df: pd.DataFrame) -> list[str]:
    """Ensure each catalog row has a non-empty embedding text (fallback to item_id)."""
    texts = catalog_df["embedding_text"].fillna("").astype(str).tolist()
    item_ids = catalog_df["item_id"].astype("int64").tolist()

    safe_texts = []
    for item_id, text in zip(item_ids, texts):
        cleaned = text.strip()
        safe_texts.append(cleaned or f"item_id: {int(item_id)}")
    return safe_texts


def _tfidf_provider_settings(cfg: dict) -> dict:
    """Read TF-IDF+SVD provider settings from config, applying defaults."""
    provider_cfg = cfg.get("embeddings", {}).get("providers", {}).get("tfidf_svd", {})
    return {
        "min_df": int(provider_cfg.get("min_df", 2)),
        "max_features": int(provider_cfg.get("max_features", 12000)),
        "ngram_max": int(provider_cfg.get("ngram_max", 2)),
        "n_components": int(provider_cfg.get("n_components", 128)),
        "power_iteration_normalizer": str(provider_cfg.get("power_iteration_normalizer", "OR")),
    }


def _openai_provider_settings(cfg: dict) -> dict:
    """Read OpenAI-compatible embedding provider settings from config, applying defaults."""
    provider_cfg = cfg.get("embeddings", {}).get("providers", {}).get("openai_compatible", {})
    api_key_env = str(provider_cfg.get("api_key_env", "OPENAI_API_KEY")).strip() or "OPENAI_API_KEY"
    inline_key = str(provider_cfg.get("api_key", "")).strip()
    dimensions = int(provider_cfg.get("dimensions", 0) or 0)

    return {
        "endpoint_url": str(provider_cfg.get("endpoint_url", "https://api.openai.com/v1/embeddings")).strip(),
        "model": str(provider_cfg.get("model", "text-embedding-3-small")).strip(),
        "dimensions": dimensions if dimensions > 0 else None,
        "batch_size": max(1, int(provider_cfg.get("batch_size", 64))),
        "timeout_seconds": float(provider_cfg.get("timeout_seconds", 60.0)),
        "max_retries": max(0, int(provider_cfg.get("max_retries", 3))),
        "retry_backoff_seconds": max(0.0, float(provider_cfg.get("retry_backoff_seconds", 1.0))),
        "api_key_env": api_key_env,
        "has_inline_api_key": bool(inline_key),
    }


def _sentence_transformers_provider_settings(cfg: dict) -> dict:
    """Read SentenceTransformers provider settings from config, applying defaults."""
    provider_cfg = cfg.get("embeddings", {}).get("providers", {}).get("sentence_transformers", {})
    return {
        "model": str(provider_cfg.get("model", "intfloat/multilingual-e5-small")).strip()
        or "intfloat/multilingual-e5-small",
        "batch_size": max(1, int(provider_cfg.get("batch_size", 64))),
        "device": str(provider_cfg.get("device", "cpu")).strip() or "cpu",
        "normalize_embeddings": bool(provider_cfg.get("normalize_embeddings", True)),
        "local_files_only": bool(provider_cfg.get("local_files_only", False)),
    }


def _current_provider_settings(cfg: dict, provider: str) -> dict:
    """Return the effective provider settings for metadata/caching checks."""
    provider_name = _canonical_provider_name(provider)
    if provider_name == "tfidf_svd":
        return _tfidf_provider_settings(cfg)
    if provider_name == "sentence_transformers":
        return _sentence_transformers_provider_settings(cfg)
    if provider_name == "openai_compatible":
        return _openai_provider_settings(cfg)
    return {}


def _build_tfidf_svd_embeddings(catalog_df: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, dict]:
    """
    Build a local, deterministic embedding matrix from catalog text:
    TF-IDF -> (optional) TruncatedSVD -> row-normalize.
    """
    provider_settings = _tfidf_provider_settings(cfg)
    min_df = int(provider_settings["min_df"])
    max_features = int(provider_settings["max_features"])
    ngram_max = int(provider_settings["ngram_max"])
    requested_dim = int(provider_settings["n_components"])
    power_iteration_normalizer = str(provider_settings["power_iteration_normalizer"])

    texts = _safe_embedding_texts(catalog_df)
    vectorizer = TfidfVectorizer(min_df=min_df, max_features=max_features, ngram_range=(1, max(1, ngram_max)))
    try:
        tfidf = vectorizer.fit_transform(texts)
    except ValueError:
        vectorizer = TfidfVectorizer(min_df=1, max_features=max_features, ngram_range=(1, max(1, ngram_max)))
        tfidf = vectorizer.fit_transform(texts)

    tfidf_feature_count = int(tfidf.shape[1])
    max_svd_dim = max(1, min(tfidf.shape[0] - 1, tfidf_feature_count - 1))

    if max_svd_dim >= 2:
        svd_dim = min(requested_dim, max_svd_dim)
        svd = TruncatedSVD(
            n_components=svd_dim,
            random_state=42,
            power_iteration_normalizer=power_iteration_normalizer,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"sklearn\.utils\.extmath")
            matrix = svd.fit_transform(tfidf)
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        model_name = "tfidf_svd"
        extra = {
            "requested_dimension": requested_dim,
            "tfidf_features": tfidf_feature_count,
            "svd_components": int(svd_dim),
            "explained_variance_ratio_sum": float(np.sum(svd.explained_variance_ratio_)),
            "provider_settings": provider_settings,
        }
    else:
        matrix = tfidf.toarray().astype(np.float32, copy=False)
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
        model_name = "tfidf"
        extra = {
            "requested_dimension": requested_dim,
            "tfidf_features": tfidf_feature_count,
            "svd_components": None,
            "explained_variance_ratio_sum": None,
            "provider_settings": provider_settings,
        }

    return _normalize_rows(matrix), {
        "provider": "tfidf_svd",
        "model_name": model_name,
        **extra,
    }


def _resolve_api_key(provider_settings: dict, provider_cfg: dict) -> str:
    """Resolve API key from inline config or from the configured environment variable."""
    inline_key = str(provider_cfg.get("api_key", "")).strip()
    if inline_key:
        return inline_key

    api_key_env = str(provider_settings.get("api_key_env", "OPENAI_API_KEY")).strip() or "OPENAI_API_KEY"
    api_key = os.getenv(api_key_env, "").strip()
    if api_key:
        return api_key

    raise ValueError(
        f"Embedding provider 'openai_compatible' requires an API key. "
        f"Set `{api_key_env}` or configure `embeddings.providers.openai_compatible.api_key`."
    )


def _parse_api_error(body: bytes) -> str:
    """Best-effort extraction of a readable error message from an API response body."""
    if not body:
        return "empty response body"
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body.decode("utf-8", errors="replace").strip()

    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            message = err.get("message")
            if message:
                return str(message)
        message = payload.get("message")
        if message:
            return str(message)
    return json.dumps(payload, ensure_ascii=False)


def _parse_retry_after_seconds(body: bytes) -> float | None:
    """Extract provider-suggested retry delay in seconds from an API error payload if available."""
    message = _parse_api_error(body)
    match = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", message, flags=re.IGNORECASE)
    if not match:
        return None
    try:
        return max(0.0, float(match.group(1)))
    except (TypeError, ValueError):
        return None


def _partial_embedding_paths(artifacts_path: Path) -> tuple[Path, Path]:
    """Return the partial matrix + metadata paths used for resumable API embedding builds."""
    return (
        artifacts_path / PARTIAL_EMBEDDING_MATRIX_FILENAME,
        artifacts_path / PARTIAL_EMBEDDING_META_FILENAME,
    )


def _clear_partial_embedding_checkpoint(artifacts_path: Path) -> None:
    """Remove any partial embedding checkpoint files for a fresh rebuild or after successful finalize."""
    matrix_path, meta_path = _partial_embedding_paths(artifacts_path)
    for path in (matrix_path, meta_path):
        try:
            if path.exists():
                path.unlink()
        except FileNotFoundError:
            continue


def _partial_checkpoint_payload(
    *,
    catalog_df: pd.DataFrame,
    provider_settings: dict,
    model_name: str,
    completed_rows: int,
    embedding_dimension: int | None,
) -> dict:
    """Build the metadata payload persisted alongside partial API embedding batches."""
    ordered_item_ids = catalog_df["item_id"].astype("int64").tolist()
    return {
        "provider": "openai_compatible",
        "model_name": model_name,
        "provider_settings": provider_settings,
        "catalog_signature": _catalog_signature(catalog_df),
        "source_text_recipe": list(EMBEDDING_TEXT_RECIPE),
        "item_ids": ordered_item_ids,
        "item_count": int(len(ordered_item_ids)),
        "completed_rows": int(completed_rows),
        "embedding_dimension": int(embedding_dimension) if embedding_dimension is not None else None,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def _load_partial_embedding_checkpoint(
    artifacts_path: Path,
    catalog_df: pd.DataFrame,
    provider_settings: dict,
    model_name: str,
) -> dict | None:
    """Load resumable API embedding progress if it matches the current catalog and provider settings."""
    matrix_path, meta_path = _partial_embedding_paths(artifacts_path)
    if not matrix_path.exists() or not meta_path.exists():
        return None

    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    current_item_ids = catalog_df["item_id"].astype("int64").tolist()
    if payload.get("provider") != "openai_compatible":
        return None
    if payload.get("model_name") != model_name:
        return None
    if payload.get("provider_settings") != provider_settings:
        return None
    if payload.get("catalog_signature") != _catalog_signature(catalog_df):
        return None
    if payload.get("source_text_recipe") != list(EMBEDDING_TEXT_RECIPE):
        return None
    if payload.get("item_ids") != current_item_ids:
        return None

    item_count = int(payload.get("item_count", 0))
    completed_rows = int(payload.get("completed_rows", 0))
    embedding_dimension = payload.get("embedding_dimension")
    if item_count != len(current_item_ids):
        return None
    if completed_rows < 0 or completed_rows > item_count:
        return None
    if completed_rows > 0 and (embedding_dimension is None or int(embedding_dimension) <= 0):
        return None

    if embedding_dimension is not None:
        try:
            matrix = np.load(matrix_path, mmap_mode="r")
        except Exception:
            return None
        expected_shape = (item_count, int(embedding_dimension))
        if tuple(matrix.shape) != expected_shape:
            return None

    return payload


def _write_partial_embedding_checkpoint(
    artifacts_path: Path,
    payload: dict,
) -> None:
    """Persist partial embedding progress metadata atomically enough for local resumable runs."""
    _, meta_path = _partial_embedding_paths(artifacts_path)
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _post_json_with_retries(
    endpoint_url: str,
    payload: dict,
    headers: dict[str, str],
    timeout_seconds: float,
    max_retries: int,
    retry_backoff_seconds: float,
) -> dict:
    """
    POST JSON with basic exponential backoff for common transient failure codes.

    Implemented with stdlib `urllib` to avoid extra HTTP dependencies.
    """
    retriable_codes = {429, 500, 502, 503, 504}

    for attempt in range(max_retries + 1):
        req = request.Request(
            endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=timeout_seconds) as response:
                body = response.read()
        except error.HTTPError as exc:
            body = exc.read()
            if exc.code in retriable_codes and attempt < max_retries:
                sleep_seconds = retry_backoff_seconds * (2**attempt)
                retry_after_seconds = _parse_retry_after_seconds(body)
                if retry_after_seconds is not None:
                    sleep_seconds = max(sleep_seconds, retry_after_seconds)
                time.sleep(sleep_seconds)
                continue
            raise RuntimeError(f"Embedding API request failed with HTTP {exc.code}: {_parse_api_error(body)}") from exc
        except error.URLError as exc:
            if attempt < max_retries:
                time.sleep(retry_backoff_seconds * (2**attempt))
                continue
            raise RuntimeError(f"Embedding API request failed: {exc.reason}") from exc

        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Embedding API returned a non-JSON response") from exc

    raise RuntimeError("Embedding API request failed after all retries")


def _build_sentence_transformers_embeddings(catalog_df: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, dict]:
    """
    Build local dense embeddings via SentenceTransformers.

    We encode catalog text as documents (`passage:` prefix) so models like multilingual-e5
    receive their expected document-style input even though user vectors are later aggregated
    directly from item vectors.
    """
    if SentenceTransformer is None:
        raise RuntimeError(
            "embeddings.provider=sentence_transformers requires the 'sentence-transformers' package. "
            "Install the updated requirements and rerun the pipeline."
        )

    provider_settings = _sentence_transformers_provider_settings(cfg)
    model_name = str(provider_settings["model"])
    batch_size = int(provider_settings["batch_size"])
    device = str(provider_settings["device"])
    normalize_embeddings = bool(provider_settings["normalize_embeddings"])
    local_files_only = bool(provider_settings["local_files_only"])

    model = SentenceTransformer(
        model_name,
        device=device,
        local_files_only=local_files_only,
    )

    texts = [f"passage: {text}" for text in _safe_embedding_texts(catalog_df)]
    matrix = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
        show_progress_bar=False,
    )
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise RuntimeError(
            "SentenceTransformers returned a malformed embedding matrix "
            f"(received {matrix.shape}, expected ({len(texts)}, dim))."
        )

    return _normalize_rows(matrix), {
        "provider": "sentence_transformers",
        "model_name": model_name,
        "provider_settings": provider_settings,
    }


def _build_openai_compatible_embeddings(catalog_df: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, dict]:
    """
    Build embeddings via an OpenAI-compatible `/v1/embeddings` endpoint.

    The response is expected to contain `data=[{index, embedding}, ...]`.
    """
    raise RuntimeError("Internal error: use _build_openai_compatible_embeddings_with_artifacts")


def _build_openai_compatible_embeddings_with_artifacts(
    catalog_df: pd.DataFrame,
    cfg: dict,
    artifacts_path: Path,
) -> tuple[np.ndarray, dict]:
    """
    Build embeddings via an OpenAI-compatible `/v1/embeddings` endpoint.

    Progress is checkpointed batch-by-batch under `artifacts_path` so failed runs can resume later.
    The response is expected to contain `data=[{index, embedding}, ...]`.
    """
    provider_cfg = cfg.get("embeddings", {}).get("providers", {}).get("openai_compatible", {})
    provider_settings = _openai_provider_settings(cfg)
    api_key = _resolve_api_key(provider_settings, provider_cfg)

    endpoint_url = str(provider_settings["endpoint_url"])
    model_name = str(provider_settings["model"])
    dimensions = provider_settings["dimensions"]
    batch_size = int(provider_settings["batch_size"])
    timeout_seconds = float(provider_settings["timeout_seconds"])
    max_retries = int(provider_settings["max_retries"])
    retry_backoff_seconds = float(provider_settings["retry_backoff_seconds"])

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    texts = _safe_embedding_texts(catalog_df)
    matrix_path, _ = _partial_embedding_paths(artifacts_path)
    checkpoint = _load_partial_embedding_checkpoint(
        artifacts_path=artifacts_path,
        catalog_df=catalog_df,
        provider_settings=provider_settings,
        model_name=model_name,
    )
    completed_rows = int(checkpoint.get("completed_rows", 0)) if checkpoint else 0
    embedding_dimension = int(checkpoint["embedding_dimension"]) if checkpoint and checkpoint.get("embedding_dimension") else None
    matrix_mmap: np.memmap | None = None
    if completed_rows > 0 and embedding_dimension is not None:
        matrix_mmap = np.lib.format.open_memmap(
            matrix_path,
            mode="r+",
            dtype=np.float32,
            shape=(len(texts), embedding_dimension),
        )

    for start in range(completed_rows, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        payload = {
            "input": batch,
            "model": model_name,
            "encoding_format": "float",
        }
        if dimensions is not None:
            payload["dimensions"] = int(dimensions)

        response_payload = _post_json_with_retries(
            endpoint_url=endpoint_url,
            payload=payload,
            headers=headers,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
        )

        data = response_payload.get("data", [])
        if not isinstance(data, list) or len(data) != len(batch):
            raise RuntimeError(
                "Embedding API returned an unexpected number of embeddings "
                f"(expected {len(batch)}, got {len(data) if isinstance(data, list) else 'non-list'})."
            )

        ordered = sorted(
            enumerate(data),
            key=lambda pair: int(pair[1].get("index", pair[0])) if isinstance(pair[1], dict) else pair[0],
        )
        batch_rows: list[list[float]] = []
        for _, row in ordered:
            if not isinstance(row, dict) or "embedding" not in row:
                raise RuntimeError("Embedding API response is missing an `embedding` field")
            batch_rows.append(row["embedding"])

        batch_matrix = np.asarray(batch_rows, dtype=np.float32)
        if batch_matrix.ndim != 2 or batch_matrix.shape[0] != len(batch):
            raise RuntimeError(
                "Embedding API returned a malformed batch shape "
                f"(received {batch_matrix.shape}, expected ({len(batch)}, dim))."
            )

        if matrix_mmap is None:
            embedding_dimension = int(batch_matrix.shape[1])
            matrix_mmap = np.lib.format.open_memmap(
                matrix_path,
                mode="w+",
                dtype=np.float32,
                shape=(len(texts), embedding_dimension),
            )
        elif int(batch_matrix.shape[1]) != int(matrix_mmap.shape[1]):
            raise RuntimeError(
                "Embedding API returned inconsistent vector dimensions across batches "
                f"({batch_matrix.shape[1]} vs {matrix_mmap.shape[1]})."
            )

        end = start + len(batch)
        matrix_mmap[start:end] = batch_matrix
        matrix_mmap.flush()
        _write_partial_embedding_checkpoint(
            artifacts_path=artifacts_path,
            payload=_partial_checkpoint_payload(
                catalog_df=catalog_df,
                provider_settings=provider_settings,
                model_name=model_name,
                completed_rows=end,
                embedding_dimension=int(matrix_mmap.shape[1]),
            ),
        )

    if matrix_mmap is None:
        raise RuntimeError("Embedding API did not return any embedding vectors")

    matrix = np.asarray(matrix_mmap, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise RuntimeError(
            "Embedding API returned vectors with an inconsistent shape "
            f"(received array shape {matrix.shape}, expected ({len(texts)}, dim))."
        )
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)

    return _normalize_rows(matrix), {
        "provider": "openai_compatible",
        "model_name": model_name,
        "requested_dimension": dimensions,
        "provider_settings": provider_settings,
        "api_batch_count": int((len(texts) + batch_size - 1) / batch_size),
    }


def _build_embeddings_for_provider(catalog_df: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, dict]:
    """Dispatch embedding building based on configured provider name."""
    raise RuntimeError("Internal error: use _build_embeddings_for_provider_with_artifacts")


def _build_embeddings_for_provider_with_artifacts(
    catalog_df: pd.DataFrame,
    cfg: dict,
    artifacts_path: Path,
) -> tuple[np.ndarray, dict]:
    """Dispatch embedding building based on configured provider name."""
    provider = _canonical_provider_name(cfg.get("embeddings", {}).get("provider", "tfidf_svd"))
    if provider == "tfidf_svd":
        return _build_tfidf_svd_embeddings(catalog_df, cfg)
    if provider == "sentence_transformers":
        return _build_sentence_transformers_embeddings(catalog_df, cfg)
    if provider == "openai_compatible":
        return _build_openai_compatible_embeddings_with_artifacts(catalog_df, cfg, artifacts_path)

    raise ValueError(
        f"Unsupported embedding provider '{provider}'. "
        "Current implementation supports 'tfidf_svd', 'sentence_transformers', and 'openai_compatible'."
    )


def _embedding_index_payload(catalog_df: pd.DataFrame, metadata: dict) -> dict:
    """Build the JSON index payload mapping embedding row indices to item_ids."""
    ordered = catalog_df[["item_id"]].drop_duplicates(subset=["item_id"]).reset_index(drop=True)
    return {
        "metadata": metadata,
        "items": [
            {"row_index": int(idx), "item_id": int(item_id)}
            for idx, item_id in enumerate(ordered["item_id"].astype("int64").tolist())
        ],
    }


def _load_item_embedding_store(artifacts_dir: Path) -> ItemEmbeddingStore | None:
    """Load `item_embeddings.npy` + `item_embedding_index.json` into an ItemEmbeddingStore."""
    embedding_path = artifacts_dir / "item_embeddings.npy"
    index_path = artifacts_dir / "item_embedding_index.json"
    if not embedding_path.exists() or not index_path.exists():
        return None

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    metadata = payload.get("metadata", {})
    item_ids = np.asarray([row["item_id"] for row in payload.get("items", [])], dtype=np.int64)
    embeddings = np.load(embedding_path)

    if embeddings.shape[0] != len(item_ids):
        raise ValueError("Embedding artifact row count does not match item index metadata")

    return ItemEmbeddingStore(item_ids=item_ids, embeddings=embeddings, metadata=metadata)


def ensure_item_embeddings(catalog_df: pd.DataFrame, artifacts_dir: str | Path, cfg: dict) -> ItemEmbeddingStore | None:
    """
    Build or reuse cached item embedding artifacts and return an ItemEmbeddingStore.

    Cache is considered valid only if all of these match:
    - provider name
    - catalog signature (item_id + embedding_text)
    - source text recipe (which fields produced embedding_text)
    - effective provider settings (e.g., TF-IDF params or API endpoint/model/dimensions)
    """
    emb_cfg = cfg.get("embeddings", {})
    if not bool(emb_cfg.get("enabled", False)):
        return None

    artifacts_path = Path(artifacts_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)

    provider = _canonical_provider_name(emb_cfg.get("provider", "tfidf_svd"))
    signature = _catalog_signature(catalog_df)
    current_recipe = list(EMBEDDING_TEXT_RECIPE)
    current_provider_settings = _current_provider_settings(cfg, provider)
    ordered_catalog = catalog_df.drop_duplicates(subset=["item_id"]).reset_index(drop=True)
    ordered_item_ids = ordered_catalog["item_id"].astype("int64").to_numpy()

    force_rebuild = bool(emb_cfg.get("force_rebuild", False))
    if force_rebuild:
        _clear_partial_embedding_checkpoint(artifacts_path)
    if not force_rebuild:
        existing = _load_item_embedding_store(artifacts_path)
        if existing is not None:
            meta = existing.metadata
            same_provider = _canonical_provider_name(meta.get("provider", "")) == provider
            same_signature = meta.get("catalog_signature") == signature
            same_recipe = meta.get("source_text_recipe") == current_recipe
            same_provider_settings = meta.get("provider_settings") == current_provider_settings
            same_item_order = np.array_equal(existing.item_ids, ordered_item_ids)
            if same_provider and same_signature and same_recipe and same_provider_settings and same_item_order:
                return existing

    embeddings, provider_meta = _build_embeddings_for_provider_with_artifacts(ordered_catalog, cfg, artifacts_path)

    metadata = {
        **provider_meta,
        "embedding_dimension": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "catalog_signature": signature,
        "item_count": int(len(ordered_catalog)),
        "source_text_recipe": current_recipe,
    }

    np.save(artifacts_path / "item_embeddings.npy", embeddings)
    payload = _embedding_index_payload(ordered_catalog, metadata)
    (artifacts_path / "item_embedding_index.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _clear_partial_embedding_checkpoint(artifacts_path)

    return ItemEmbeddingStore(
        item_ids=ordered_catalog["item_id"].astype("int64").to_numpy(),
        embeddings=embeddings,
        metadata=metadata,
    )


def _weighted_mean(embeddings: np.ndarray, weights: np.ndarray) -> np.ndarray | None:
    """Weighted mean of embedding rows with normalization; returns None if weights are empty."""
    if embeddings.size == 0 or len(weights) == 0:
        return None
    total_weight = float(np.sum(weights))
    if total_weight <= 0:
        return None
    vector = np.average(embeddings, axis=0, weights=weights)
    return _normalize_vector(vector)


def build_user_embedding_profile(
    user_events_df: pd.DataFrame,
    ref_date: pd.Timestamp,
    item_store: ItemEmbeddingStore | None,
    cfg: dict,
) -> UserEmbeddingProfile | None:
    """
    Build a user embedding profile from train-only interactions.

    - Filters events to `date < ref_date` to prevent label leakage.
    - Applies base weights (buy > view) and time decay (buys decay slower).
    - Returns overall + buy-only + view-only vectors, plus recent interaction item lists.
    """
    if item_store is None:
        return None

    events = user_events_df.copy()
    if events.empty:
        return UserEmbeddingProfile(None, None, None, [], [], [])

    events["date"] = pd.to_datetime(events["date"], errors="coerce")
    events = events.dropna(subset=["date", "item_id", "type"])
    events = events[events["date"] < pd.to_datetime(ref_date)].copy()
    events = events[events["type"].isin(["buy", "view"])].sort_values("date")
    if events.empty:
        return UserEmbeddingProfile(None, None, None, [], [], [])

    if "user_id" not in events.columns:
        events["user_id"] = "anonymous"

    buys = _dedupe_buy_same_day(events[events["type"] == "buy"].copy())
    views = events[events["type"] == "view"].copy()
    events = pd.concat([buys, views], ignore_index=True).sort_values("date")

    events["item_id"] = events["item_id"].astype("int64")
    events = events[events["item_id"].map(lambda item_id: int(item_id) in item_store.item_to_row)].copy()
    if events.empty:
        return UserEmbeddingProfile(None, None, None, [], [], [])

    emb_cfg = cfg.get("embeddings", {})
    buy_weight = float(emb_cfg.get("buy_base_weight", 1.0))
    view_weight = float(emb_cfg.get("view_base_weight", 0.35))
    buy_decay_days = max(float(emb_cfg.get("buy_decay_days", 45.0)), 1.0)
    view_decay_days = max(float(emb_cfg.get("view_decay_days", 21.0)), 1.0)
    recent_item_top_n = int(emb_cfg.get("recent_item_top_n", 10))

    events["days_ago"] = (pd.to_datetime(ref_date) - events["date"]).dt.days.clip(lower=0)
    row_ids = [item_store.item_to_row[int(item_id)] for item_id in events["item_id"].tolist()]
    event_embeddings = item_store.embeddings[row_ids]

    base_weights = np.where(events["type"].eq("buy").to_numpy(), buy_weight, view_weight).astype(np.float32)
    decay_denoms = np.where(events["type"].eq("buy").to_numpy(), buy_decay_days, view_decay_days).astype(np.float32)
    time_weights = np.exp(-(events["days_ago"].to_numpy(dtype=np.float32) / decay_denoms))
    weights = base_weights * time_weights

    overall_embedding = _weighted_mean(event_embeddings, weights)

    buy_mask = events["type"].eq("buy").to_numpy()
    view_mask = events["type"].eq("view").to_numpy()
    buy_embedding = _weighted_mean(event_embeddings[buy_mask], weights[buy_mask])
    view_embedding = _weighted_mean(event_embeddings[view_mask], weights[view_mask])

    recent = events.sort_values("date", ascending=False)
    recent_buy_item_ids = recent[recent["type"] == "buy"]["item_id"].drop_duplicates().head(recent_item_top_n).astype(int).tolist()
    recent_view_item_ids = recent[recent["type"] == "view"]["item_id"].drop_duplicates().head(recent_item_top_n).astype(int).tolist()
    recent_interaction_item_ids = recent["item_id"].drop_duplicates().head(recent_item_top_n).astype(int).tolist()

    return UserEmbeddingProfile(
        overall_embedding=overall_embedding,
        buy_embedding=buy_embedding,
        view_embedding=view_embedding,
        recent_buy_item_ids=recent_buy_item_ids,
        recent_view_item_ids=recent_view_item_ids,
        recent_interaction_item_ids=recent_interaction_item_ids,
    )


def candidate_embedding_features(
    candidate_item_ids: list[int],
    item_store: ItemEmbeddingStore | None,
    profile: UserEmbeddingProfile | None,
) -> pd.DataFrame:
    """
    Compute embedding similarity features for discovery candidates.

    Output columns are cosine-like similarities in [0,1]:
    - sims to overall/buy/view user vectors
    - max similarity to recent buys/views
    - mean similarity to recent interactions
    """
    if item_store is None or profile is None or not candidate_item_ids:
        return pd.DataFrame(
            {
                "item_id": candidate_item_ids,
                "sim_user_embedding": np.zeros(len(candidate_item_ids), dtype=np.float32),
                "sim_buy_embedding": np.zeros(len(candidate_item_ids), dtype=np.float32),
                "sim_view_embedding": np.zeros(len(candidate_item_ids), dtype=np.float32),
                "sim_recent_buys_max": np.zeros(len(candidate_item_ids), dtype=np.float32),
                "sim_recent_views_max": np.zeros(len(candidate_item_ids), dtype=np.float32),
                "sim_recent_interactions_mean": np.zeros(len(candidate_item_ids), dtype=np.float32),
            }
        )

    rows = [item_store.item_to_row.get(int(item_id), -1) for item_id in candidate_item_ids]
    present_mask = np.asarray([row >= 0 for row in rows], dtype=bool)
    matrix = np.zeros((len(candidate_item_ids), item_store.dim), dtype=np.float32)
    if present_mask.any():
        matrix[present_mask] = item_store.embeddings[np.asarray(rows, dtype=int)[present_mask]]

    def sim_to_vector(vector: np.ndarray | None) -> np.ndarray:
        if vector is None:
            return np.zeros(len(candidate_item_ids), dtype=np.float32)
        vector = _normalize_vector(vector)
        if vector is None:
            return np.zeros(len(candidate_item_ids), dtype=np.float32)
        sims = np.sum(matrix * vector, axis=1, dtype=np.float64)
        return _cosine_to_unit_interval(sims)

    def sim_to_recent(item_ids: list[int], reducer: str) -> np.ndarray:
        recent_matrix = item_store.get_matrix(item_ids)
        if recent_matrix.size == 0:
            return np.zeros(len(candidate_item_ids), dtype=np.float32)
        sims = np.einsum("ij,kj->ik", matrix, recent_matrix, dtype=np.float64)
        sims = _cosine_to_unit_interval(sims)
        if reducer == "max":
            return sims.max(axis=1)
        return sims.mean(axis=1)

    return pd.DataFrame(
        {
            "item_id": candidate_item_ids,
            "sim_user_embedding": sim_to_vector(profile.overall_embedding),
            "sim_buy_embedding": sim_to_vector(profile.buy_embedding),
            "sim_view_embedding": sim_to_vector(profile.view_embedding),
            "sim_recent_buys_max": sim_to_recent(profile.recent_buy_item_ids, reducer="max"),
            "sim_recent_views_max": sim_to_recent(profile.recent_view_item_ids, reducer="max"),
            "sim_recent_interactions_mean": sim_to_recent(profile.recent_interaction_item_ids, reducer="mean"),
        }
    )
