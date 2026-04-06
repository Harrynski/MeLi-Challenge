from __future__ import annotations

"""
I/O and feature preparation utilities.

This module is the "data contract" for the rest of the pipeline:
- Loads raw catalog + user event files into DataFrames.
- Builds derived catalog features used by retrieval/ranking/evaluation:
  - normalized title (`title_clean`)
  - numeric price (`price_value`)
  - quality prior from 6-month views/buys (`quality_prior`)
  - embedding source text (`embedding_text`) used by `src/embeddings.py`
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


EMBEDDING_TEXT_RECIPE = [
    "title",
    "category_id",
    "condition",
    "listing_type",
    "shipping_type",
    "seller_info.seller_reputation",
    "status",
    "tags",
]


def _normalize_title(text: str) -> str:
    """Normalize a title for lexical features (lowercase, strip punctuation, collapse spaces)."""
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _safe_nested_number(obj: dict, *keys: str, default: float = 0.0) -> float:
    """Safely read a nested numeric field from a dict, returning `default` if missing/invalid."""
    cur = obj
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    try:
        return float(cur)
    except (TypeError, ValueError):
        return default


def _safe_nested_text(obj: dict, *keys: str, default: str = "") -> str:
    """Safely read a nested text field from a dict, returning `default` if missing/None."""
    cur = obj
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    if cur is None:
        return default
    return str(cur).strip()


def _sum_monthly(stats_obj: dict, field: str) -> float:
    """Sum a monthly stats dict like `stats[field] = {month: value, ...}` into a float."""
    values = (stats_obj or {}).get(field, {})
    if not isinstance(values, dict):
        return 0.0
    total = 0.0
    for value in values.values():
        try:
            total += float(value)
        except (TypeError, ValueError):
            continue
    return total


def load_catalog_ndjson(path: str) -> pd.DataFrame:
    """Load the catalog from newline-delimited JSON into a DataFrame."""
    records: list[dict] = []
    file_path = Path(path)

    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    if not records:
        raise ValueError(f"No catalog records found in {path}")

    df = pd.DataFrame(records)
    if "item_id" not in df.columns:
        raise ValueError("Catalog must include item_id")
    return df


def load_user_events(path: str, user_id: str) -> pd.DataFrame:
    """
    Load a user's activity JSON file into a normalized events DataFrame.

    Expected schema (per row): `{date, type, item_id}`.
    Adds `user_id` and normalizes `date`, `type`, and `item_id` dtypes.
    """
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as f:
        events = json.load(f)

    df = pd.DataFrame(events)
    if df.empty:
        df = pd.DataFrame(columns=["date", "type", "item_id"])

    required = {"date", "type", "item_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")

    df = df[["date", "type", "item_id"]].copy()
    df["user_id"] = user_id
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "item_id", "type"]).sort_values("date").reset_index(drop=True)
    df["item_id"] = df["item_id"].astype("int64")
    df["type"] = df["type"].astype(str).str.lower()
    return df


def build_catalog_embedding_text(record: dict) -> str:
    """
    Build the canonical text representation used for item embeddings.

    This uses a subset of stable catalog fields (title + structured metadata) and
    produces a multi-line text block. `src/embeddings.py` consumes `embedding_text`
    to build item vectors.
    """
    rec = record if isinstance(record, dict) else {}
    parts = []

    title = str(rec.get("title", "") or "").strip()
    category_id = rec.get("category_id")
    condition = str(rec.get("condition", "") or "").strip()
    listing_type = str(rec.get("listing_type", "") or "").strip()
    shipping_type = str(rec.get("shipping_type", "") or "").strip()
    status = str(rec.get("status", "") or "").strip()
    seller_reputation = _safe_nested_text(rec, "seller_info", "seller_reputation")

    tags = rec.get("tags", [])
    tags = tags if isinstance(tags, list) else []
    tag_text = " ".join(str(tag).strip() for tag in tags if str(tag).strip())

    if title:
        parts.append(f"title: {title}")
    if category_id is not None and str(category_id).strip():
        parts.append(f"category: {category_id}")
    if condition:
        parts.append(f"condition: {condition}")
    if listing_type:
        parts.append(f"listing_type: {listing_type}")
    if shipping_type:
        parts.append(f"shipping_type: {shipping_type}")
    if seller_reputation:
        parts.append(f"seller_reputation: {seller_reputation}")
    if status:
        parts.append(f"status: {status}")
    if tag_text:
        parts.append(f"tags: {tag_text}")

    return "\n".join(parts)


def prepare_catalog_features(catalog_df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare the catalog feature table used by retrieval, ranking, and evaluation.

    Adds:
    - `title_clean`: normalized title for lexical matching
    - `price_value`: numeric price (median-imputed)
    - `total_views_6m` / `total_buys_6m`: summed monthly stats
    - `quality_prior`: simple popularity proxy from normalized log views/buys
    - `embedding_text`: embedding source text for `src/embeddings.py`
    """
    df = catalog_df.copy()

    if "title" not in df.columns:
        df["title"] = ""

    df["item_id"] = df["item_id"].astype("int64")
    df["category_id"] = df.get("category_id", pd.Series([np.nan] * len(df))).fillna(-1).astype("int64")
    df["condition"] = df.get("condition", pd.Series([""] * len(df))).fillna("").astype(str)
    df["listing_type"] = df.get("listing_type", pd.Series([""] * len(df))).fillna("").astype(str)
    df["shipping_type"] = df.get("shipping_type", pd.Series([""] * len(df))).fillna("").astype(str)
    df["status"] = df.get("status", pd.Series([""] * len(df))).fillna("").astype(str)

    seller_reputation = []
    tag_text = []
    embedding_text = []
    for rec in catalog_df.to_dict(orient="records"):
        record = rec if isinstance(rec, dict) else {}
        reputation = _safe_nested_text(record, "seller_info", "seller_reputation")
        tags = record.get("tags", [])
        tags = tags if isinstance(tags, list) else []

        seller_reputation.append(reputation)
        tag_text.append(" ".join(str(tag).strip() for tag in tags if str(tag).strip()))
        embedding_text.append(build_catalog_embedding_text(record))

    df["seller_reputation"] = seller_reputation
    df["tag_text"] = tag_text
    df["embedding_text"] = embedding_text

    df["price_value"] = [
        _safe_nested_number(rec if isinstance(rec, dict) else {}, "price", default=np.nan)
        for rec in catalog_df.to_dict(orient="records")
    ]
    if df["price_value"].isna().all():
        df["price_value"] = 0.0
    else:
        df["price_value"] = df["price_value"].fillna(df["price_value"].median())

    total_views = []
    total_buys = []
    for rec in catalog_df.to_dict(orient="records"):
        stats_obj = rec.get("stats", {}) if isinstance(rec, dict) else {}
        total_views.append(_sum_monthly(stats_obj, "views"))
        total_buys.append(_sum_monthly(stats_obj, "buys"))

    df["total_views_6m"] = total_views
    df["total_buys_6m"] = total_buys

    log_views = np.log1p(df["total_views_6m"].astype(float))
    log_buys = np.log1p(df["total_buys_6m"].astype(float))

    v_min, v_max = float(log_views.min()), float(log_views.max())
    b_min, b_max = float(log_buys.min()), float(log_buys.max())

    if v_max > v_min:
        df["views_norm"] = (log_views - v_min) / (v_max - v_min)
    else:
        df["views_norm"] = 0.0

    if b_max > b_min:
        df["buys_norm"] = (log_buys - b_min) / (b_max - b_min)
    else:
        df["buys_norm"] = 0.0

    df["quality_prior"] = 0.6 * df["buys_norm"] + 0.4 * df["views_norm"]
    df["title_clean"] = df["title"].astype(str).map(_normalize_title)

    keep_cols = [
        "item_id",
        "title",
        "title_clean",
        "category_id",
        "condition",
        "listing_type",
        "shipping_type",
        "seller_reputation",
        "status",
        "tag_text",
        "embedding_text",
        "price_value",
        "total_views_6m",
        "total_buys_6m",
        "views_norm",
        "buys_norm",
        "quality_prior",
    ]
    return df[keep_cols].drop_duplicates(subset=["item_id"]).reset_index(drop=True)
