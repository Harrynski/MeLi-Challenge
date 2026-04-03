from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def _normalize_title(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _safe_nested_number(obj: dict, *keys: str, default: float = 0.0) -> float:
    cur = obj
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    try:
        return float(cur)
    except (TypeError, ValueError):
        return default


def _sum_monthly(stats_obj: dict, field: str) -> float:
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


def prepare_catalog_features(catalog_df: pd.DataFrame) -> pd.DataFrame:
    df = catalog_df.copy()

    if "title" not in df.columns:
        df["title"] = ""

    df["item_id"] = df["item_id"].astype("int64")
    df["category_id"] = df.get("category_id", pd.Series([np.nan] * len(df))).fillna(-1).astype("int64")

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
        "price_value",
        "total_views_6m",
        "total_buys_6m",
        "views_norm",
        "buys_norm",
        "quality_prior",
    ]
    return df[keep_cols].drop_duplicates(subset=["item_id"]).reset_index(drop=True)
