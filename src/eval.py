from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pandas as pd


def _normalize_title_tokens(title: str) -> set[str]:
    txt = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in str(title))
    return set(txt.split())


def _item_similarity(item_a: dict, item_b: dict) -> float:
    ta = _normalize_title_tokens(item_a.get("title", ""))
    tb = _normalize_title_tokens(item_b.get("title", ""))

    if not ta and not tb:
        title_sim = 1.0
    elif not ta or not tb:
        title_sim = 0.0
    else:
        title_sim = len(ta & tb) / max(1, len(ta | tb))

    cat_sim = 1.0 if int(item_a.get("category_id", -1)) == int(item_b.get("category_id", -2)) else 0.0
    return 0.7 * float(title_sim) + 0.3 * float(cat_sim)


def split_train_eval(events_df: pd.DataFrame, cutoff: str, eval_end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev = events_df.copy()
    ev["date"] = pd.to_datetime(ev["date"], errors="coerce")
    ev = ev.dropna(subset=["date"]).sort_values("date")

    cutoff_ts = pd.to_datetime(cutoff)
    eval_end_ts = pd.to_datetime(eval_end)

    train = ev[ev["date"] < cutoff_ts].copy().reset_index(drop=True)
    eval_df = ev[(ev["date"] >= cutoff_ts) & (ev["date"] <= eval_end_ts)].copy().reset_index(drop=True)
    return train, eval_df


def eval_slot1(pred_item_id: int | None, eval_df: pd.DataFrame) -> dict:
    future_buys = set(eval_df.loc[eval_df["type"] == "buy", "item_id"].astype(int).tolist())
    hit = int(pred_item_id is not None and int(pred_item_id) in future_buys)
    return {
        "slot1_hit@1": hit,
        "slot1_future_buy_count": len(future_buys),
    }


def _dcg(pred_item_ids: list[int], view_set: set[int], buy_set: set[int], buy_gain: float = 3.0, view_gain: float = 1.0) -> float:
    score = 0.0
    for rank, item_id in enumerate(pred_item_ids, start=1):
        gain = 0.0
        if item_id in buy_set:
            gain = buy_gain
        elif item_id in view_set:
            gain = view_gain
        if gain > 0:
            score += gain / math.log2(rank + 1)
    return score


def eval_slots_2_5(pred_item_ids: list[int], eval_df: pd.DataFrame, cfg: dict) -> dict:
    view_set = set(eval_df.loc[eval_df["type"] == "view", "item_id"].astype(int).tolist())
    buy_set = set(eval_df.loc[eval_df["type"] == "buy", "item_id"].astype(int).tolist())
    relevant = view_set | buy_set

    hit4 = int(any(item in relevant for item in pred_item_ids))
    recall4 = float(len(set(pred_item_ids) & relevant) / max(1, len(relevant)))

    buy_gain = float(cfg.get("evaluation", {}).get("buy_gain", 3.0))
    view_gain = float(cfg.get("evaluation", {}).get("view_gain", 1.0))
    dcg = _dcg(pred_item_ids, view_set, buy_set, buy_gain=buy_gain, view_gain=view_gain)

    ideal_items = sorted(
        list(relevant),
        key=lambda x: (x in buy_set, x in view_set),
        reverse=True,
    )[: len(pred_item_ids)]
    idcg = _dcg(ideal_items, view_set, buy_set, buy_gain=buy_gain, view_gain=view_gain)
    ndcg4 = float(dcg / idcg) if idcg > 0 else 0.0

    # Intra-list diversity from provided metadata lookup.
    lookup = cfg.get("evaluation", {}).get("item_lookup", {})
    selected_meta = [lookup.get(int(item_id)) for item_id in pred_item_ids if int(item_id) in lookup]

    if len(selected_meta) >= 2:
        sims = [_item_similarity(a, b) for a, b in combinations(selected_meta, 2)]
        ild4 = float(np.mean([1.0 - s for s in sims])) if sims else 0.0
    else:
        ild4 = 0.0

    return {
        "hit@4": hit4,
        "recall@4": recall4,
        "ndcg@4": ndcg4,
        "ild@4": ild4,
        "future_relevant_count": len(relevant),
    }


def aggregate_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"per_user": [], "macro": {}}

    df = pd.DataFrame(rows)
    numeric_cols = [
        c
        for c in df.columns
        if c != "user_id" and pd.api.types.is_numeric_dtype(df[c])
    ]

    macro = {c: float(df[c].mean()) for c in numeric_cols}
    return {
        "per_user": rows,
        "macro": macro,
    }
