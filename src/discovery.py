from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _normalize_title(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _price_fit(price: float, median_price: float, iqr_price: float) -> float:
    denom = max(iqr_price, 0.25 * max(median_price, 1.0), 1e-6)
    return float(np.exp(-abs(price - median_price) / denom))


def _title_jaccard(a: str, b: str) -> float:
    sa = set(_normalize_title(a).split())
    sb = set(_normalize_title(b).split())
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb) / len(sa | sb))


def build_user_intent(user_train_df: pd.DataFrame, catalog_df: pd.DataFrame, ref_date: pd.Timestamp, cfg: dict) -> dict:
    train = user_train_df.copy()
    train["date"] = pd.to_datetime(train["date"], errors="coerce")
    train = train.dropna(subset=["date"]) 
    merged = train.merge(catalog_df[["item_id", "category_id", "title", "title_clean", "price_value"]], on="item_id", how="left")

    if merged.empty:
        return {
            "buy_cat_signal": {},
            "view_cat_signal": {},
            "top_categories": [],
            "bought_items": set(),
            "recent_view_items": set(),
            "recent_buy_items": set(),
            "recent_categories": set(),
            "median_price": float(catalog_df["price_value"].median()),
            "iqr_price": float((catalog_df["price_value"].quantile(0.75) - catalog_df["price_value"].quantile(0.25))),
            "profile_titles": [],
        }

    merged["days_ago"] = (pd.to_datetime(ref_date) - merged["date"]).dt.days.clip(lower=0)

    buys = merged[merged["type"] == "buy"].copy()
    views = merged[merged["type"] == "view"].copy()

    buys["w"] = np.exp(-buys["days_ago"] / 45.0) if not buys.empty else []
    views["w"] = np.exp(-views["days_ago"] / 21.0) if not views.empty else []

    buy_cat_signal = buys.groupby("category_id")["w"].sum().to_dict() if not buys.empty else {}
    view_cat_signal = views.groupby("category_id")["w"].sum().to_dict() if not views.empty else {}

    merged_cat = defaultdict(float)
    for c, v in buy_cat_signal.items():
        merged_cat[c] += 0.65 * float(v)
    for c, v in view_cat_signal.items():
        merged_cat[c] += 0.35 * float(v)

    top_categories = [int(k) for k, _ in sorted(merged_cat.items(), key=lambda kv: kv[1], reverse=True)[:8]]

    buy_prices = buys["price_value"].dropna() if not buys.empty else pd.Series(dtype=float)
    view_prices = views["price_value"].dropna() if not views.empty else pd.Series(dtype=float)

    if not buy_prices.empty:
        median_price = float(buy_prices.median())
        iqr_price = float(buy_prices.quantile(0.75) - buy_prices.quantile(0.25))
    elif not view_prices.empty:
        median_price = float(view_prices.median())
        iqr_price = float(view_prices.quantile(0.75) - view_prices.quantile(0.25))
    else:
        median_price = float(catalog_df["price_value"].median())
        iqr_price = float(catalog_df["price_value"].quantile(0.75) - catalog_df["price_value"].quantile(0.25))

    recent_window_days = int(cfg.get("discovery", {}).get("recent_window_days", 14))
    recent = merged[merged["days_ago"] <= recent_window_days]
    recent_views = set(recent[recent["type"] == "view"]["item_id"].astype(int).tolist())
    recent_buys = set(recent[recent["type"] == "buy"]["item_id"].astype(int).tolist())
    recent_categories = set(recent["category_id"].dropna().astype(int).tolist())

    profile_events = merged.sort_values("date", ascending=False).head(int(cfg.get("discovery", {}).get("max_profile_events", 60)))
    profile_titles = profile_events["title_clean"].dropna().astype(str).tolist()

    return {
        "buy_cat_signal": {int(k): float(v) for k, v in buy_cat_signal.items()},
        "view_cat_signal": {int(k): float(v) for k, v in view_cat_signal.items()},
        "top_categories": top_categories,
        "bought_items": set(buys["item_id"].astype(int).tolist()),
        "recent_view_items": recent_views,
        "recent_buy_items": recent_buys,
        "recent_categories": recent_categories,
        "median_price": median_price,
        "iqr_price": iqr_price,
        "profile_titles": profile_titles,
    }


def retrieve_candidates(user_id: str, user_train_df: pd.DataFrame, catalog_df: pd.DataFrame, intent: dict, cfg: dict) -> pd.DataFrame:
    del user_id, user_train_df  # interface symmetry

    max_candidates = int(cfg.get("discovery", {}).get("max_candidates", 2000))
    per_cat_limit = int(cfg.get("discovery", {}).get("per_category_limit", 300))
    top_global = int(cfg.get("discovery", {}).get("global_quality_fallback", 700))

    top_categories = intent.get("top_categories", [])
    bought_items = intent.get("bought_items", set())

    candidates = []
    if top_categories:
        top_cat_df = catalog_df[catalog_df["category_id"].isin(top_categories)].copy()
        top_cat_df = top_cat_df.sort_values("quality_prior", ascending=False)
        for cat in top_categories:
            part = top_cat_df[top_cat_df["category_id"] == cat].head(per_cat_limit)
            candidates.append(part)

    candidates.append(catalog_df.sort_values("quality_prior", ascending=False).head(top_global))

    cands = pd.concat(candidates, ignore_index=True).drop_duplicates(subset=["item_id"])
    cands = cands[~cands["item_id"].isin(bought_items)]

    if cands.empty:
        return cands

    cands = cands.head(max_candidates).reset_index(drop=True)
    return cands


def score_discovery_candidates(
    candidates_df: pd.DataFrame,
    intent: dict,
    user_train_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:
    del user_train_df, catalog_df  # interface symmetry for future expansions

    if candidates_df.empty:
        return candidates_df.assign(B=[], C=[], P=[], Q=[], F=[], score=[])

    buy_cat_signal = intent.get("buy_cat_signal", {})
    view_cat_signal = intent.get("view_cat_signal", {})
    top_categories = set(intent.get("top_categories", []))
    median_price = float(intent.get("median_price", float(candidates_df["price_value"].median())))
    iqr_price = float(intent.get("iqr_price", 0.0))
    recent_view_items = intent.get("recent_view_items", set())
    recent_buy_items = intent.get("recent_buy_items", set())
    recent_categories = intent.get("recent_categories", set())
    profile_titles = intent.get("profile_titles", [])

    max_buy_cat = max([1e-6] + [float(v) for v in buy_cat_signal.values()])
    max_view_cat = max([1e-6] + [float(v) for v in view_cat_signal.values()])

    scored = candidates_df.copy()

    buy_component = scored["category_id"].map(lambda c: float(buy_cat_signal.get(int(c), 0.0)) / max_buy_cat)
    view_component = scored["category_id"].map(lambda c: float(view_cat_signal.get(int(c), 0.0)) / max_view_cat)
    scored["B"] = (0.65 * buy_component + 0.35 * view_component).clip(0.0, 1.0)

    category_match = scored["category_id"].map(lambda c: 1.0 if int(c) in top_categories else 0.0)

    if profile_titles:
        docs = [" ".join(profile_titles)] + scored["title_clean"].fillna("").astype(str).tolist()
        vectorizer = TfidfVectorizer(min_df=1, max_features=8000)
        tfidf = vectorizer.fit_transform(docs)
        q = tfidf[0:1]
        sims = cosine_similarity(q, tfidf[1:]).ravel()
        title_sim = pd.Series(sims).clip(0.0, 1.0)
    else:
        title_sim = pd.Series(np.zeros(len(scored)))

    scored["C"] = (0.7 * title_sim.values + 0.3 * category_match.values).clip(0.0, 1.0)

    scored["P"] = scored["price_value"].map(lambda p: _price_fit(float(p), median_price, iqr_price)).clip(0.0, 1.0)
    scored["Q"] = scored["quality_prior"].astype(float).clip(0.0, 1.0)

    def freshness(row: pd.Series) -> float:
        item_id = int(row["item_id"])
        cat = int(row["category_id"])
        if item_id in recent_buy_items:
            return 0.0
        if item_id in recent_view_items or cat in recent_categories:
            return 0.3
        return 1.0

    scored["F"] = scored.apply(freshness, axis=1).clip(0.0, 1.0)

    w = cfg.get("discovery", {})
    scored["score"] = (
        float(w.get("w_behavior", 0.40)) * scored["B"]
        + float(w.get("w_content", 0.25)) * scored["C"]
        + float(w.get("w_price", 0.15)) * scored["P"]
        + float(w.get("w_quality", 0.15)) * scored["Q"]
        + float(w.get("w_freshness", 0.05)) * scored["F"]
    )

    return scored.sort_values("score", ascending=False).reset_index(drop=True)


def mmr_rerank_topk(scored_df: pd.DataFrame, catalog_df: pd.DataFrame, k: int, cfg: dict) -> pd.DataFrame:
    del catalog_df  # already included in scored_df fields

    if scored_df.empty:
        return scored_df.head(0)

    lamb = float(cfg.get("discovery", {}).get("mmr_lambda", 0.75))
    max_same_cat = int(cfg.get("discovery", {}).get("max_same_category_in_4", 2))
    dup_thresh = float(cfg.get("discovery", {}).get("near_duplicate_title_threshold", 0.9))

    pool = scored_df.copy().reset_index(drop=True)
    selected_idx: list[int] = []
    cat_counter: Counter = Counter()

    def sim(i: int, j: int) -> float:
        ri = pool.iloc[i]
        rj = pool.iloc[j]
        title_sim = _title_jaccard(str(ri["title"]), str(rj["title"]))
        cat_sim = 1.0 if int(ri["category_id"]) == int(rj["category_id"]) else 0.0
        return 0.7 * title_sim + 0.3 * cat_sim

    while len(selected_idx) < k:
        best_idx = None
        best_val = -1e9

        for i in range(len(pool)):
            if i in selected_idx:
                continue

            row = pool.iloc[i]
            cat = int(row["category_id"])
            if cat_counter[cat] >= max_same_cat:
                continue

            # Hard near-duplicate filter.
            is_dup = False
            for j in selected_idx:
                if _title_jaccard(str(row["title"]), str(pool.iloc[j]["title"])) > dup_thresh:
                    is_dup = True
                    break
            if is_dup:
                continue

            max_sim = max([sim(i, j) for j in selected_idx], default=0.0)
            mmr_val = lamb * float(row["score"]) - (1.0 - lamb) * max_sim
            if mmr_val > best_val:
                best_val = mmr_val
                best_idx = i

        if best_idx is None:
            break

        selected_idx.append(best_idx)
        cat_counter[int(pool.iloc[best_idx]["category_id"])] += 1

    result = pool.iloc[selected_idx].copy() if selected_idx else pool.head(0).copy()
    result["rank"] = np.arange(1, len(result) + 1)
    return result.reset_index(drop=True)
