from __future__ import annotations

"""
Slots 2-5 = discovery recommendation logic.

This module follows a production-style retrieval + ranking + diversification pattern:
1) Build a lightweight "user intent" summary from train-period events.
2) Retrieve a candidate pool (category/quality heuristics + optional semantic expansion).
3) Score candidates with 5 components:
   - B: behavior/category affinity
   - C: content relevance (lexical TF-IDF + optional semantic embedding signals)
   - P: price fit
   - Q: quality prior
   - F: freshness / avoid recent repeats
4) Diversify the top-k with a greedy MMR reranker and near-duplicate filtering.
"""

import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.embeddings import ItemEmbeddingStore, UserEmbeddingProfile, candidate_embedding_features
from src.discovery_weights import (
    DiscoveryWeightProfile,
    SEMANTIC_FEATURE_WEIGHT_KEYS,
    legacy_runtime_discovery_weight_profile,
)


def _normalize_title(text: str) -> str:
    """Lowercase + strip punctuation + collapse whitespace (for lexical similarity)."""
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _price_fit(price: float, median_price: float, iqr_price: float) -> float:
    """Soft score in [0,1] that decays as price deviates from user's typical spend."""
    denom = max(iqr_price, 0.25 * max(median_price, 1.0), 1e-6)
    return float(np.exp(-abs(price - median_price) / denom))


def _title_jaccard(a: str, b: str) -> float:
    """Token-set Jaccard similarity for quick near-duplicate detection."""
    sa = set(_normalize_title(a).split())
    sb = set(_normalize_title(b).split())
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb) / len(sa | sb))


def build_user_intent(user_train_df: pd.DataFrame, catalog_df: pd.DataFrame, ref_date: pd.Timestamp, cfg: dict) -> dict:
    """
    Summarize a user's recent interests from train-period events.

    Outputs:
    - decayed category signals from buys/views, and top categories
    - sets of recent items/categories (for freshness filtering)
    - robust estimate of typical price (median + IQR)
    - a short list of recent `title_clean` strings for lexical profile matching
    """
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


def retrieve_candidates(
    user_id: str,
    user_train_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    intent: dict,
    cfg: dict,
    item_store: ItemEmbeddingStore | None = None,
    embedding_profile: UserEmbeddingProfile | None = None,
) -> pd.DataFrame:
    """
    Candidate retrieval for discovery slots (2-5).

    Retrieval sources:
    - heuristic: top `quality_prior` within the user's top intent categories + global fallback
    - semantic (optional): nearest neighbors from an embedding store using a user seed vector
    """
    del user_id, user_train_df  # interface symmetry

    max_candidates = int(cfg.get("discovery", {}).get("max_candidates", 2000))
    per_cat_limit = int(cfg.get("discovery", {}).get("per_category_limit", 300))
    top_global = int(cfg.get("discovery", {}).get("global_quality_fallback", 700))
    semantic_top_k = int(cfg.get("embeddings", {}).get("semantic_top_k", 250))

    top_categories = intent.get("top_categories", [])
    bought_items = intent.get("bought_items", set())

    candidates = []
    if top_categories:
        top_cat_df = catalog_df[catalog_df["category_id"].isin(top_categories)].copy()
        top_cat_df = top_cat_df.sort_values("quality_prior", ascending=False)
        for cat in top_categories:
            part = top_cat_df[top_cat_df["category_id"] == cat].head(per_cat_limit)
            if not part.empty:
                part = part.assign(
                    heuristic_candidate=1,
                    semantic_candidate=0,
                    semantic_similarity=0.0,
                )
            candidates.append(part)

    global_fallback = catalog_df.sort_values("quality_prior", ascending=False).head(top_global)
    if not global_fallback.empty:
        global_fallback = global_fallback.assign(
            heuristic_candidate=1,
            semantic_candidate=0,
            semantic_similarity=0.0,
        )
    candidates.append(global_fallback)

    heuristic_cands = pd.concat(candidates, ignore_index=True).drop_duplicates(subset=["item_id"]).reset_index(drop=True)

    semantic_cands = pd.DataFrame(columns=list(catalog_df.columns) + ["heuristic_candidate", "semantic_candidate", "semantic_similarity"])
    if item_store is not None and embedding_profile is not None and semantic_top_k > 0:
        seed_vector = (
            embedding_profile.buy_embedding
            if embedding_profile.buy_embedding is not None
            else embedding_profile.overall_embedding
        )
        top_semantic = item_store.topk(seed_vector, top_k=semantic_top_k, exclude_ids=bought_items)
        if not top_semantic.empty:
            semantic_cands = catalog_df.merge(top_semantic, on="item_id", how="inner")
            semantic_cands["heuristic_candidate"] = 0
            semantic_cands["semantic_candidate"] = 1

    candidate_frames = [heuristic_cands]
    if not semantic_cands.empty:
        candidate_frames.append(semantic_cands)
    cands = pd.concat(candidate_frames, ignore_index=True, sort=False)
    if cands.empty:
        return cands

    cands["heuristic_candidate"] = pd.to_numeric(cands["heuristic_candidate"], errors="coerce").fillna(0).astype(int)
    cands["semantic_candidate"] = pd.to_numeric(cands["semantic_candidate"], errors="coerce").fillna(0).astype(int)
    cands["semantic_similarity"] = pd.to_numeric(cands["semantic_similarity"], errors="coerce").fillna(0.0).astype(float)

    cands = (
        cands.sort_values(
            ["heuristic_candidate", "semantic_candidate", "semantic_similarity", "quality_prior"],
            ascending=[False, False, False, False],
        )
        .groupby("item_id", as_index=False)
        .agg(
            {
                **{col: "first" for col in catalog_df.columns if col != "item_id"},
                "heuristic_candidate": "max",
                "semantic_candidate": "max",
                "semantic_similarity": "max",
            }
        )
    )
    cands = cands[~cands["item_id"].isin(bought_items)]

    if cands.empty:
        return cands

    cands = cands.sort_values(
        ["heuristic_candidate", "semantic_candidate", "semantic_similarity", "quality_prior", "item_id"],
        ascending=[False, False, False, False, True],
        kind="mergesort",
    )

    if max_candidates > 0:
        cands = cands.head(max_candidates)

    return cands.reset_index(drop=True)


def score_discovery_candidates(
    candidates_df: pd.DataFrame,
    intent: dict,
    user_train_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    cfg: dict,
    item_store: ItemEmbeddingStore | None = None,
    embedding_profile: UserEmbeddingProfile | None = None,
    weight_profile: DiscoveryWeightProfile | None = None,
) -> pd.DataFrame:
    """
    Compute discovery component scores and a weighted final score.

    Components (all clipped to [0,1]):
    - B: behavior/category affinity (decayed category signals)
    - C: content relevance (lexical TF-IDF profile + semantic embedding similarities)
    - P: price fit
    - Q: quality prior
    - F: freshness (downweight recently seen/bought items/categories)
    """
    del user_train_df, catalog_df  # interface symmetry for future expansions
    active_profile = weight_profile or legacy_runtime_discovery_weight_profile(cfg)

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

    # B: behavior signal from category-level decayed buy/view weights.
    buy_component = scored["category_id"].map(lambda c: float(buy_cat_signal.get(int(c), 0.0)) / max_buy_cat)
    view_component = scored["category_id"].map(lambda c: float(view_cat_signal.get(int(c), 0.0)) / max_view_cat)
    scored["B"] = (0.65 * buy_component + 0.35 * view_component).clip(0.0, 1.0)

    # C (lexical): match candidate titles against a TF-IDF profile built from recent interacted titles.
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

    lexical_content = (0.7 * title_sim.values + 0.3 * category_match.values).clip(0.0, 1.0)

    # C (semantic): compute similarity features from user/buy/view embeddings and recent interactions.
    emb_features = candidate_embedding_features(
        scored["item_id"].astype(int).tolist(),
        item_store=item_store,
        profile=embedding_profile,
    )
    if not emb_features.empty:
        scored = scored.merge(emb_features, on="item_id", how="left")
    else:
        for col in [
            "sim_user_embedding",
            "sim_buy_embedding",
            "sim_view_embedding",
            "sim_recent_buys_max",
            "sim_recent_views_max",
            "sim_recent_interactions_mean",
        ]:
            scored[col] = 0.0

    if "semantic_similarity" not in scored.columns:
        scored["semantic_similarity"] = 0.0
    semantic_signals = {
        "sim_user_embedding": scored["sim_user_embedding"].fillna(0.0),
        "sim_buy_embedding": scored["sim_buy_embedding"].fillna(0.0),
        "sim_view_embedding": scored["sim_view_embedding"].fillna(0.0),
        "sim_recent_buys_max": scored["sim_recent_buys_max"].fillna(0.0),
        "sim_recent_views_max": scored["sim_recent_views_max"].fillna(0.0),
        "sim_recent_interactions_mean": scored["sim_recent_interactions_mean"].fillna(0.0),
        "semantic_similarity": scored["semantic_similarity"].fillna(0.0),
    }
    semantic_content = np.zeros(len(scored), dtype=np.float64)
    for signal_name in SEMANTIC_FEATURE_WEIGHT_KEYS:
        signal_weight = float(active_profile.semantic_feature_weights.get(signal_name, 0.0))
        semantic_content += signal_weight * semantic_signals[signal_name].to_numpy(dtype=np.float64)
    scored["semantic_content"] = np.clip(semantic_content, 0.0, 1.0)

    # Blend lexical and semantic content. If semantic inputs are unavailable, blend weight becomes 0.
    semantic_enabled = (
        item_store is not None
        and embedding_profile is not None
        and (
            embedding_profile.overall_embedding is not None
            or embedding_profile.buy_embedding is not None
            or embedding_profile.view_embedding is not None
        )
    )
    semantic_blend = float(active_profile.content_blend_weight) if semantic_enabled else 0.0
    semantic_blend = min(max(semantic_blend, 0.0), 1.0)
    scored["C"] = ((1.0 - semantic_blend) * lexical_content + semantic_blend * scored["semantic_content"]).clip(0.0, 1.0)

    # P: price fit around the user's median (with IQR scale).
    scored["P"] = scored["price_value"].map(lambda p: _price_fit(float(p), median_price, iqr_price)).clip(0.0, 1.0)

    # Q: catalog quality prior (computed during catalog feature prep).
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

    # Final weighted score used for ranking before MMR reranking.
    component_weights = active_profile.component_weights
    scored["score"] = (
        float(component_weights["w_behavior"]) * scored["B"]
        + float(component_weights["w_content"]) * scored["C"]
        + float(component_weights["w_price"]) * scored["P"]
        + float(component_weights["w_quality"]) * scored["Q"]
        + float(component_weights["w_freshness"]) * scored["F"]
    )

    return scored.sort_values("score", ascending=False).reset_index(drop=True)


def mmr_rerank_topk(scored_df: pd.DataFrame, catalog_df: pd.DataFrame, k: int, cfg: dict) -> pd.DataFrame:
    """
    Greedy MMR reranker to diversify the top-k results.

    Objective (per step):
    - maximize: lambda * relevance(score) - (1 - lambda) * max_similarity_to_selected

    Safeguards:
    - cap same-category items in the final 4 discovery slots
    - hard-filter near-duplicate titles using Jaccard(token) threshold
    """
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
