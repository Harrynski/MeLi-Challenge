from __future__ import annotations

"""
Slot 1 = repurchase candidate selection.

This module is a deterministic (non-ML) heuristic model:
- It only considers items the user has bought before (from train history).
- It estimates an expected repurchase cycle length `mu` (days) using a fallback chain:
    user-item -> user-category -> global-category -> global prior
- It scores candidates by "how due" they are relative to `mu` plus repeat-support,
  and returns a top item with a small explanation payload for artifacts.

Supervised variants (logistic/CatBoost) reuse the same candidate table and features,
but live in `src/slot1_logistic.py` and `src/slot1_catboost.py`.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Slot1Params:
    min_days_since_last_buy: int = 3
    min_prob_threshold: float = 0.55
    min_item_gaps: int = 2
    min_user_cat_gaps: int = 3
    min_global_cat_gaps: int = 10
    rel_item_den: float = 4.0
    rel_user_cat_den: float = 8.0
    rel_global_cat_den: float = 30.0
    min_cycle_days: float = 7.0
    max_cycle_days: float = 180.0


def _sigmoid(x: float) -> float:
    """Numerically simple sigmoid for converting a linear score to (0,1)."""
    return float(1.0 / (1.0 + np.exp(-x)))


def _dedupe_buy_same_day(df: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplicate same-day duplicate buys for a user-item pair.

    Same-day duplicates create 0-day gaps and can distort any cycle/interval estimate,
    so we keep at most one buy per (user_id, item_id, day).
    """
    buys = df[df["type"] == "buy"].copy()
    if buys.empty:
        return buys
    buys["date"] = pd.to_datetime(buys["date"], errors="coerce")
    buys = buys.dropna(subset=["date"]) 
    buys["day"] = buys["date"].dt.floor("D")
    return buys.drop_duplicates(subset=["user_id", "item_id", "day"]).drop(columns=["day"]).reset_index(drop=True)


def _positive_gaps_days(dates: pd.Series) -> list[int]:
    """Return strictly positive day gaps between unique buy-days."""
    uniq = pd.to_datetime(pd.Series(dates).dropna().sort_values()).dt.floor("D").drop_duplicates().tolist()
    if len(uniq) < 2:
        return []
    gaps = []
    for i in range(1, len(uniq)):
        gap = (uniq[i] - uniq[i - 1]).days
        if gap > 0:
            gaps.append(int(gap))
    return gaps


def build_slot1_stats(train_events_by_user: dict[str, pd.DataFrame], catalog_df: pd.DataFrame) -> dict:
    """
    Precompute repurchase gap statistics from train-period events.

    Produces:
    - item_stats[(user_id,item_id)]: median inter-buy gap + support + last buy
    - user_cat_stats[(user_id,category_id)]: median gap pooled within category
    - global_cat_stats[category_id]: median gap pooled across users
    - global_gap_median: global prior gap across all observed gaps
    """
    catalog_map = catalog_df[["item_id", "category_id"]].drop_duplicates(subset=["item_id"])

    all_buys = []
    for user_id, df in train_events_by_user.items():
        temp = df.copy()
        temp["user_id"] = user_id
        all_buys.append(_dedupe_buy_same_day(temp))

    buys = pd.concat(all_buys, ignore_index=True) if all_buys else pd.DataFrame(columns=["user_id", "item_id", "date", "type"])
    if buys.empty:
        return {
            "global_gap_median": 30.0,
            "item_stats": {},
            "user_cat_stats": {},
            "global_cat_stats": {},
            "item_to_category": dict(zip(catalog_map["item_id"], catalog_map["category_id"])),
        }

    buys = buys.merge(catalog_map, on="item_id", how="left")

    item_stats: dict[tuple[str, int], dict] = {}
    user_cat_stats: dict[tuple[str, int], dict] = {}
    global_cat_gaps: defaultdict[int, list[int]] = defaultdict(list)
    all_gaps: list[int] = []

    for (user_id, item_id), grp in buys.groupby(["user_id", "item_id"]):
        gaps = _positive_gaps_days(grp["date"])
        n_buy_days = int(pd.to_datetime(grp["date"]).dt.floor("D").nunique())
        item_stats[(user_id, int(item_id))] = {
            "gap_median": float(np.median(gaps)) if gaps else np.nan,
            "gap_support": int(len(gaps)),
            "buy_days": n_buy_days,
            "last_buy": pd.to_datetime(grp["date"]).max(),
        }
        all_gaps.extend(gaps)

    for (user_id, category_id), grp in buys.groupby(["user_id", "category_id"]):
        per_item_gaps = []
        for _, item_grp in grp.groupby("item_id"):
            per_item_gaps.extend(_positive_gaps_days(item_grp["date"]))
        user_cat_stats[(user_id, int(category_id))] = {
            "gap_median": float(np.median(per_item_gaps)) if per_item_gaps else np.nan,
            "gap_support": int(len(per_item_gaps)),
        }
        global_cat_gaps[int(category_id)].extend(per_item_gaps)

    global_cat_stats = {
        cat: {
            "gap_median": float(np.median(gaps)) if gaps else np.nan,
            "gap_support": int(len(gaps)),
        }
        for cat, gaps in global_cat_gaps.items()
    }

    return {
        "global_gap_median": float(np.median(all_gaps)) if all_gaps else 30.0,
        "item_stats": item_stats,
        "user_cat_stats": user_cat_stats,
        "global_cat_stats": global_cat_stats,
        "item_to_category": dict(zip(catalog_map["item_id"], catalog_map["category_id"])),
    }


def _estimate_mu(
    user_id: str,
    item_id: int,
    category_id: int,
    stats: dict,
    params: Slot1Params,
) -> float:
    """
    Estimate expected repurchase cycle length `mu` (days) with reliability-weighted fallbacks.

    We weight candidate medians by their support (number of positive gaps) and only
    use a level if it has enough data. A small global prior is always mixed in.
    """
    item_info = stats["item_stats"].get((user_id, item_id), {})
    user_cat_info = stats["user_cat_stats"].get((user_id, category_id), {})
    global_cat_info = stats["global_cat_stats"].get(category_id, {})

    item_med, item_sup = item_info.get("gap_median", np.nan), item_info.get("gap_support", 0)
    ucat_med, ucat_sup = user_cat_info.get("gap_median", np.nan), user_cat_info.get("gap_support", 0)
    gcat_med, gcat_sup = global_cat_info.get("gap_median", np.nan), global_cat_info.get("gap_support", 0)

    r_item = min(1.0, item_sup / params.rel_item_den) if item_sup >= params.min_item_gaps and np.isfinite(item_med) else 0.0
    r_ucat = min(1.0, ucat_sup / params.rel_user_cat_den) if ucat_sup >= params.min_user_cat_gaps and np.isfinite(ucat_med) else 0.0
    r_gcat = min(1.0, gcat_sup / params.rel_global_cat_den) if gcat_sup >= params.min_global_cat_gaps and np.isfinite(gcat_med) else 0.0

    g = float(stats.get("global_gap_median", 30.0))
    num = 0.0
    den = 0.0

    if r_item > 0:
        num += r_item * float(item_med)
        den += r_item
    if r_ucat > 0:
        num += 0.7 * r_ucat * float(ucat_med)
        den += 0.7 * r_ucat
    if r_gcat > 0:
        num += 0.5 * r_gcat * float(gcat_med)
        den += 0.5 * r_gcat

    num += 0.3 * g
    den += 0.3

    mu = num / max(den, 1e-9)
    return float(np.clip(mu, params.min_cycle_days, params.max_cycle_days))


def _cycle_fit(days_since_last_buy: int, mu_cycle_days: float) -> float:
    """
    Score how close the current timing is to the expected repurchase cycle.

    The previous implementation rewarded larger overdue ratios, which pushed
    very stale one-off items above items that were actually due. This version
    peaks near the expected cycle and decays as the gap grows in either
    direction.
    """
    mu = max(float(mu_cycle_days), 7.0)
    gap = abs(float(days_since_last_buy) - mu)
    return float(np.exp(-gap / mu))


def _support_strength(buy_days: int) -> float:
    """Monotone repeat-support signal in [0,1] from number of distinct buy-days."""
    return float(min(1.0, np.log1p(max(buy_days, 0)) / np.log(5.0)))


def score_slot1_candidates(
    user_id: str,
    user_train_df: pd.DataFrame,
    ref_date: pd.Timestamp,
    stats: dict,
    catalog_df: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:
    """
    Build a per-item candidate table from the user's buy history and score it.

    Output rows (one per previously bought item) include:
    - cycle estimate: `mu_cycle_days`
    - timing: `days_since_last_buy`, `timing_fit`, `overdue_ratio`
    - support: `buy_days`, `support_strength`
    - gap variability: `gap_mean_days`, `gap_std_days`, `gap_cv`, `last_gap_days`, `last_gap_over_mu`
    - final heuristic scores: `prob` and `due_freq_score`
    """
    params = Slot1Params(
        min_days_since_last_buy=int(cfg.get("slot1", {}).get("min_days_since_last_buy", 3)),
        min_prob_threshold=float(cfg.get("slot1", {}).get("min_prob_threshold", 0.55)),
    )

    train = user_train_df.copy()
    train["date"] = pd.to_datetime(train["date"], errors="coerce")
    train = train.dropna(subset=["date"])
    train = _dedupe_buy_same_day(train)

    buys = train[train["type"] == "buy"].copy()
    if buys.empty:
        return pd.DataFrame(columns=["item_id", "prob", "due_freq_score", "days_since_last_buy"])

    item_to_category = dict(zip(catalog_df["item_id"], catalog_df["category_id"]))

    rows = []
    for item_id, grp in buys.groupby("item_id"):
        item_id = int(item_id)
        buy_dates = pd.to_datetime(grp["date"]).sort_values()
        positive_gaps = _positive_gaps_days(buy_dates)
        last_buy = buy_dates.max()
        days_since = int((pd.to_datetime(ref_date) - last_buy).days)
        buy_days = int(buy_dates.dt.floor("D").nunique())
        category_id = int(item_to_category.get(item_id, -1))

        # Estimate expected cycle length for this user-item via fallback chain.
        mu = _estimate_mu(user_id, item_id, category_id, stats, params)
        overdue_ratio = float(days_since / max(mu, 1e-6))

        # Convert raw timing to "how due is it?" (peaks near mu, decays away from mu).
        timing_fit = _cycle_fit(days_since, mu)
        support_strength = _support_strength(buy_days)

        # Mild recency decay to avoid surfacing very stale one-off items by default.
        recency_decay = float(np.exp(-days_since / 120.0))

        # Gap variability signals are only considered reliable with at least 2 observed gaps.
        if len(positive_gaps) > 1:
            gap_mean_days = float(np.mean(positive_gaps))
            gap_std_days = float(np.std(positive_gaps))
            gap_cv = float(gap_std_days / max(gap_mean_days, 1e-6))
            last_gap_days = float(positive_gaps[-1])
            last_gap_over_mu = float(last_gap_days / max(mu, 1e-6))
        else:
            gap_mean_days = 0.0
            gap_std_days = 0.0
            gap_cv = 0.0
            last_gap_days = 0.0
            last_gap_over_mu = 0.0

        # A probability-like score (main ranking) and a deterministic fallback score.
        z = 2.0 * timing_fit + 0.9 * support_strength + 0.2 * recency_decay - 0.4
        prob = _sigmoid(z)
        due_freq_score = 0.6 * timing_fit + 0.3 * support_strength + 0.1 * recency_decay

        rows.append(
            {
                "item_id": item_id,
                "category_id": category_id,
                "buy_days": buy_days,
                "last_buy_date": last_buy,
                "days_since_last_buy": days_since,
                "mu_cycle_days": mu,
                "overdue_ratio": overdue_ratio,
                "timing_fit": timing_fit,
                "support_strength": support_strength,
                "recency_decay": recency_decay,
                "gap_mean_days": gap_mean_days,
                "gap_std_days": gap_std_days,
                "gap_cv": gap_cv,
                "last_gap_days": last_gap_days,
                "last_gap_over_mu": last_gap_over_mu,
                "prob": prob,
                "due_freq_score": due_freq_score,
            }
        )

    scored = pd.DataFrame(rows)
    if scored.empty:
        return scored

    scored = scored.sort_values(["prob", "due_freq_score"], ascending=False).reset_index(drop=True)
    return scored


def select_slot1(scored_df: pd.DataFrame, cfg: dict) -> dict:
    """
    Choose the Slot-1 item from the scored candidate table.

    Decision rule:
    - filter to items with >= `min_days_since_last_buy` (if any)
    - if any has `prob >= min_prob_threshold`, pick the top one ("probability")
    - else fall back to best `due_freq_score` ("fallback_due_freq")
    """
    min_days = int(cfg.get("slot1", {}).get("min_days_since_last_buy", 3))
    min_prob = float(cfg.get("slot1", {}).get("min_prob_threshold", 0.55))

    if scored_df.empty:
        return {
            "item_id": None,
            "score": 0.0,
            "method": "no_buy_history",
            "explanation": {"reason": "user_has_no_buys"},
        }

    eligible = scored_df[scored_df["days_since_last_buy"] >= min_days]
    if eligible.empty:
        eligible = scored_df

    primary = eligible[eligible["prob"] >= min_prob]
    if not primary.empty:
        best = primary.iloc[0]
        return {
            "item_id": int(best["item_id"]),
            "score": float(best["prob"]),
            "method": "probability",
            "explanation": {
                "days_since_last_buy": int(best["days_since_last_buy"]),
                "mu_cycle_days": float(best["mu_cycle_days"]),
                "overdue_ratio": float(best["overdue_ratio"]),
                "buy_days": int(best["buy_days"]),
            },
        }

    best = eligible.sort_values("due_freq_score", ascending=False).iloc[0]
    return {
        "item_id": int(best["item_id"]),
        "score": float(best["due_freq_score"]),
        "method": "fallback_due_freq",
        "explanation": {
            "days_since_last_buy": int(best["days_since_last_buy"]),
            "mu_cycle_days": float(best["mu_cycle_days"]),
            "overdue_ratio": float(best["overdue_ratio"]),
            "buy_days": int(best["buy_days"]),
        },
    }
