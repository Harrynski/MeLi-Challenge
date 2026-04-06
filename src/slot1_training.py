from __future__ import annotations

import numpy as np
import pandas as pd

from src.slot1 import _dedupe_buy_same_day, score_slot1_candidates


SLOT1_FEATURE_COLUMNS = [
    "days_since_last_buy",
    "mu_cycle_days",
    "overdue_ratio",
    "timing_fit",
    "support_strength",
    "recency_decay",
    "buy_days",
    "gap_mean_days",
    "gap_std_days",
    "gap_cv",
    "last_gap_days",
    "last_gap_over_mu",
]
SLOT1_TRAINING_TABLE_COLUMNS = [
    "user_id",
    "snapshot_date",
    "label_end_date",
    "horizon_days",
    "fold_id",
    "fold_role",
    "item_id",
    "category_id",
    "last_buy_date",
    *SLOT1_FEATURE_COLUMNS,
    "prob",
    "due_freq_score",
    "label",
]


def prepare_supervised_feature_frame(
    df: pd.DataFrame,
    feature_columns: list[str],
    cat_feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    cat_columns = set(cat_feature_columns or [])
    x = df[feature_columns].copy()

    for column in feature_columns:
        if column in cat_columns:
            x[column] = x[column].fillna("__missing__").astype(str)
        else:
            x[column] = (
                pd.to_numeric(x[column], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
            )

    return x


def build_slot1_training_table(
    per_user: dict[str, dict],
    cutoff: str,
    stats: dict,
    catalog_df: pd.DataFrame,
    cfg: dict,
    label_end: str | None = None,
    horizon_days: int | None = None,
    fold_id: str | None = None,
    fold_role: str | None = None,
) -> pd.DataFrame:
    ref_date = pd.to_datetime(cutoff)
    label_end_ts = pd.to_datetime(label_end) if label_end else pd.NaT
    rows = []

    for user_id, data in per_user.items():
        user_train = data.get("train", pd.DataFrame())
        user_eval = data.get("eval", pd.DataFrame())
        if user_train.empty:
            continue

        scored = score_slot1_candidates(
            user_id=user_id,
            user_train_df=user_train,
            ref_date=ref_date,
            stats=stats,
            catalog_df=catalog_df,
            cfg=cfg,
        )
        if scored.empty:
            continue

        eval_dedup = _dedupe_buy_same_day(user_eval)
        future_buys = set(eval_dedup["item_id"].astype(int).tolist()) if not eval_dedup.empty else set()

        labeled = scored.copy()
        labeled["user_id"] = str(user_id)
        labeled["snapshot_date"] = ref_date
        labeled["label_end_date"] = label_end_ts
        labeled["horizon_days"] = horizon_days
        labeled["fold_id"] = fold_id
        labeled["fold_role"] = fold_role
        labeled["label"] = labeled["item_id"].astype(int).isin(future_buys).astype(int)
        rows.append(labeled)

    if not rows:
        return pd.DataFrame(columns=SLOT1_TRAINING_TABLE_COLUMNS)

    return pd.concat(rows, ignore_index=True).reindex(columns=SLOT1_TRAINING_TABLE_COLUMNS)
