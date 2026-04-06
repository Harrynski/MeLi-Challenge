from __future__ import annotations

from typing import Any

import pandas as pd

from src.rolling_windows import build_rolling_window_snapshots, resolve_rolling_windows_cfg
from src.slot1 import build_slot1_stats
from src.slot1_training import build_slot1_training_table


_ALLOWED_SELECTION_METRICS = {"slot1_hit@1"}
_ALLOWED_TIE_BREAK_METRICS = {"average_precision"}


def _normalize_metric(value: object, allowed: set[str], default: str) -> str:
    normalized = str(value or default).strip().lower().replace("_at_", "@").replace("_", "")
    aliases = {
        "slot1hit@1": "slot1_hit@1",
        "hit@1": "slot1_hit@1",
        "averageprecision": "average_precision",
        "ap": "average_precision",
    }
    metric = aliases.get(normalized, str(value or default))
    if metric not in allowed:
        raise ValueError(f"Unsupported metric '{value}'")
    return metric


def _raw_slot1_validation_cfg(cfg: dict) -> dict:
    validation_cfg = cfg.get("slot1_validation", {})
    if isinstance(validation_cfg, dict) and validation_cfg:
        return validation_cfg

    legacy_cfg = cfg.get("slot1_supervised", {})
    if isinstance(legacy_cfg, dict):
        return legacy_cfg
    return {}


def resolve_slot1_temporal_cfg(
    cfg: dict,
    final_cutoff: str,
    final_eval_end: str,
) -> dict[str, Any]:
    rolling_cfg = resolve_rolling_windows_cfg(cfg, final_cutoff=final_cutoff, final_eval_end=final_eval_end)
    raw_cfg = _raw_slot1_validation_cfg(cfg)

    candidate_pool = str(raw_cfg.get("candidate_pool", "repeat_only")).strip().lower()
    if candidate_pool != "repeat_only":
        raise ValueError("slot1_validation.candidate_pool must be 'repeat_only' in this phase")

    selection_metric = _normalize_metric(
        raw_cfg.get("selection_metric", "slot1_hit@1"),
        _ALLOWED_SELECTION_METRICS,
        "slot1_hit@1",
    )
    tie_break_metric = _normalize_metric(
        raw_cfg.get("tie_break_metric", "average_precision"),
        _ALLOWED_TIE_BREAK_METRICS,
        "average_precision",
    )
    stability_lambda = float(raw_cfg.get("stability_lambda", 0.0))
    if stability_lambda < 0:
        raise ValueError("slot1_validation.stability_lambda must be >= 0")

    return {
        **rolling_cfg,
        "candidate_pool": candidate_pool,
        "selection_metric": selection_metric,
        "tie_break_metric": tie_break_metric,
        "stability_lambda": stability_lambda,
        "slot1_eval_end_date": rolling_cfg["configured_label_end_date"],
    }


def resolve_slot1_eval_window(cfg: dict, final_cutoff: str, final_eval_end: str) -> tuple[str, dict[str, Any]]:
    temporal_cfg = resolve_slot1_temporal_cfg(cfg, final_cutoff=final_cutoff, final_eval_end=final_eval_end)
    return temporal_cfg["slot1_eval_end_date"], temporal_cfg


def build_slot1_rolling_snapshots(
    per_user: dict[str, dict],
    catalog_df: pd.DataFrame,
    cfg: dict,
    final_cutoff: str,
    final_eval_end: str,
    horizon_days: int,
) -> list[dict[str, Any]]:
    base_snapshots = build_rolling_window_snapshots(
        per_user=per_user,
        cfg=cfg,
        final_cutoff=final_cutoff,
        final_eval_end=final_eval_end,
        horizon_days=horizon_days,
    )

    snapshots: list[dict[str, Any]] = []
    for snapshot in base_snapshots:
        train_events_by_user = {
            user_id: user_data.get("train", pd.DataFrame())
            for user_id, user_data in snapshot["per_user"].items()
        }
        snapshot_stats = build_slot1_stats(train_events_by_user, catalog_df)
        training_table = build_slot1_training_table(
            per_user=snapshot["per_user"],
            cutoff=snapshot["cutoff_date"],
            stats=snapshot_stats,
            catalog_df=catalog_df,
            cfg=cfg,
            label_end=snapshot["label_end_date"],
            horizon_days=int(snapshot["horizon_days"]),
        )
        snapshots.append(
            {
                **snapshot,
                "stats": snapshot_stats,
                "training_table": training_table,
            }
        )

    return snapshots


def combine_snapshot_training_tables(
    snapshots: list[dict[str, Any]],
    fold_id: str,
    fold_role: str,
) -> pd.DataFrame:
    tables = []
    for snapshot in snapshots:
        table = snapshot.get("training_table")
        if not isinstance(table, pd.DataFrame) or table.empty:
            continue
        annotated = table.copy()
        annotated["fold_id"] = fold_id
        annotated["fold_role"] = fold_role
        tables.append(annotated)

    if not tables:
        return build_slot1_training_table(
            per_user={},
            cutoff="1970-01-01",
            stats={},
            catalog_df=pd.DataFrame(),
            cfg={},
            label_end="1970-01-22",
            horizon_days=21,
            fold_id=fold_id,
            fold_role=fold_role,
        )

    return pd.concat(tables, ignore_index=True)
