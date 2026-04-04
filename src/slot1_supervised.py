from __future__ import annotations

from typing import Any

import pandas as pd

from src.rolling_windows import (
    SUPPORTED_ROLLING_WINDOW_HORIZONS,
    build_forward_chaining_folds,
    resolve_rolling_windows_cfg,
)
from src.slot1_temporal import (
    build_slot1_rolling_snapshots,
    combine_snapshot_training_tables,
    resolve_slot1_eval_window,
    resolve_slot1_temporal_cfg,
)


SUPPORTED_SLOT1_HORIZONS = SUPPORTED_ROLLING_WINDOW_HORIZONS


def resolve_slot1_supervised_cfg(
    cfg: dict,
    final_cutoff: str,
    final_eval_end: str,
) -> dict[str, Any]:
    return resolve_slot1_temporal_cfg(cfg, final_cutoff=final_cutoff, final_eval_end=final_eval_end)


def build_slot1_supervised_snapshots(
    per_user: dict[str, dict],
    catalog_df: pd.DataFrame,
    cfg: dict,
    final_cutoff: str,
    final_eval_end: str,
    horizon_days: int,
) -> list[dict[str, Any]]:
    return build_slot1_rolling_snapshots(
        per_user=per_user,
        catalog_df=catalog_df,
        cfg=cfg,
        final_cutoff=final_cutoff,
        final_eval_end=final_eval_end,
        horizon_days=horizon_days,
    )


def build_forward_chaining_slot1_folds(
    snapshots: list[dict[str, Any]],
    validation_start_date: str,
) -> list[dict[str, Any]]:
    return build_forward_chaining_folds(snapshots=snapshots, validation_start_date=validation_start_date)


__all__ = [
    "SUPPORTED_SLOT1_HORIZONS",
    "build_forward_chaining_slot1_folds",
    "build_slot1_supervised_snapshots",
    "combine_snapshot_training_tables",
    "resolve_rolling_windows_cfg",
    "resolve_slot1_eval_window",
    "resolve_slot1_supervised_cfg",
]
