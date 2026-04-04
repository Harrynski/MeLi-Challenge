from __future__ import annotations

"""
Supervised Slot-1 time-series helpers (rolling snapshots + forward-chaining folds).

This module does not train a model directly. It defines how we:
- build historical snapshot datasets with a fixed forward-looking label horizon,
- generate forward-chaining folds (train on earlier snapshots, validate on later ones),
to tune supervised Slot-1 models without random splits or leakage.
"""

from typing import Any

import pandas as pd

from src.eval import split_train_eval
from src.slot1 import build_slot1_stats
from src.slot1_logistic import build_slot1_training_table

SUPPORTED_SLOT1_HORIZONS = (21, 28, 30)
_ALLOWED_SELECTION_METRICS = {"slot1_hit@1"}
_ALLOWED_TIE_BREAK_METRICS = {"average_precision"}


def _normalize_date(value: object, field_name: str) -> pd.Timestamp:
    """Parse a date-like value and normalize it to midnight; raise on invalid input."""
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Invalid {field_name}: {value!r}")
    return pd.Timestamp(ts).normalize()


def _date_str(value: pd.Timestamp | object) -> str:
    """Format a date-like value as YYYY-MM-DD (normalized)."""
    return pd.Timestamp(value).normalize().strftime("%Y-%m-%d")


def _normalize_metric(value: object, allowed: set[str], default: str) -> str:
    """Normalize metric names (aliases) and enforce allowed values."""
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


def _normalize_horizon_days(value: object) -> int:
    """Ensure horizon is one of `SUPPORTED_SLOT1_HORIZONS`."""
    horizon_days = int(value)
    if horizon_days not in SUPPORTED_SLOT1_HORIZONS:
        raise ValueError(
            f"Unsupported slot1 horizon {horizon_days}; expected one of {list(SUPPORTED_SLOT1_HORIZONS)}"
        )
    return horizon_days


def _get_full_user_events(data: dict[str, Any]) -> pd.DataFrame:
    """
    Return a user's full event history.

    The pipeline may store either:
    - a complete `events` DataFrame, OR
    - multiple slices (`train`, `eval`, `slot1_eval`).
    """
    events = data.get("events")
    if isinstance(events, pd.DataFrame) and not events.empty:
        full_events = events.copy()
    else:
        parts: list[pd.DataFrame] = []
        for key in ("train", "eval", "slot1_eval"):
            part = data.get(key)
            if isinstance(part, pd.DataFrame) and not part.empty:
                parts.append(part.copy())
        if not parts:
            return pd.DataFrame()
        full_events = pd.concat(parts, ignore_index=True)

    if "date" in full_events.columns:
        full_events["date"] = pd.to_datetime(full_events["date"], errors="coerce")
        full_events = full_events.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return full_events


def resolve_slot1_supervised_cfg(
    cfg: dict,
    final_cutoff: str,
    final_eval_end: str,
) -> dict[str, Any]:
    """
    Normalize and validate Slot-1 supervised time-series settings.

    A "snapshot" defines a historical recommendation timestamp (cutoff_date).
    Labels are computed from the forward-looking window:
      [cutoff_date, cutoff_date + label_horizon_days)
    """
    raw_cfg = cfg.get("slot1_supervised", {})
    if not isinstance(raw_cfg, dict):
        raw_cfg = {}

    label_horizon_days = _normalize_horizon_days(raw_cfg.get("label_horizon_days", 28))
    horizon_grid_days = raw_cfg.get("horizon_grid_days", [21, 28])
    if not isinstance(horizon_grid_days, list):
        horizon_grid_days = [horizon_grid_days]
    normalized_horizon_grid = []
    for horizon_days in horizon_grid_days:
        normalized_horizon_grid.append(_normalize_horizon_days(horizon_days))
    if label_horizon_days not in normalized_horizon_grid:
        normalized_horizon_grid.append(label_horizon_days)
    normalized_horizon_grid = sorted(set(normalized_horizon_grid))

    snapshot_start_ts = _normalize_date(raw_cfg.get("snapshot_start_date", "2024-06-01"), "snapshot_start_date")
    validation_start_ts = _normalize_date(
        raw_cfg.get("validation_start_date", "2024-09-01"),
        "validation_start_date",
    )
    final_cutoff_ts = _normalize_date(final_cutoff, "split.cutoff_date")
    final_eval_end_ts = _normalize_date(final_eval_end, "split.eval_end_date")
    slot1_eval_end_ts = final_cutoff_ts + pd.Timedelta(days=label_horizon_days)

    # Snapshot cadence controls how often we create historical cutoffs (monthly = MS).
    snapshot_cadence = str(raw_cfg.get("snapshot_cadence", "monthly")).strip().lower()
    if snapshot_cadence != "monthly":
        raise ValueError("slot1_supervised.snapshot_cadence must be 'monthly'")

    # Candidate pool constraint for this phase: repeat-only candidates (previous buys).
    candidate_pool = str(raw_cfg.get("candidate_pool", "repeat_only")).strip().lower()
    if candidate_pool != "repeat_only":
        raise ValueError("slot1_supervised.candidate_pool must be 'repeat_only' in this phase")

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

    if slot1_eval_end_ts > final_eval_end_ts:
        raise ValueError(
            "slot1_supervised.label_horizon_days extends beyond split.eval_end_date; "
            f"got {label_horizon_days} days from {_date_str(final_cutoff_ts)}"
        )
    if snapshot_start_ts >= final_cutoff_ts:
        raise ValueError("slot1_supervised.snapshot_start_date must be before split.cutoff_date")
    if validation_start_ts >= final_cutoff_ts:
        raise ValueError("slot1_supervised.validation_start_date must be before split.cutoff_date")
    if snapshot_start_ts > validation_start_ts:
        raise ValueError("slot1_supervised.snapshot_start_date must be on or before validation_start_date")

    return {
        "label_horizon_days": label_horizon_days,
        "horizon_grid_days": normalized_horizon_grid,
        "snapshot_start_ts": snapshot_start_ts,
        "snapshot_start_date": _date_str(snapshot_start_ts),
        "validation_start_ts": validation_start_ts,
        "validation_start_date": _date_str(validation_start_ts),
        "snapshot_cadence": snapshot_cadence,
        "candidate_pool": candidate_pool,
        "selection_metric": selection_metric,
        "tie_break_metric": tie_break_metric,
        "final_cutoff_ts": final_cutoff_ts,
        "final_cutoff_date": _date_str(final_cutoff_ts),
        "final_eval_end_ts": final_eval_end_ts,
        "final_eval_end_date": _date_str(final_eval_end_ts),
        "slot1_eval_end_ts": slot1_eval_end_ts,
        "slot1_eval_end_date": _date_str(slot1_eval_end_ts),
        "label_window_semantics": "[cutoff_date, label_end_date)",
    }


def resolve_slot1_eval_window(cfg: dict, final_cutoff: str, final_eval_end: str) -> tuple[str, dict[str, Any]]:
    """
    Compute the Slot-1 eval end date for the final holdout cutoff.

    Slot 1 may use a fixed horizon window (e.g., 28 days) even when the global
    discovery eval window is longer.
    """
    supervised_cfg = resolve_slot1_supervised_cfg(cfg, final_cutoff=final_cutoff, final_eval_end=final_eval_end)
    return supervised_cfg["slot1_eval_end_date"], supervised_cfg


def _monthly_snapshot_cutoffs(
    snapshot_start_ts: pd.Timestamp,
    final_cutoff_ts: pd.Timestamp,
    horizon_days: int,
) -> list[pd.Timestamp]:
    """
    Generate month-start snapshot cutoffs.

    We only keep cutoffs whose label window fits fully before `final_cutoff_ts`
    so model selection cannot peek into the final holdout period.
    """
    candidate_cutoffs = pd.date_range(start=snapshot_start_ts, end=final_cutoff_ts - pd.Timedelta(days=1), freq="MS")
    return [
        pd.Timestamp(cutoff).normalize()
        for cutoff in candidate_cutoffs
        if pd.Timestamp(cutoff).normalize() + pd.Timedelta(days=horizon_days) <= final_cutoff_ts
    ]


def build_slot1_supervised_snapshots(
    per_user: dict[str, dict],
    catalog_df: pd.DataFrame,
    cfg: dict,
    final_cutoff: str,
    final_eval_end: str,
    horizon_days: int,
) -> list[dict[str, Any]]:
    """
    Build rolling snapshots for supervised Slot-1 training/validation.

    For each snapshot cutoff date:
    - train = events before cutoff
    - eval  = events in [cutoff, label_end)
    - stats are recomputed on that snapshot's train split
    - training_table rows are labeled using future buys in that snapshot eval window
    """
    supervised_cfg = resolve_slot1_supervised_cfg(cfg, final_cutoff=final_cutoff, final_eval_end=final_eval_end)
    normalized_horizon_days = _normalize_horizon_days(horizon_days)

    snapshots: list[dict[str, Any]] = []
    cutoff_dates = _monthly_snapshot_cutoffs(
        snapshot_start_ts=supervised_cfg["snapshot_start_ts"],
        final_cutoff_ts=supervised_cfg["final_cutoff_ts"],
        horizon_days=normalized_horizon_days,
    )
    for cutoff_ts in cutoff_dates:
        label_end_ts = cutoff_ts + pd.Timedelta(days=normalized_horizon_days)
        cutoff_date = _date_str(cutoff_ts)
        label_end_date = _date_str(label_end_ts)

        snapshot_per_user: dict[str, dict[str, pd.DataFrame]] = {}
        train_events_by_user: dict[str, pd.DataFrame] = {}
        for user_id, data in per_user.items():
            events = _get_full_user_events(data)
            # Snapshot-specific temporal split: labels come only from the forward window.
            train_df, eval_df = split_train_eval(events, cutoff=cutoff_date, eval_end=label_end_date)
            snapshot_per_user[user_id] = {
                "events": events,
                "train": train_df,
                "eval": eval_df,
            }
            train_events_by_user[user_id] = train_df

        snapshot_stats = build_slot1_stats(train_events_by_user, catalog_df)
        training_table = build_slot1_training_table(
            per_user=snapshot_per_user,
            cutoff=cutoff_date,
            stats=snapshot_stats,
            catalog_df=catalog_df,
            cfg=cfg,
            label_end=label_end_date,
            horizon_days=normalized_horizon_days,
        )

        snapshots.append(
            {
                "cutoff_date": cutoff_date,
                "label_end_date": label_end_date,
                "horizon_days": normalized_horizon_days,
                "per_user": snapshot_per_user,
                "stats": snapshot_stats,
                "training_table": training_table,
            }
        )

    return snapshots


def build_forward_chaining_slot1_folds(
    snapshots: list[dict[str, Any]],
    validation_start_date: str,
) -> list[dict[str, Any]]:
    """
    Create forward-chaining folds from the ordered snapshots.

    Fold n validates on snapshot n and trains on snapshots 1..n-1.
    Validation starts at `validation_start_date` to ensure enough training history exists.
    """
    validation_start_ts = _normalize_date(validation_start_date, "validation_start_date")
    folds: list[dict[str, Any]] = []

    for snapshot_idx, snapshot in enumerate(snapshots):
        cutoff_ts = _normalize_date(snapshot.get("cutoff_date"), "snapshot.cutoff_date")
        if cutoff_ts < validation_start_ts:
            continue
        train_snapshots = snapshots[:snapshot_idx]
        if not train_snapshots:
            continue
        fold_id = f"fold_{len(folds) + 1}"
        folds.append(
            {
                "fold_id": fold_id,
                "validation_snapshot": snapshot,
                "train_snapshots": train_snapshots,
                "validation_cutoff_date": snapshot["cutoff_date"],
                "label_end_date": snapshot["label_end_date"],
                "horizon_days": int(snapshot["horizon_days"]),
            }
        )

    return folds


def combine_snapshot_training_tables(
    snapshots: list[dict[str, Any]],
    fold_id: str,
    fold_role: str,
) -> pd.DataFrame:
    """Concatenate snapshot training tables and annotate fold_id/fold_role for reporting."""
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
