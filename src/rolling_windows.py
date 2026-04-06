from __future__ import annotations

from typing import Any

import pandas as pd

from src.eval import split_train_eval


SUPPORTED_ROLLING_WINDOW_HORIZONS = (21, 28, 30)
SUPPORTED_SNAPSHOT_CADENCES = ("monthly", "biweekly")


def _raw_rolling_windows_cfg(cfg: dict) -> dict:
    rolling_cfg = cfg.get("rolling_windows", {})
    if isinstance(rolling_cfg, dict) and rolling_cfg:
        return rolling_cfg

    legacy_cfg = cfg.get("slot1_supervised", {})
    if isinstance(legacy_cfg, dict):
        return legacy_cfg
    return {}


def _normalize_date(value: object, field_name: str) -> pd.Timestamp:
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Invalid {field_name}: {value!r}")
    return pd.Timestamp(ts).normalize()


def _date_str(value: pd.Timestamp | object) -> str:
    return pd.Timestamp(value).normalize().strftime("%Y-%m-%d")


def _normalize_horizon_days(value: object) -> int:
    horizon_days = int(value)
    if horizon_days not in SUPPORTED_ROLLING_WINDOW_HORIZONS:
        raise ValueError(
            "Unsupported rolling window horizon "
            f"{horizon_days}; expected one of {list(SUPPORTED_ROLLING_WINDOW_HORIZONS)}"
        )
    return horizon_days


def _get_full_user_events(data: dict[str, Any]) -> pd.DataFrame:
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


def resolve_rolling_windows_cfg(
    cfg: dict,
    final_cutoff: str,
    final_eval_end: str,
) -> dict[str, Any]:
    raw_cfg = _raw_rolling_windows_cfg(cfg)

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
    configured_label_end_ts = final_cutoff_ts + pd.Timedelta(days=label_horizon_days)

    snapshot_cadence = str(raw_cfg.get("snapshot_cadence", "monthly")).strip().lower()
    if snapshot_cadence not in SUPPORTED_SNAPSHOT_CADENCES:
        raise ValueError(
            "rolling_windows.snapshot_cadence must be one of "
            f"{list(SUPPORTED_SNAPSHOT_CADENCES)}"
        )

    if configured_label_end_ts > final_eval_end_ts:
        raise ValueError(
            "rolling_windows.label_horizon_days extends beyond split.eval_end_date; "
            f"got {label_horizon_days} days from {_date_str(final_cutoff_ts)}"
        )
    if snapshot_start_ts >= final_cutoff_ts:
        raise ValueError("rolling_windows.snapshot_start_date must be before split.cutoff_date")
    if validation_start_ts >= final_cutoff_ts:
        raise ValueError("rolling_windows.validation_start_date must be before split.cutoff_date")
    if snapshot_start_ts > validation_start_ts:
        raise ValueError("rolling_windows.snapshot_start_date must be on or before validation_start_date")

    return {
        "label_horizon_days": label_horizon_days,
        "horizon_grid_days": normalized_horizon_grid,
        "snapshot_start_ts": snapshot_start_ts,
        "snapshot_start_date": _date_str(snapshot_start_ts),
        "validation_start_ts": validation_start_ts,
        "validation_start_date": _date_str(validation_start_ts),
        "snapshot_cadence": snapshot_cadence,
        "final_cutoff_ts": final_cutoff_ts,
        "final_cutoff_date": _date_str(final_cutoff_ts),
        "final_eval_end_ts": final_eval_end_ts,
        "final_eval_end_date": _date_str(final_eval_end_ts),
        "configured_label_end_ts": configured_label_end_ts,
        "configured_label_end_date": _date_str(configured_label_end_ts),
        "label_window_semantics": "[cutoff_date, label_end_date)",
    }


def monthly_snapshot_cutoffs(
    snapshot_start_ts: pd.Timestamp,
    final_cutoff_ts: pd.Timestamp,
    horizon_days: int,
) -> list[pd.Timestamp]:
    candidate_cutoffs = pd.date_range(start=snapshot_start_ts, end=final_cutoff_ts - pd.Timedelta(days=1), freq="MS")
    return [
        pd.Timestamp(cutoff).normalize()
        for cutoff in candidate_cutoffs
        if pd.Timestamp(cutoff).normalize() + pd.Timedelta(days=horizon_days) <= final_cutoff_ts
    ]


def biweekly_snapshot_cutoffs(
    snapshot_start_ts: pd.Timestamp,
    final_cutoff_ts: pd.Timestamp,
    horizon_days: int,
) -> list[pd.Timestamp]:
    cutoff_dates: list[pd.Timestamp] = []
    current = pd.Timestamp(snapshot_start_ts).normalize()
    max_cutoff = pd.Timestamp(final_cutoff_ts).normalize() - pd.Timedelta(days=1)
    while current <= max_cutoff:
        if current + pd.Timedelta(days=horizon_days) <= pd.Timestamp(final_cutoff_ts).normalize():
            cutoff_dates.append(current)
        current = current + pd.Timedelta(days=14)
    return cutoff_dates


def build_rolling_window_snapshots(
    per_user: dict[str, dict],
    cfg: dict,
    final_cutoff: str,
    final_eval_end: str,
    horizon_days: int,
) -> list[dict[str, Any]]:
    rolling_cfg = resolve_rolling_windows_cfg(cfg, final_cutoff=final_cutoff, final_eval_end=final_eval_end)
    normalized_horizon_days = _normalize_horizon_days(horizon_days)

    snapshots: list[dict[str, Any]] = []
    if rolling_cfg["snapshot_cadence"] == "monthly":
        cutoff_dates = monthly_snapshot_cutoffs(
            snapshot_start_ts=rolling_cfg["snapshot_start_ts"],
            final_cutoff_ts=rolling_cfg["final_cutoff_ts"],
            horizon_days=normalized_horizon_days,
        )
    else:
        cutoff_dates = biweekly_snapshot_cutoffs(
            snapshot_start_ts=rolling_cfg["snapshot_start_ts"],
            final_cutoff_ts=rolling_cfg["final_cutoff_ts"],
            horizon_days=normalized_horizon_days,
        )
    for cutoff_ts in cutoff_dates:
        label_end_ts = cutoff_ts + pd.Timedelta(days=normalized_horizon_days)
        cutoff_date = _date_str(cutoff_ts)
        label_end_date = _date_str(label_end_ts)

        snapshot_per_user: dict[str, dict[str, pd.DataFrame]] = {}
        for user_id, data in per_user.items():
            events = _get_full_user_events(data)
            train_df, eval_df = split_train_eval(events, cutoff=cutoff_date, eval_end=label_end_date)
            snapshot_per_user[user_id] = {
                "events": events,
                "train": train_df,
                "eval": eval_df,
            }

        snapshots.append(
            {
                "cutoff_date": cutoff_date,
                "label_end_date": label_end_date,
                "horizon_days": normalized_horizon_days,
                "per_user": snapshot_per_user,
            }
        )

    return snapshots


def build_forward_chaining_folds(
    snapshots: list[dict[str, Any]],
    validation_start_date: str,
) -> list[dict[str, Any]]:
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
