from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold

from src.eval import eval_slot1, split_train_eval
from src.slot1 import build_slot1_stats, score_slot1_candidates, select_slot1
from src.slot1_logistic import (
    SLOT1_FEATURE_COLUMNS,
    build_slot1_training_table,
    prepare_supervised_feature_frame,
    score_slot1_candidates_with_model,
)

try:
    from catboost import CatBoostClassifier

    CATBOOST_IMPORT_ERROR: Exception | None = None
except ImportError as exc:  # pragma: no cover - optional dependency
    CatBoostClassifier = None  # type: ignore[assignment]
    CATBOOST_IMPORT_ERROR = exc


CATBOOST_AVAILABLE = CatBoostClassifier is not None
CATBOOST_FEATURE_COLUMNS = [
    *SLOT1_FEATURE_COLUMNS,
    "prob",
    "due_freq_score",
    "category_id",
]
CATBOOST_CAT_FEATURE_COLUMNS = ["category_id"]


def _normalize_auto_class_weights(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {"none", "null"}:
        return None
    return str(value)


def _cat_feature_indices(feature_columns: list[str], cat_feature_columns: list[str]) -> list[int]:
    return [feature_columns.index(column) for column in cat_feature_columns if column in feature_columns]


def _normalize_tuning_objective(value: object) -> str:
    normalized = str(value or "average_precision").strip().lower()
    aliases = {
        "ap": "average_precision",
        "average_precision": "average_precision",
        "slot1_hit@1": "slot1_hit@1",
        "slot1_hit_at_1": "slot1_hit@1",
        "hit@1": "slot1_hit@1",
    }
    return aliases.get(normalized, "average_precision")


def _safe_average_precision(y_true: pd.Series, probs: np.ndarray) -> float | None:
    if pd.Series(y_true).nunique() < 2:
        return None
    return float(average_precision_score(y_true, probs))


def _mean_or_none(values: list[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return float(np.mean(present))


def _get_full_user_events(data: dict) -> pd.DataFrame:
    events = data.get("events")
    if isinstance(events, pd.DataFrame) and not events.empty:
        return events.copy()

    parts = []
    for key in ("train", "eval"):
        part = data.get(key)
        if isinstance(part, pd.DataFrame) and not part.empty:
            parts.append(part.copy())
    if not parts:
        return pd.DataFrame()

    combined = pd.concat(parts, ignore_index=True)
    if "date" in combined.columns:
        combined["date"] = pd.to_datetime(combined["date"], errors="coerce")
        combined = combined.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return combined


def _build_temporal_validation_snapshots(
    per_user: dict[str, dict],
    catalog_df: pd.DataFrame,
    cfg: dict,
) -> list[dict]:
    tune_cfg = cfg.get("slot1_catboost", {})
    windows = tune_cfg.get("validation_windows", [])
    if not isinstance(windows, list):
        return []

    snapshots: list[dict] = []
    for window in windows:
        if not isinstance(window, dict):
            continue

        cutoff = str(window.get("cutoff_date", "")).strip()
        eval_end = str(window.get("eval_end_date", "")).strip()
        if not cutoff or not eval_end:
            continue

        snapshot_per_user: dict[str, dict] = {}
        train_events_by_user: dict[str, pd.DataFrame] = {}
        for user_id, data in per_user.items():
            events = _get_full_user_events(data)
            train_df, eval_df = split_train_eval(events, cutoff=cutoff, eval_end=eval_end)
            snapshot_per_user[user_id] = {
                "events": events,
                "train": train_df,
                "eval": eval_df,
            }
            train_events_by_user[user_id] = train_df

        snapshot_stats = build_slot1_stats(train_events_by_user, catalog_df)
        snapshot_train_df = build_slot1_training_table(
            per_user=snapshot_per_user,
            cutoff=cutoff,
            stats=snapshot_stats,
            catalog_df=catalog_df,
            cfg=cfg,
        )

        snapshots.append(
            {
                "cutoff_date": cutoff,
                "eval_end_date": eval_end,
                "per_user": snapshot_per_user,
                "stats": snapshot_stats,
                "training_table": snapshot_train_df,
            }
        )

    return snapshots


def _build_model(
    feature_columns: list[str],
    cat_feature_columns: list[str],
    iterations: int = 300,
    learning_rate: float = 0.05,
    depth: int = 5,
    l2_leaf_reg: float = 3.0,
    min_data_in_leaf: int = 1,
    auto_class_weights: str | None = "Balanced",
    thread_count: int = 1,
) -> Any:
    if not CATBOOST_AVAILABLE:
        raise RuntimeError("catboost is not installed")

    return CatBoostClassifier(
        iterations=int(iterations),
        learning_rate=float(learning_rate),
        depth=int(depth),
        l2_leaf_reg=float(l2_leaf_reg),
        min_data_in_leaf=int(min_data_in_leaf),
        loss_function="Logloss",
        eval_metric="PRAUC",
        auto_class_weights=_normalize_auto_class_weights(auto_class_weights),
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=int(thread_count),
        cat_features=_cat_feature_indices(feature_columns, cat_feature_columns),
    )


def _build_tuning_grid(tune_cfg: dict) -> list[dict]:
    iterations_values = tune_cfg.get("iterations_values", [150, 300])
    learning_rate_values = tune_cfg.get("learning_rate_values", [0.03, 0.1])
    depth_values = tune_cfg.get("depth_values", [4, 6])
    l2_leaf_reg_values = tune_cfg.get("l2_leaf_reg_values", [1.0, 3.0])
    min_data_in_leaf_values = tune_cfg.get("min_data_in_leaf_values", [1, 5])
    auto_class_weights_options = tune_cfg.get("auto_class_weights_options", ["Balanced"])

    if not isinstance(iterations_values, list):
        iterations_values = [iterations_values]
    if not isinstance(learning_rate_values, list):
        learning_rate_values = [learning_rate_values]
    if not isinstance(depth_values, list):
        depth_values = [depth_values]
    if not isinstance(l2_leaf_reg_values, list):
        l2_leaf_reg_values = [l2_leaf_reg_values]
    if not isinstance(min_data_in_leaf_values, list):
        min_data_in_leaf_values = [min_data_in_leaf_values]
    if not isinstance(auto_class_weights_options, list):
        auto_class_weights_options = [auto_class_weights_options]

    raw_grid = ParameterGrid(
        {
            "iterations": iterations_values,
            "learning_rate": learning_rate_values,
            "depth": depth_values,
            "l2_leaf_reg": l2_leaf_reg_values,
            "min_data_in_leaf": min_data_in_leaf_values,
            "auto_class_weights": auto_class_weights_options,
        }
    )

    grid: list[dict] = []
    for params in raw_grid:
        grid.append(
            {
                "iterations": int(params["iterations"]),
                "learning_rate": float(params["learning_rate"]),
                "depth": int(params["depth"]),
                "l2_leaf_reg": float(params["l2_leaf_reg"]),
                "min_data_in_leaf": int(params["min_data_in_leaf"]),
                "auto_class_weights": _normalize_auto_class_weights(params["auto_class_weights"]),
            }
        )
    return grid


def _default_catboost_params(thread_count: int) -> dict:
    return {
        "iterations": 300,
        "learning_rate": 0.05,
        "depth": 5,
        "l2_leaf_reg": 3.0,
        "min_data_in_leaf": 1,
        "auto_class_weights": "Balanced",
        "thread_count": thread_count,
    }


def _tune_model_params_by_average_precision(
    x: pd.DataFrame,
    y: pd.Series,
    param_grid: list[dict],
    cv_folds: int,
    thread_count: int,
) -> tuple[dict, dict]:
    default_params = _default_catboost_params(thread_count)
    if not param_grid:
        return default_params, {"tuned": False, "reason": "no_valid_param_combinations"}

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    best_params: dict | None = None
    best_score = float("-inf")
    cv_scores_by_params: list[dict] = []

    for params in param_grid:
        fold_scores: list[float] = []
        for train_idx, valid_idx in cv.split(x, y):
            x_train = x.iloc[train_idx]
            x_valid = x.iloc[valid_idx]
            y_train = y.iloc[train_idx]
            y_valid = y.iloc[valid_idx]

            model = _build_model(
                feature_columns=CATBOOST_FEATURE_COLUMNS,
                cat_feature_columns=CATBOOST_CAT_FEATURE_COLUMNS,
                iterations=int(params["iterations"]),
                learning_rate=float(params["learning_rate"]),
                depth=int(params["depth"]),
                l2_leaf_reg=float(params["l2_leaf_reg"]),
                min_data_in_leaf=int(params["min_data_in_leaf"]),
                auto_class_weights=params["auto_class_weights"],
                thread_count=thread_count,
            )
            model.fit(x_train, y_train)
            valid_probs = model.predict_proba(x_valid)[:, 1]
            ap = _safe_average_precision(y_valid, valid_probs)
            if ap is not None:
                fold_scores.append(ap)

        if not fold_scores:
            continue

        mean_score = float(np.mean(fold_scores))
        cv_scores_by_params.append(
            {
                "params": {
                    "iterations": int(params["iterations"]),
                    "learning_rate": float(params["learning_rate"]),
                    "depth": int(params["depth"]),
                    "l2_leaf_reg": float(params["l2_leaf_reg"]),
                    "min_data_in_leaf": int(params["min_data_in_leaf"]),
                    "auto_class_weights": params["auto_class_weights"],
                },
                "score": mean_score,
                "selection_metric": "average_precision",
                "average_precision": mean_score,
            }
        )
        if mean_score > best_score:
            best_score = mean_score
            best_params = dict(params)

    if best_params is None:
        return default_params, {"tuned": False, "reason": "no_successful_param_evaluations"}

    best_params["thread_count"] = thread_count
    return best_params, {
        "tuned": True,
        "cv_folds": cv_folds,
        "cv_metric": "average_precision",
        "selection_metric": "average_precision",
        "cv_scores_by_params": cv_scores_by_params,
        "best_params": {
            "iterations": int(best_params["iterations"]),
            "learning_rate": float(best_params["learning_rate"]),
            "depth": int(best_params["depth"]),
            "l2_leaf_reg": float(best_params["l2_leaf_reg"]),
            "min_data_in_leaf": int(best_params["min_data_in_leaf"]),
            "auto_class_weights": best_params["auto_class_weights"],
        },
        "best_cv_score": float(best_score),
        "best_average_precision": float(best_score),
    }


def _tune_model_params_by_temporal_slot1_hit(
    per_user: dict[str, dict],
    catalog_df: pd.DataFrame,
    cfg: dict,
    param_grid: list[dict],
    thread_count: int,
) -> tuple[dict, dict]:
    default_params = _default_catboost_params(thread_count)
    if not param_grid:
        return default_params, {"tuned": False, "reason": "no_valid_param_combinations"}

    snapshots = _build_temporal_validation_snapshots(per_user=per_user, catalog_df=catalog_df, cfg=cfg)
    if len(snapshots) < 2:
        return default_params, {"tuned": False, "reason": "insufficient_temporal_validation_windows"}

    best_params: dict | None = None
    best_primary = float("-inf")
    best_secondary = float("-inf")
    cv_scores_by_params: list[dict] = []

    for params in param_grid:
        window_metrics: list[dict] = []

        for valid_snapshot_idx in range(1, len(snapshots)):
            train_tables = [
                snap["training_table"]
                for snap in snapshots[:valid_snapshot_idx]
                if not snap["training_table"].empty and snap["training_table"]["label"].nunique() >= 2
            ]
            if not train_tables:
                continue

            train_df = pd.concat(train_tables, ignore_index=True)
            y_train = train_df["label"].astype(int)
            if y_train.nunique() < 2:
                continue

            x_train = prepare_supervised_feature_frame(
                train_df,
                feature_columns=CATBOOST_FEATURE_COLUMNS,
                cat_feature_columns=CATBOOST_CAT_FEATURE_COLUMNS,
            )

            model = _build_model(
                feature_columns=CATBOOST_FEATURE_COLUMNS,
                cat_feature_columns=CATBOOST_CAT_FEATURE_COLUMNS,
                iterations=int(params["iterations"]),
                learning_rate=float(params["learning_rate"]),
                depth=int(params["depth"]),
                l2_leaf_reg=float(params["l2_leaf_reg"]),
                min_data_in_leaf=int(params["min_data_in_leaf"]),
                auto_class_weights=params["auto_class_weights"],
                thread_count=thread_count,
            )
            model.fit(x_train, y_train)

            valid_snapshot = snapshots[valid_snapshot_idx]
            valid_df = valid_snapshot["training_table"]
            valid_ap: float | None = None
            if not valid_df.empty:
                x_valid = prepare_supervised_feature_frame(
                    valid_df,
                    feature_columns=CATBOOST_FEATURE_COLUMNS,
                    cat_feature_columns=CATBOOST_CAT_FEATURE_COLUMNS,
                )
                y_valid = valid_df["label"].astype(int)
                valid_probs = model.predict_proba(x_valid)[:, 1]
                valid_ap = _safe_average_precision(y_valid, valid_probs)

            model_bundle = {
                "enabled": True,
                "model": model,
                "feature_columns": CATBOOST_FEATURE_COLUMNS,
                "cat_feature_columns": CATBOOST_CAT_FEATURE_COLUMNS,
            }
            user_hits: list[float] = []
            for user_id, user_data in valid_snapshot["per_user"].items():
                user_train = user_data.get("train", pd.DataFrame())
                user_eval = user_data.get("eval", pd.DataFrame())
                ref_date = pd.to_datetime(valid_snapshot["cutoff_date"])

                scored = score_slot1_candidates(
                    user_id=user_id,
                    user_train_df=user_train,
                    ref_date=ref_date,
                    stats=valid_snapshot["stats"],
                    catalog_df=catalog_df,
                    cfg=cfg,
                )
                rescored = score_slot1_candidates_with_model(scored, model_bundle)
                pick = select_slot1(rescored, cfg)
                slot1_metrics = eval_slot1(pick["item_id"], user_eval)
                user_hits.append(float(slot1_metrics["slot1_hit@1"]))

            mean_hit = float(np.mean(user_hits)) if user_hits else 0.0
            window_metrics.append(
                {
                    "cutoff_date": valid_snapshot["cutoff_date"],
                    "eval_end_date": valid_snapshot["eval_end_date"],
                    "slot1_hit@1": mean_hit,
                    "average_precision": valid_ap,
                    "train_rows": int(len(train_df)),
                    "validation_rows": int(len(valid_df)),
                }
            )

        mean_hit = _mean_or_none([metric["slot1_hit@1"] for metric in window_metrics])
        mean_ap = _mean_or_none([metric["average_precision"] for metric in window_metrics])
        if mean_hit is None:
            continue

        cv_scores_by_params.append(
            {
                "params": {
                    "iterations": int(params["iterations"]),
                    "learning_rate": float(params["learning_rate"]),
                    "depth": int(params["depth"]),
                    "l2_leaf_reg": float(params["l2_leaf_reg"]),
                    "min_data_in_leaf": int(params["min_data_in_leaf"]),
                    "auto_class_weights": params["auto_class_weights"],
                },
                "score": mean_hit,
                "selection_metric": "slot1_hit@1",
                "slot1_hit@1": mean_hit,
                "average_precision": mean_ap,
                "window_metrics": window_metrics,
            }
        )

        secondary_score = float(mean_ap) if mean_ap is not None else float("-inf")
        if (mean_hit > best_primary) or (
            np.isclose(mean_hit, best_primary) and secondary_score > best_secondary
        ):
            best_primary = float(mean_hit)
            best_secondary = secondary_score
            best_params = dict(params)

    if best_params is None:
        return default_params, {"tuned": False, "reason": "no_successful_temporal_evaluations"}

    best_params["thread_count"] = thread_count
    return best_params, {
        "tuned": True,
        "cv_metric": "slot1_hit@1",
        "selection_metric": "slot1_hit@1",
        "selection_tie_break_metric": "average_precision",
        "cv_scores_by_params": cv_scores_by_params,
        "best_params": {
            "iterations": int(best_params["iterations"]),
            "learning_rate": float(best_params["learning_rate"]),
            "depth": int(best_params["depth"]),
            "l2_leaf_reg": float(best_params["l2_leaf_reg"]),
            "min_data_in_leaf": int(best_params["min_data_in_leaf"]),
            "auto_class_weights": best_params["auto_class_weights"],
        },
        "best_cv_score": float(best_primary),
        "best_average_precision": None if best_secondary == float("-inf") else float(best_secondary),
        "temporal_validation_windows": [
            {
                "cutoff_date": snap["cutoff_date"],
                "eval_end_date": snap["eval_end_date"],
            }
            for snap in snapshots
        ],
    }


def _tune_model_params(
    x: pd.DataFrame,
    y: pd.Series,
    cfg: dict,
    per_user: dict[str, dict],
    catalog_df: pd.DataFrame,
) -> tuple[dict, dict]:
    tune_cfg = cfg.get("slot1_catboost", {})
    cv_folds_cfg = int(tune_cfg.get("cv_folds", 3))
    thread_count = int(tune_cfg.get("thread_count", 1))
    param_grid = _build_tuning_grid(tune_cfg)
    tuning_objective = _normalize_tuning_objective(tune_cfg.get("tuning_objective", "average_precision"))

    class_counts = y.value_counts()
    min_class_count = int(class_counts.min()) if not class_counts.empty else 0
    cv_folds = max(2, min(cv_folds_cfg, min_class_count))
    if min_class_count < 2:
        return _default_catboost_params(thread_count), {"tuned": False, "reason": "insufficient_class_count_for_cv"}
    if tuning_objective == "slot1_hit@1":
        selected_params, tune_report = _tune_model_params_by_temporal_slot1_hit(
            per_user=per_user,
            catalog_df=catalog_df,
            cfg=cfg,
            param_grid=param_grid,
            thread_count=thread_count,
        )
        if bool(tune_report.get("tuned", False)):
            return selected_params, tune_report

        fallback_params, fallback_report = _tune_model_params_by_average_precision(
            x=x,
            y=y,
            param_grid=param_grid,
            cv_folds=cv_folds,
            thread_count=thread_count,
        )
        fallback_report["fallback_reason"] = tune_report.get("reason")
        fallback_report["requested_selection_metric"] = "slot1_hit@1"
        return fallback_params, fallback_report
    return _tune_model_params_by_average_precision(
        x=x,
        y=y,
        param_grid=param_grid,
        cv_folds=cv_folds,
        thread_count=thread_count,
    )


def train_slot1_catboost_model(
    per_user: dict[str, dict],
    cutoff: str,
    stats: dict,
    catalog_df: pd.DataFrame,
    cfg: dict,
) -> dict:
    if not CATBOOST_AVAILABLE:
        return {
            "enabled": False,
            "reason": "catboost_not_installed",
            "import_error": str(CATBOOST_IMPORT_ERROR) if CATBOOST_IMPORT_ERROR else "catboost import failed",
        }

    train_df = build_slot1_training_table(
        per_user=per_user,
        cutoff=cutoff,
        stats=stats,
        catalog_df=catalog_df,
        cfg=cfg,
    )
    if train_df.empty:
        return {"enabled": False, "reason": "no_training_rows"}

    y = train_df["label"].astype(int)
    if y.nunique() < 2:
        return {
            "enabled": False,
            "reason": "single_class_labels",
            "training_rows": int(len(train_df)),
            "positive_rate": float(y.mean()),
        }

    x = prepare_supervised_feature_frame(
        train_df,
        feature_columns=CATBOOST_FEATURE_COLUMNS,
        cat_feature_columns=CATBOOST_CAT_FEATURE_COLUMNS,
    )

    model_cfg = cfg.get("slot1_catboost", {})
    tune_enabled = bool(model_cfg.get("tune", False))
    selected_params = {
        "iterations": int(model_cfg.get("default_iterations", 300)),
        "learning_rate": float(model_cfg.get("default_learning_rate", 0.05)),
        "depth": int(model_cfg.get("default_depth", 5)),
        "l2_leaf_reg": float(model_cfg.get("default_l2_leaf_reg", 3.0)),
        "min_data_in_leaf": int(model_cfg.get("default_min_data_in_leaf", 1)),
        "auto_class_weights": _normalize_auto_class_weights(
            model_cfg.get("default_auto_class_weights", "Balanced")
        ),
        "thread_count": int(model_cfg.get("thread_count", 1)),
    }
    tune_report = {"tuned": False}
    if tune_enabled:
        selected_params, tune_report = _tune_model_params(
            x=x,
            y=y,
            cfg=cfg,
            per_user=per_user,
            catalog_df=catalog_df,
        )

    model = _build_model(
        feature_columns=CATBOOST_FEATURE_COLUMNS,
        cat_feature_columns=CATBOOST_CAT_FEATURE_COLUMNS,
        iterations=int(selected_params["iterations"]),
        learning_rate=float(selected_params["learning_rate"]),
        depth=int(selected_params["depth"]),
        l2_leaf_reg=float(selected_params["l2_leaf_reg"]),
        min_data_in_leaf=int(selected_params["min_data_in_leaf"]),
        auto_class_weights=selected_params["auto_class_weights"],
        thread_count=int(selected_params["thread_count"]),
    )
    model.fit(x, y)

    importances = model.get_feature_importance()
    feature_importance = dict(zip(CATBOOST_FEATURE_COLUMNS, np.asarray(importances).tolist()))

    return {
        "enabled": True,
        "model_name": "catboost_classifier",
        "model": model,
        "feature_columns": CATBOOST_FEATURE_COLUMNS,
        "cat_feature_columns": CATBOOST_CAT_FEATURE_COLUMNS,
        "training_rows": int(len(train_df)),
        "positive_rate": float(y.mean()),
        "feature_importance": {k: float(v) for k, v in feature_importance.items()},
        "iterations": int(selected_params["iterations"]),
        "learning_rate": float(selected_params["learning_rate"]),
        "depth": int(selected_params["depth"]),
        "l2_leaf_reg": float(selected_params["l2_leaf_reg"]),
        "min_data_in_leaf": int(selected_params["min_data_in_leaf"]),
        "auto_class_weights": selected_params["auto_class_weights"],
        "thread_count": int(selected_params["thread_count"]),
        "tree_count": int(getattr(model, "tree_count_", int(selected_params["iterations"]))),
        **tune_report,
    }
