from __future__ import annotations

"""
CatBoost training path for Slot-1 repurchase ranking.

Design intent:
- Reuse the same slot-1 candidate table built by heuristic features.
- Train with rolling historical snapshots and forward-chaining validation.
- Tune by temporal `slot1_hit@1` (tie-break: average precision).
- Keep inference wiring consistent with logistic by rescoring candidate `prob`.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid

from src.eval import eval_slot1
from src.rolling_windows import build_forward_chaining_folds
from src.slot1 import score_slot1_candidates, select_slot1
from src.slot1_logistic import score_slot1_candidates_with_model
from src.slot1_temporal import build_slot1_rolling_snapshots, combine_snapshot_training_tables, resolve_slot1_temporal_cfg
from src.slot1_training import SLOT1_FEATURE_COLUMNS, prepare_supervised_feature_frame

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
    """Normalize config values for CatBoost `auto_class_weights`."""
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {"none", "null"}:
        return None
    return str(value)


def _cat_feature_indices(feature_columns: list[str], cat_feature_columns: list[str]) -> list[int]:
    """Resolve categorical column names to positional indices expected by CatBoost."""
    return [feature_columns.index(column) for column in cat_feature_columns if column in feature_columns]


def _safe_average_precision(y_true: pd.Series, probs: np.ndarray) -> float | None:
    """Compute AP only when both classes are present; otherwise return None."""
    if pd.Series(y_true).nunique() < 2:
        return None
    return float(average_precision_score(y_true, probs))


def _mean_or_none(values: list[float | None]) -> float | None:
    """Mean over non-null values; preserve None when nothing is available."""
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return float(np.mean(present))


def _std_or_none(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return float(np.std(present))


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
    """Instantiate a deterministic CatBoost classifier for binary slot-1 labels."""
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


def _build_tuning_grid(model_cfg: dict) -> list[dict[str, Any]]:
    """Build a Cartesian parameter grid from `slot1_catboost` config lists."""
    iterations_values = model_cfg.get("iterations_values", [150, 300])
    learning_rate_values = model_cfg.get("learning_rate_values", [0.03, 0.1])
    depth_values = model_cfg.get("depth_values", [4, 6])
    l2_leaf_reg_values = model_cfg.get("l2_leaf_reg_values", [1.0, 3.0])
    min_data_in_leaf_values = model_cfg.get("min_data_in_leaf_values", [1, 5])
    auto_class_weights_options = model_cfg.get("auto_class_weights_options", ["Balanced"])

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

    grid: list[dict[str, Any]] = []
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


def _default_catboost_params(thread_count: int, model_cfg: dict) -> dict[str, Any]:
    """Fallback params used when tuning is disabled or yields no successful fold."""
    return {
        "iterations": int(model_cfg.get("default_iterations", 300)),
        "learning_rate": float(model_cfg.get("default_learning_rate", 0.05)),
        "depth": int(model_cfg.get("default_depth", 5)),
        "l2_leaf_reg": float(model_cfg.get("default_l2_leaf_reg", 3.0)),
        "min_data_in_leaf": int(model_cfg.get("default_min_data_in_leaf", 1)),
        "auto_class_weights": _normalize_auto_class_weights(model_cfg.get("default_auto_class_weights", "Balanced")),
        "thread_count": int(thread_count),
    }


def _params_for_report(params: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe normalized param dictionary for artifacts."""
    return {
        "iterations": int(params["iterations"]),
        "learning_rate": float(params["learning_rate"]),
        "depth": int(params["depth"]),
        "l2_leaf_reg": float(params["l2_leaf_reg"]),
        "min_data_in_leaf": int(params["min_data_in_leaf"]),
        "auto_class_weights": params["auto_class_weights"],
    }


def _train_model_for_params(train_df: pd.DataFrame, params: dict[str, Any]) -> tuple[Any, pd.Series]:
    """Train one CatBoost model for a provided training table and param set."""
    y_train = train_df["label"].astype(int)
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
        thread_count=int(params["thread_count"]),
    )
    model.fit(x_train, y_train)
    return model, y_train


def _evaluate_param_set_on_temporal_folds(
    folds: list[dict[str, Any]],
    catalog_df: pd.DataFrame,
    cfg: dict,
    params: dict[str, Any],
    stability_lambda: float,
) -> dict[str, Any]:
    """
    Evaluate one hyperparameter set across forward-chaining folds.

    Fold scoring combines:
    - ranking quality of raw probabilities (average precision),
    - real slot-1 decision quality after full inference path (`slot1_hit@1`).
    """
    fold_metrics: list[dict[str, Any]] = []

    for fold in folds:
        train_df = combine_snapshot_training_tables(
            snapshots=fold["train_snapshots"],
            fold_id=fold["fold_id"],
            fold_role="train",
        )
        validation_df = combine_snapshot_training_tables(
            snapshots=[fold["validation_snapshot"]],
            fold_id=fold["fold_id"],
            fold_role="validation",
        )
        y_train = train_df["label"].astype(int) if not train_df.empty else pd.Series(dtype=int)
        if train_df.empty or y_train.nunique() < 2:
            fold_metrics.append(
                {
                    "fold_id": fold["fold_id"],
                    "validation_cutoff_date": fold["validation_cutoff_date"],
                    "label_end_date": fold["label_end_date"],
                    "slot1_hit@1": None,
                    "average_precision": None,
                    "train_rows": int(len(train_df)),
                    "validation_rows": int(len(validation_df)),
                    "train_snapshot_count": int(len(fold["train_snapshots"])),
                    "validation_snapshot_count": 1,
                    "reason": "insufficient_binary_training_data",
                }
            )
            continue

        model, fitted_y_train = _train_model_for_params(train_df, params)
        valid_ap: float | None = None
        if not validation_df.empty:
            x_valid = prepare_supervised_feature_frame(
                validation_df,
                feature_columns=CATBOOST_FEATURE_COLUMNS,
                cat_feature_columns=CATBOOST_CAT_FEATURE_COLUMNS,
            )
            valid_probs = model.predict_proba(x_valid)[:, 1]
            valid_ap = _safe_average_precision(validation_df["label"].astype(int), valid_probs)

        # Reuse the shared inference rescoring path so validation mirrors production behavior.
        model_bundle = {
            "enabled": True,
            "model": model,
            "feature_columns": CATBOOST_FEATURE_COLUMNS,
            "cat_feature_columns": CATBOOST_CAT_FEATURE_COLUMNS,
        }
        user_hits: list[float] = []
        validation_snapshot = fold["validation_snapshot"]
        ref_date = pd.to_datetime(validation_snapshot["cutoff_date"])
        for user_id, user_data in validation_snapshot["per_user"].items():
            scored = score_slot1_candidates(
                user_id=user_id,
                user_train_df=user_data.get("train", pd.DataFrame()),
                ref_date=ref_date,
                stats=validation_snapshot["stats"],
                catalog_df=catalog_df,
                cfg=cfg,
            )
            rescored = score_slot1_candidates_with_model(scored, model_bundle)
            pick = select_slot1(rescored, cfg)
            slot1_metrics = eval_slot1(pick["item_id"], user_data.get("eval", pd.DataFrame()))
            user_hits.append(float(slot1_metrics["slot1_hit@1"]))

        mean_hit = float(np.mean(user_hits)) if user_hits else 0.0
        fold_metrics.append(
            {
                "fold_id": fold["fold_id"],
                "validation_cutoff_date": fold["validation_cutoff_date"],
                "label_end_date": fold["label_end_date"],
                "slot1_hit@1": mean_hit,
                "average_precision": valid_ap,
                "train_rows": int(len(train_df)),
                "validation_rows": int(len(validation_df)),
                "train_snapshot_count": int(len(fold["train_snapshots"])),
                "validation_snapshot_count": 1,
                "train_positive_rate": float(fitted_y_train.mean()),
                "validation_positive_rate": float(validation_df["label"].astype(int).mean()) if not validation_df.empty else 0.0,
            }
        )

    mean_hit = _mean_or_none([metric["slot1_hit@1"] for metric in fold_metrics])
    mean_ap = _mean_or_none([metric["average_precision"] for metric in fold_metrics])
    std_hit = _std_or_none([metric["slot1_hit@1"] for metric in fold_metrics])
    stability_adjusted_score = (
        (float(mean_hit) - float(stability_lambda) * float(std_hit))
        if mean_hit is not None and std_hit is not None
        else None
    )
    return {
        "params": _params_for_report(params),
        "score": mean_hit,
        "selection_metric": "slot1_hit@1",
        "mean_slot1_hit@1": mean_hit,
        "slot1_hit@1": mean_hit,
        "std_slot1_hit@1": std_hit,
        "stability_lambda": float(stability_lambda),
        "stability_adjusted_score": stability_adjusted_score,
        "average_precision": mean_ap,
        "fold_metrics": fold_metrics,
    }


def _select_best_param_evaluation(
    evaluations: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Select params by adjusted stability score, mean hit, then average precision."""
    best_evaluation: dict[str, Any] | None = None
    best_adjusted = float("-inf")
    best_primary = float("-inf")
    best_secondary = float("-inf")

    for evaluation in evaluations:
        adjusted = evaluation.get("stability_adjusted_score")
        primary = evaluation.get("mean_slot1_hit@1", evaluation.get("slot1_hit@1"))
        if adjusted is None or primary is None:
            continue
        adjusted_score = float(adjusted)
        secondary = evaluation.get("average_precision")
        secondary_score = float(secondary) if secondary is not None else float("-inf")
        if (adjusted_score > best_adjusted) or (
            np.isclose(adjusted_score, best_adjusted) and float(primary) > best_primary
        ) or (
            np.isclose(adjusted_score, best_adjusted)
            and np.isclose(float(primary), best_primary)
            and secondary_score > best_secondary
        ):
            best_adjusted = adjusted_score
            best_primary = float(primary)
            best_secondary = secondary_score
            best_evaluation = evaluation

    return best_evaluation


def _evaluate_horizon(
    per_user: dict[str, dict],
    catalog_df: pd.DataFrame,
    cfg: dict,
    temporal_cfg: dict[str, Any],
    horizon_days: int,
    param_grid: list[dict[str, Any]],
    default_params: dict[str, Any],
    tune_enabled: bool,
    stability_lambda: float,
) -> dict[str, Any]:
    """Run tuning/evaluation for one label horizon over temporal snapshots."""
    snapshots = build_slot1_rolling_snapshots(
        per_user=per_user,
        catalog_df=catalog_df,
        cfg=cfg,
        final_cutoff=temporal_cfg["final_cutoff_date"],
        final_eval_end=temporal_cfg["final_eval_end_date"],
        horizon_days=horizon_days,
    )
    folds = build_forward_chaining_folds(
        snapshots=snapshots,
        validation_start_date=temporal_cfg["validation_start_date"],
    )

    evaluation_grid = param_grid if tune_enabled and param_grid else [_params_for_report(default_params)]
    if not tune_enabled:
        evaluation_grid = [_params_for_report(default_params)]

    evaluations: list[dict[str, Any]] = []
    for raw_params in evaluation_grid:
        params = dict(raw_params)
        params["thread_count"] = int(default_params["thread_count"])
        evaluation = _evaluate_param_set_on_temporal_folds(
            folds=folds,
            catalog_df=catalog_df,
            cfg=cfg,
            params=params,
            stability_lambda=stability_lambda,
        )
        evaluations.append(evaluation)

    best_evaluation = _select_best_param_evaluation(evaluations)
    if best_evaluation is None:
        return {
            "horizon_days": int(horizon_days),
            "tuned": bool(tune_enabled),
            "reason": "no_successful_temporal_evaluations",
            "selection_metric": temporal_cfg["selection_metric"],
            "selection_tie_break_metric": temporal_cfg["tie_break_metric"],
            "stability_lambda": float(stability_lambda),
            "snapshot_count": int(len(snapshots)),
            "snapshot_dates": [snapshot["cutoff_date"] for snapshot in snapshots],
            "validation_fold_count": int(len(folds)),
            "cv_scores_by_params": evaluations,
            "selected_params": _params_for_report(default_params),
            "best_cv_score": None,
            "best_slot1_hit_std": None,
            "best_stability_adjusted_score": None,
            "best_average_precision": None,
            "fold_metrics": [],
            "training_snapshot_dates": [snapshot["cutoff_date"] for snapshot in snapshots],
        }

    return {
        "horizon_days": int(horizon_days),
        "tuned": bool(tune_enabled),
        "selection_metric": temporal_cfg["selection_metric"],
        "selection_tie_break_metric": temporal_cfg["tie_break_metric"],
        "stability_lambda": float(stability_lambda),
        "snapshot_count": int(len(snapshots)),
        "snapshot_dates": [snapshot["cutoff_date"] for snapshot in snapshots],
        "validation_fold_count": int(len(folds)),
        "cv_scores_by_params": evaluations,
        "selected_params": best_evaluation["params"],
        "best_cv_score": best_evaluation["slot1_hit@1"],
        "best_slot1_hit_std": best_evaluation.get("std_slot1_hit@1"),
        "best_stability_adjusted_score": best_evaluation.get("stability_adjusted_score"),
        "best_average_precision": best_evaluation["average_precision"],
        "fold_metrics": best_evaluation["fold_metrics"],
        "training_snapshot_dates": [snapshot["cutoff_date"] for snapshot in snapshots],
    }


def _build_horizon_report(
    per_user: dict[str, dict],
    catalog_df: pd.DataFrame,
    cfg: dict,
    temporal_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compare horizon candidates (e.g., 21 vs 28 days) and recommend one."""
    thread_count = int(model_cfg.get("thread_count", 1))
    default_params = _default_catboost_params(thread_count=thread_count, model_cfg=model_cfg)
    param_grid = _build_tuning_grid(model_cfg)
    tune_enabled = bool(model_cfg.get("tune", False))
    stability_lambda = float(temporal_cfg.get("stability_lambda", 0.0))

    horizons: list[dict[str, Any]] = []
    for horizon_days in temporal_cfg["horizon_grid_days"]:
        horizon_result = _evaluate_horizon(
            per_user=per_user,
            catalog_df=catalog_df,
            cfg=cfg,
            temporal_cfg=temporal_cfg,
            horizon_days=int(horizon_days),
            param_grid=param_grid,
            default_params=default_params,
            tune_enabled=tune_enabled,
            stability_lambda=stability_lambda,
        )
        horizons.append(horizon_result)

    recommended: dict[str, Any] | None = None
    best_adjusted = float("-inf")
    best_primary = float("-inf")
    best_secondary = float("-inf")
    for horizon in horizons:
        adjusted = horizon.get("best_stability_adjusted_score")
        primary = horizon.get("best_cv_score")
        if adjusted is None or primary is None:
            continue
        adjusted_score = float(adjusted)
        secondary = horizon.get("best_average_precision")
        secondary_score = float(secondary) if secondary is not None else float("-inf")
        if (adjusted_score > best_adjusted) or (
            np.isclose(adjusted_score, best_adjusted) and float(primary) > best_primary
        ) or (
            np.isclose(adjusted_score, best_adjusted)
            and np.isclose(float(primary), best_primary)
            and secondary_score > best_secondary
        ):
            best_adjusted = adjusted_score
            best_primary = float(primary)
            best_secondary = secondary_score
            recommended = horizon

    recommended_horizon_days = (
        int(recommended["horizon_days"])
        if recommended is not None
        else int(temporal_cfg["label_horizon_days"])
    )

    return {
        "configured_horizon_days": int(temporal_cfg["label_horizon_days"]),
        "recommended_horizon_days": recommended_horizon_days,
        "selection_metric": temporal_cfg["selection_metric"],
        "tie_break_metric": temporal_cfg["tie_break_metric"],
        "stability_lambda": float(stability_lambda),
        "candidate_pool": temporal_cfg["candidate_pool"],
        "snapshot_cadence": temporal_cfg["snapshot_cadence"],
        "snapshot_start_date": temporal_cfg["snapshot_start_date"],
        "validation_start_date": temporal_cfg["validation_start_date"],
        "final_holdout_start_date": temporal_cfg["final_cutoff_date"],
        "final_holdout_end_date": temporal_cfg["final_eval_end_date"],
        "slot1_eval_end_date": temporal_cfg["slot1_eval_end_date"],
        "label_window_semantics": temporal_cfg["label_window_semantics"],
        "cv_strategy": "forward_chaining_time_series",
        "horizons": horizons,
    }


def train_slot1_catboost_model(
    per_user: dict[str, dict],
    cutoff: str,
    stats: dict,
    catalog_df: pd.DataFrame,
    cfg: dict,
) -> dict[str, Any]:
    """
    Train the slot-1 CatBoost model and return a rich model bundle.

    Notes:
    - Training uses only snapshots whose label windows end before final holdout.
    - Horizon tuning is reported separately; final fit uses configured horizon.
    - Returned payload is artifact-friendly and consumed by the main pipeline.
    """
    del stats

    if not CATBOOST_AVAILABLE:
        return {
            "enabled": False,
            "reason": "catboost_not_installed",
            "import_error": str(CATBOOST_IMPORT_ERROR) if CATBOOST_IMPORT_ERROR else "catboost import failed",
        }

    split_cfg = cfg.get("split", {})
    if not isinstance(split_cfg, dict):
        split_cfg = {}
    raw_rolling_cfg = cfg.get("rolling_windows", {})
    if not isinstance(raw_rolling_cfg, dict) or not raw_rolling_cfg:
        legacy_cfg = cfg.get("slot1_supervised", {})
        raw_rolling_cfg = legacy_cfg if isinstance(legacy_cfg, dict) else {}
    fallback_horizon_days = int(raw_rolling_cfg.get("label_horizon_days", 28))
    final_eval_end = str(
        split_cfg.get(
            "eval_end_date",
            (pd.to_datetime(cutoff) + pd.Timedelta(days=fallback_horizon_days)).strftime("%Y-%m-%d"),
        )
    )
    temporal_cfg = resolve_slot1_temporal_cfg(cfg, final_cutoff=cutoff, final_eval_end=final_eval_end)

    model_cfg = cfg.get("slot1_catboost", {})
    if not isinstance(model_cfg, dict):
        model_cfg = {}
    horizon_report = _build_horizon_report(
        per_user=per_user,
        catalog_df=catalog_df,
        cfg=cfg,
        temporal_cfg=temporal_cfg,
        model_cfg=model_cfg,
    )

    configured_horizon_days = int(temporal_cfg["label_horizon_days"])
    configured_horizon_report = next(
        (
            horizon
            for horizon in horizon_report["horizons"]
            if int(horizon["horizon_days"]) == configured_horizon_days
        ),
        None,
    )

    thread_count = int(model_cfg.get("thread_count", 1))
    default_params = _default_catboost_params(thread_count=thread_count, model_cfg=model_cfg)
    selected_params = dict(default_params)
    tune_report: dict[str, Any] = {
        "tuned": bool(model_cfg.get("tune", False)),
        "selection_metric": temporal_cfg["selection_metric"],
        "selection_tie_break_metric": temporal_cfg["tie_break_metric"],
        "stability_lambda": float(temporal_cfg.get("stability_lambda", 0.0)),
        "reason": "using_default_params",
        "cv_scores_by_params": [],
        "best_cv_score": None,
        "best_slot1_hit_std": None,
        "best_stability_adjusted_score": None,
        "best_average_precision": None,
        "fold_metrics": [],
    }
    if configured_horizon_report is not None:
        selected_params.update(configured_horizon_report.get("selected_params", {}))
        selected_params["thread_count"] = thread_count
        tune_report = {
                "tuned": bool(configured_horizon_report.get("tuned", False)),
                "selection_metric": configured_horizon_report.get("selection_metric", temporal_cfg["selection_metric"]),
                "selection_tie_break_metric": configured_horizon_report.get(
                    "selection_tie_break_metric",
                    temporal_cfg["tie_break_metric"],
                ),
            "stability_lambda": configured_horizon_report.get(
                "stability_lambda",
                float(temporal_cfg.get("stability_lambda", 0.0)),
            ),
            "reason": configured_horizon_report.get("reason"),
            "cv_scores_by_params": configured_horizon_report.get("cv_scores_by_params", []),
            "best_cv_score": configured_horizon_report.get("best_cv_score"),
            "best_slot1_hit_std": configured_horizon_report.get("best_slot1_hit_std"),
            "best_stability_adjusted_score": configured_horizon_report.get("best_stability_adjusted_score"),
            "best_average_precision": configured_horizon_report.get("best_average_precision"),
            "fold_metrics": configured_horizon_report.get("fold_metrics", []),
        }

    # Final fit is intentionally restricted to pre-holdout snapshots for leakage safety.
    final_training_snapshots = build_slot1_rolling_snapshots(
        per_user=per_user,
        catalog_df=catalog_df,
        cfg=cfg,
        final_cutoff=cutoff,
        final_eval_end=final_eval_end,
        horizon_days=configured_horizon_days,
    )
    train_df = combine_snapshot_training_tables(
        snapshots=final_training_snapshots,
        fold_id="final_fit",
        fold_role="train",
    )
    if train_df.empty:
        return {
            "enabled": False,
            "reason": "no_training_rows",
            "configured_horizon_days": configured_horizon_days,
            "recommended_horizon_days": int(horizon_report["recommended_horizon_days"]),
            "slot1_horizon_days": configured_horizon_days,
            "slot1_eval_end_date": temporal_cfg["slot1_eval_end_date"],
            "horizon_report": horizon_report,
        }

    y_train = train_df["label"].astype(int)
    if y_train.nunique() < 2:
        return {
            "enabled": False,
            "reason": "single_class_labels",
            "training_rows": int(len(train_df)),
            "positive_rate": float(y_train.mean()),
            "configured_horizon_days": configured_horizon_days,
            "recommended_horizon_days": int(horizon_report["recommended_horizon_days"]),
            "slot1_horizon_days": configured_horizon_days,
            "slot1_eval_end_date": temporal_cfg["slot1_eval_end_date"],
            "horizon_report": horizon_report,
        }

    model, fitted_y_train = _train_model_for_params(train_df, selected_params)
    importances = model.get_feature_importance()
    feature_importance = dict(zip(CATBOOST_FEATURE_COLUMNS, np.asarray(importances).tolist()))

    return {
        "enabled": True,
        "model_name": "catboost_classifier",
        "model": model,
        "feature_columns": CATBOOST_FEATURE_COLUMNS,
        "cat_feature_columns": CATBOOST_CAT_FEATURE_COLUMNS,
        "training_rows": int(len(train_df)),
        "positive_rate": float(fitted_y_train.mean()),
        "training_snapshot_count": int(len(final_training_snapshots)),
        "training_snapshot_dates": [snapshot["cutoff_date"] for snapshot in final_training_snapshots],
        "feature_importance": {key: float(value) for key, value in feature_importance.items()},
        "iterations": int(selected_params["iterations"]),
        "learning_rate": float(selected_params["learning_rate"]),
        "depth": int(selected_params["depth"]),
        "l2_leaf_reg": float(selected_params["l2_leaf_reg"]),
        "min_data_in_leaf": int(selected_params["min_data_in_leaf"]),
        "auto_class_weights": selected_params["auto_class_weights"],
        "thread_count": int(selected_params["thread_count"]),
        "tree_count": int(getattr(model, "tree_count_", int(selected_params["iterations"]))),
        "slot1_horizon_days": configured_horizon_days,
        "slot1_eval_end_date": temporal_cfg["slot1_eval_end_date"],
        "configured_horizon_days": configured_horizon_days,
        "recommended_horizon_days": int(horizon_report["recommended_horizon_days"]),
        "horizon_report": horizon_report,
        **tune_report,
    }
