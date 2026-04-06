from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.eval import eval_slot1
from src.rolling_windows import build_forward_chaining_folds
from src.slot1 import score_slot1_candidates, select_slot1
from src.slot1_temporal import (
    build_slot1_rolling_snapshots,
    combine_snapshot_training_tables,
    resolve_slot1_temporal_cfg,
)
from src.slot1_training import (
    SLOT1_FEATURE_COLUMNS,
    prepare_supervised_feature_frame,
)


def _normalize_class_weight(value: object) -> str | dict | None:
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {"none", "null"}:
        return None
    return value  # type: ignore[return-value]


def _build_pipeline(
    c_value: float,
    penalty: str | None = "l2",
    solver: str = "liblinear",
    class_weight: str | dict | None = "balanced",
    max_iter: int = 1000,
    fit_intercept: bool = True,
) -> Pipeline:
    penalty_normalized: str | None
    if isinstance(penalty, str) and penalty.lower() in {"none", "null"}:
        penalty_normalized = None
    else:
        penalty_normalized = penalty

    if penalty_normalized is None:
        c_resolved = np.inf
        l1_ratio = 0.0
    elif str(penalty_normalized).lower() == "l2":
        c_resolved = float(c_value)
        l1_ratio = 0.0
    elif str(penalty_normalized).lower() == "l1":
        c_resolved = float(c_value)
        l1_ratio = 1.0
    else:
        raise ValueError(f"Unsupported logistic penalty: {penalty_normalized!r}")

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=int(max_iter),
                    class_weight=_normalize_class_weight(class_weight),
                    solver=str(solver),
                    random_state=42,
                    C=float(c_resolved),
                    l1_ratio=float(l1_ratio),
                    fit_intercept=bool(fit_intercept),
                ),
            ),
        ]
    )


def _is_valid_solver_penalty_combo(solver: str, penalty: str | None) -> bool:
    allowed = {
        "liblinear": {"l1", "l2"},
        "lbfgs": {"l2", None},
        "newton-cg": {"l2", None},
        "newton-cholesky": {"l2", None},
        "sag": {"l2", None},
        "saga": {"l1", "l2", None},
    }
    return penalty in allowed.get(str(solver), set())


def _build_tuning_grid(tune_cfg: dict) -> list[dict]:
    c_values = tune_cfg.get("c_values", [0.01, 0.1, 1.0, 3.0, 10.0])
    penalties = tune_cfg.get("penalties", ["l2"])
    solvers = tune_cfg.get("solvers", ["liblinear"])
    class_weight_options = tune_cfg.get("class_weight_options", ["balanced"])
    max_iter_values = tune_cfg.get("max_iter_values", [1000])
    fit_intercept_options = tune_cfg.get("fit_intercept_options", [True])

    if not isinstance(c_values, list):
        c_values = [c_values]
    if not isinstance(penalties, list):
        penalties = [penalties]
    if not isinstance(solvers, list):
        solvers = [solvers]
    if not isinstance(class_weight_options, list):
        class_weight_options = [class_weight_options]
    if not isinstance(max_iter_values, list):
        max_iter_values = [max_iter_values]
    if not isinstance(fit_intercept_options, list):
        fit_intercept_options = [fit_intercept_options]

    raw_grid = ParameterGrid(
        {
            "c_value": c_values,
            "penalty": penalties,
            "solver": solvers,
            "class_weight": class_weight_options,
            "max_iter": max_iter_values,
            "fit_intercept": fit_intercept_options,
        }
    )
    grid: list[dict] = []
    for params in raw_grid:
        penalty = params["penalty"]
        if isinstance(penalty, str) and penalty.lower() in {"none", "null"}:
            penalty = None
        solver = str(params["solver"])
        if not _is_valid_solver_penalty_combo(solver, penalty):
            continue
        params = dict(params)
        params["penalty"] = penalty
        params["solver"] = solver
        params["c_value"] = float(params["c_value"])
        params["max_iter"] = int(params["max_iter"])
        params["fit_intercept"] = bool(params["fit_intercept"])
        params["class_weight"] = _normalize_class_weight(params["class_weight"])
        grid.append(params)
    return grid


def _default_logistic_params(model_cfg: dict) -> dict:
    return {
        "c_value": float(model_cfg.get("default_c", 1.0)),
        "penalty": model_cfg.get("default_penalty", "l2"),
        "solver": str(model_cfg.get("default_solver", "liblinear")),
        "class_weight": _normalize_class_weight(model_cfg.get("default_class_weight", "balanced")),
        "max_iter": int(model_cfg.get("default_max_iter", 1000)),
        "fit_intercept": bool(model_cfg.get("default_fit_intercept", True)),
    }


def _params_for_report(params: dict) -> dict:
    return {
        "c_value": float(params["c_value"]),
        "penalty": params["penalty"],
        "solver": str(params["solver"]),
        "class_weight": params["class_weight"],
        "max_iter": int(params["max_iter"]),
        "fit_intercept": bool(params["fit_intercept"]),
    }


def _safe_average_precision(y_true: pd.Series, probs: np.ndarray) -> float | None:
    if pd.Series(y_true).nunique() < 2:
        return None
    return float(average_precision_score(y_true, probs))


def _mean_or_none(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return float(np.mean(present))


def _std_or_none(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return float(np.std(present))


def _train_model_for_params(train_df: pd.DataFrame, params: dict) -> tuple[Pipeline, pd.Series]:
    y_train = train_df["label"].astype(int)
    x_train = prepare_supervised_feature_frame(train_df, SLOT1_FEATURE_COLUMNS)
    model = _build_pipeline(
        c_value=float(params["c_value"]),
        penalty=params["penalty"],
        solver=str(params["solver"]),
        class_weight=params["class_weight"],
        max_iter=int(params["max_iter"]),
        fit_intercept=bool(params["fit_intercept"]),
    )
    model.fit(x_train, y_train)
    return model, y_train


def _evaluate_param_set_on_temporal_folds(
    folds: list[dict],
    catalog_df: pd.DataFrame,
    cfg: dict,
    params: dict,
    stability_lambda: float,
) -> dict:
    fold_metrics: list[dict] = []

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
            x_valid = prepare_supervised_feature_frame(validation_df, SLOT1_FEATURE_COLUMNS)
            valid_probs = model.predict_proba(x_valid)[:, 1]
            valid_ap = _safe_average_precision(validation_df["label"].astype(int), valid_probs)

        model_bundle = {
            "enabled": True,
            "model": model,
            "feature_columns": SLOT1_FEATURE_COLUMNS,
            "cat_feature_columns": [],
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


def _select_best_param_evaluation(evaluations: list[dict]) -> dict | None:
    best_evaluation: dict | None = None
    best_adjusted = float("-inf")
    best_primary = float("-inf")
    best_secondary = float("-inf")

    for evaluation in evaluations:
        adjusted = evaluation.get("stability_adjusted_score")
        primary = evaluation.get("mean_slot1_hit@1", evaluation.get("slot1_hit@1"))
        if adjusted is None or primary is None:
            continue
        adjusted_score = float(adjusted)
        if primary is None:
            continue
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
    temporal_cfg: dict,
    horizon_days: int,
    param_grid: list[dict],
    default_params: dict,
    tune_enabled: bool,
    stability_lambda: float,
) -> dict:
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

    evaluations: list[dict] = []
    for raw_params in evaluation_grid:
        params = dict(raw_params)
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
    temporal_cfg: dict,
    model_cfg: dict,
) -> dict:
    default_params = _default_logistic_params(model_cfg)
    param_grid = _build_tuning_grid(model_cfg)
    tune_enabled = bool(model_cfg.get("tune", False))
    stability_lambda = float(temporal_cfg.get("stability_lambda", 0.0))

    horizons: list[dict] = []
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

    recommended: dict | None = None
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


def train_slot1_logistic_model(
    per_user: dict[str, dict],
    cutoff: str,
    stats: dict,
    catalog_df: pd.DataFrame,
    cfg: dict,
) -> dict:
    del stats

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

    model_cfg = cfg.get("slot1_logistic", {})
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

    default_params = _default_logistic_params(model_cfg)
    selected_params = dict(default_params)
    tune_report: dict = {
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

    clf = model.named_steps["clf"]
    coef = dict(zip(SLOT1_FEATURE_COLUMNS, clf.coef_[0].tolist()))
    intercept_raw = clf.intercept_
    if isinstance(intercept_raw, np.ndarray):
        intercept_value = float(intercept_raw[0]) if intercept_raw.size > 0 else 0.0
    else:
        intercept_value = float(intercept_raw)

    return {
        "enabled": True,
        "model_name": "logistic_regression",
        "model": model,
        "feature_columns": SLOT1_FEATURE_COLUMNS,
        "training_rows": int(len(train_df)),
        "positive_rate": float(fitted_y_train.mean()),
        "training_snapshot_count": int(len(final_training_snapshots)),
        "training_snapshot_dates": [snapshot["cutoff_date"] for snapshot in final_training_snapshots],
        "coef_by_feature": {k: float(v) for k, v in coef.items()},
        "intercept": intercept_value,
        "c_value": float(selected_params["c_value"]),
        "penalty": selected_params["penalty"],
        "solver": str(selected_params["solver"]),
        "class_weight": selected_params["class_weight"],
        "max_iter": int(selected_params["max_iter"]),
        "fit_intercept": bool(selected_params["fit_intercept"]),
        "slot1_horizon_days": configured_horizon_days,
        "slot1_eval_end_date": temporal_cfg["slot1_eval_end_date"],
        "configured_horizon_days": configured_horizon_days,
        "recommended_horizon_days": int(horizon_report["recommended_horizon_days"]),
        "horizon_report": horizon_report,
        **tune_report,
    }


def score_slot1_candidates_with_model(scored_df: pd.DataFrame, model_bundle: dict | None) -> pd.DataFrame:
    if scored_df.empty or not model_bundle or not bool(model_bundle.get("enabled", False)):
        return scored_df

    model = model_bundle.get("model")
    if model is None:
        return scored_df

    feature_columns = model_bundle.get("feature_columns", SLOT1_FEATURE_COLUMNS)
    cat_feature_columns = model_bundle.get("cat_feature_columns", [])
    x = prepare_supervised_feature_frame(
        scored_df,
        feature_columns=feature_columns,
        cat_feature_columns=cat_feature_columns,
    )
    probs = model.predict_proba(x)[:, 1]

    rescored = scored_df.copy()
    rescored["heuristic_prob"] = rescored["prob"]
    rescored["prob"] = probs.astype(float)
    rescored = rescored.sort_values(["prob", "due_freq_score"], ascending=False).reset_index(drop=True)
    return rescored
