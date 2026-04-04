from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.slot1 import _dedupe_buy_same_day, score_slot1_candidates

SLOT1_FEATURE_COLUMNS = [
    "days_since_last_buy",
    "mu_cycle_days",
    "overdue_ratio",
    "timing_fit",
    "support_strength",
    "recency_decay",
    "buy_days",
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
                    C=float(c_value),
                    penalty=penalty,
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


def _tune_model_params(x: pd.DataFrame, y: pd.Series, cfg: dict) -> tuple[dict, dict]:
    tune_cfg = cfg.get("slot1_logistic", {})
    cv_folds_cfg = int(tune_cfg.get("cv_folds", 3))
    param_grid = _build_tuning_grid(tune_cfg)

    # Need at least 2 positives/negatives per fold.
    class_counts = y.value_counts()
    min_class_count = int(class_counts.min()) if not class_counts.empty else 0
    cv_folds = max(2, min(cv_folds_cfg, min_class_count))
    if min_class_count < 2:
        return {
            "c_value": 1.0,
            "penalty": "l2",
            "solver": "liblinear",
            "class_weight": "balanced",
            "max_iter": 1000,
            "fit_intercept": True,
        }, {"tuned": False, "reason": "insufficient_class_count_for_cv"}
    if not param_grid:
        return {
            "c_value": 1.0,
            "penalty": "l2",
            "solver": "liblinear",
            "class_weight": "balanced",
            "max_iter": 1000,
            "fit_intercept": True,
        }, {"tuned": False, "reason": "no_valid_param_combinations"}

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    best_params: dict | None = None
    best_score = float("-inf")
    cv_scores_by_params: list[dict] = []

    for params in param_grid:
        pipe = _build_pipeline(
            c_value=float(params["c_value"]),
            penalty=params["penalty"],
            solver=str(params["solver"]),
            class_weight=params["class_weight"],
            max_iter=int(params["max_iter"]),
            fit_intercept=bool(params["fit_intercept"]),
        )
        scores = cross_val_score(pipe, x, y, cv=cv, scoring="average_precision")
        mean_score = float(np.mean(scores))
        cv_scores_by_params.append(
            {
                "params": {
                    "c_value": float(params["c_value"]),
                    "penalty": params["penalty"],
                    "solver": str(params["solver"]),
                    "class_weight": params["class_weight"],
                    "max_iter": int(params["max_iter"]),
                    "fit_intercept": bool(params["fit_intercept"]),
                },
                "score": mean_score,
            }
        )
        if mean_score > best_score:
            best_score = mean_score
            best_params = dict(params)

    if best_params is None:
        return {
            "c_value": 1.0,
            "penalty": "l2",
            "solver": "liblinear",
            "class_weight": "balanced",
            "max_iter": 1000,
            "fit_intercept": True,
        }, {"tuned": False, "reason": "no_successful_param_evaluations"}

    return best_params, {
        "tuned": True,
        "cv_folds": cv_folds,
        "cv_metric": "average_precision",
        "cv_scores_by_params": cv_scores_by_params,
        "best_params": {
            "c_value": float(best_params["c_value"]),
            "penalty": best_params["penalty"],
            "solver": str(best_params["solver"]),
            "class_weight": best_params["class_weight"],
            "max_iter": int(best_params["max_iter"]),
            "fit_intercept": bool(best_params["fit_intercept"]),
        },
        "best_cv_score": float(best_score),
    }


def train_slot1_logistic_model(
    per_user: dict[str, dict],
    cutoff: str,
    stats: dict,
    catalog_df: pd.DataFrame,
    cfg: dict,
) -> dict:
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

    x = prepare_supervised_feature_frame(train_df, SLOT1_FEATURE_COLUMNS)
    tune_cfg = cfg.get("slot1_logistic", {})
    tune_enabled = bool(tune_cfg.get("tune", False))
    selected_params = {
        "c_value": float(tune_cfg.get("default_c", 1.0)),
        "penalty": tune_cfg.get("default_penalty", "l2"),
        "solver": str(tune_cfg.get("default_solver", "liblinear")),
        "class_weight": _normalize_class_weight(tune_cfg.get("default_class_weight", "balanced")),
        "max_iter": int(tune_cfg.get("default_max_iter", 1000)),
        "fit_intercept": bool(tune_cfg.get("default_fit_intercept", True)),
    }
    tune_report = {"tuned": False}
    if tune_enabled:
        selected_params, tune_report = _tune_model_params(x, y, cfg)

    model = _build_pipeline(
        c_value=float(selected_params["c_value"]),
        penalty=selected_params["penalty"],
        solver=str(selected_params["solver"]),
        class_weight=selected_params["class_weight"],
        max_iter=int(selected_params["max_iter"]),
        fit_intercept=bool(selected_params["fit_intercept"]),
    )
    model.fit(x, y)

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
        "positive_rate": float(y.mean()),
        "coef_by_feature": {k: float(v) for k, v in coef.items()},
        "intercept": intercept_value,
        "c_value": float(selected_params["c_value"]),
        "penalty": selected_params["penalty"],
        "solver": str(selected_params["solver"]),
        "class_weight": selected_params["class_weight"],
        "max_iter": int(selected_params["max_iter"]),
        "fit_intercept": bool(selected_params["fit_intercept"]),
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
