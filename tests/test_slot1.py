import unittest
from pathlib import Path

import pandas as pd

from src.eval import split_train_eval
from src.rolling_windows import build_forward_chaining_folds, build_rolling_window_snapshots, resolve_rolling_windows_cfg
from src.slot1_catboost import CATBOOST_AVAILABLE, _select_best_param_evaluation as select_best_catboost_eval, train_slot1_catboost_model
from src.slot1 import build_slot1_stats, score_slot1_candidates
from src.slot1_logistic import (
    _select_best_param_evaluation as select_best_logistic_eval,
    score_slot1_candidates_with_model,
    train_slot1_logistic_model,
)
from src.slot1_temporal import build_slot1_rolling_snapshots
from src.slot1_training import build_slot1_training_table


class Slot1Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = pd.DataFrame(
            [
                {"item_id": 1001, "category_id": 10},
                {"item_id": 1002, "category_id": 10},
                {"item_id": 2001, "category_id": 20},
            ]
        )

    def test_duplicate_same_day_and_positive_gap_only(self) -> None:
        u1 = pd.DataFrame(
            [
                {"user_id": "user1", "date": "2024-01-01", "type": "buy", "item_id": 1001},
                {"user_id": "user1", "date": "2024-01-01", "type": "buy", "item_id": 1001},
                {"user_id": "user1", "date": "2024-01-10", "type": "buy", "item_id": 1001},
            ]
        )

        stats = build_slot1_stats({"user1": u1}, self.catalog)
        item_stats = stats["item_stats"][("user1", 1001)]

        # Same-day duplicate should not increase buy days or gap support.
        self.assertEqual(item_stats["buy_days"], 2)
        self.assertEqual(item_stats["gap_support"], 1)
        self.assertEqual(item_stats["gap_median"], 9.0)

    def test_split_train_eval_uses_half_open_window(self) -> None:
        events = pd.DataFrame(
            [
                {"user_id": "u1", "date": "2025-01-31", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2025-02-01", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2025-02-21", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2025-02-22", "type": "buy", "item_id": 2001},
            ]
        )

        train_df, eval_df = split_train_eval(events, cutoff="2025-02-01", eval_end="2025-02-22")

        self.assertEqual(train_df["date"].dt.strftime("%Y-%m-%d").tolist(), ["2025-01-31"])
        self.assertEqual(eval_df["date"].dt.strftime("%Y-%m-%d").tolist(), ["2025-02-01", "2025-02-21"])

    def test_hierarchical_fallback_produces_valid_cycle(self) -> None:
        u1 = pd.DataFrame(
            [
                {"user_id": "user1", "date": "2024-01-01", "type": "buy", "item_id": 1001},
                {"user_id": "user1", "date": "2024-01-10", "type": "buy", "item_id": 1001},
                {"user_id": "user1", "date": "2024-01-20", "type": "buy", "item_id": 1002},
            ]
        )
        u2 = pd.DataFrame(
            [
                {"user_id": "user2", "date": "2024-01-01", "type": "buy", "item_id": 2001},
                {"user_id": "user2", "date": "2024-01-15", "type": "buy", "item_id": 2001},
                {"user_id": "user2", "date": "2024-02-10", "type": "buy", "item_id": 2001},
            ]
        )

        stats = build_slot1_stats({"user1": u1, "user2": u2}, self.catalog)
        scored = score_slot1_candidates(
            user_id="user1",
            user_train_df=u1,
            ref_date=pd.Timestamp("2025-02-01"),
            stats=stats,
            catalog_df=self.catalog,
            cfg={"slot1": {"min_days_since_last_buy": 3, "min_prob_threshold": 0.55}},
        )

        self.assertFalse(scored.empty)
        self.assertTrue(scored["mu_cycle_days"].notna().all())
        self.assertTrue((scored["mu_cycle_days"] >= 7).all())
        self.assertTrue((scored["mu_cycle_days"] <= 180).all())

    def test_prefers_due_item_over_stale_one(self) -> None:
        user_events = pd.DataFrame(
            [
                {"user_id": "user1", "date": "2024-01-01", "type": "buy", "item_id": 1001},
                {"user_id": "user1", "date": "2024-01-11", "type": "buy", "item_id": 1001},
                {"user_id": "user1", "date": "2024-01-21", "type": "buy", "item_id": 1001},
                {"user_id": "user1", "date": "2024-01-01", "type": "buy", "item_id": 1002},
                {"user_id": "user1", "date": "2024-01-11", "type": "buy", "item_id": 1002},
                {"user_id": "user1", "date": "2024-01-31", "type": "buy", "item_id": 1002},
            ]
        )

        stats = build_slot1_stats({"user1": user_events}, self.catalog)
        scored = score_slot1_candidates(
            user_id="user1",
            user_train_df=user_events,
            ref_date=pd.Timestamp("2024-02-20"),
            stats=stats,
            catalog_df=self.catalog,
            cfg={"slot1": {"min_days_since_last_buy": 3, "min_prob_threshold": 0.55}},
        )

        self.assertEqual(int(scored.iloc[0]["item_id"]), 1002)
        self.assertGreater(float(scored.iloc[0]["prob"]), float(scored.iloc[1]["prob"]))

    def test_supervised_snapshot_builder_uses_half_open_labels_and_metadata(self) -> None:
        per_user = {
            "u1": {
                "events": pd.DataFrame(
                    [
                        {"user_id": "u1", "date": "2024-12-01", "type": "buy", "item_id": 1001},
                        {"user_id": "u1", "date": "2024-12-10", "type": "buy", "item_id": 1001},
                        {"user_id": "u1", "date": "2024-12-20", "type": "buy", "item_id": 1002},
                        {"user_id": "u1", "date": "2025-01-21", "type": "buy", "item_id": 1001},
                        {"user_id": "u1", "date": "2025-01-22", "type": "buy", "item_id": 1002},
                    ]
                )
            }
        }
        cfg = {
            "slot1": {"min_days_since_last_buy": 3, "min_prob_threshold": 0.0},
            "rolling_windows": {
                "label_horizon_days": 21,
                "horizon_grid_days": [21, 28],
                "snapshot_start_date": "2024-12-01",
                "validation_start_date": "2025-01-01",
            },
        }

        snapshots = build_slot1_rolling_snapshots(
            per_user=per_user,
            catalog_df=self.catalog,
            cfg=cfg,
            final_cutoff="2025-02-01",
            final_eval_end="2025-03-01",
            horizon_days=21,
        )

        january_snapshot = next(snapshot for snapshot in snapshots if snapshot["cutoff_date"] == "2025-01-01")
        january_rows = january_snapshot["training_table"].set_index("item_id")

        self.assertEqual(january_snapshot["label_end_date"], "2025-01-22")
        self.assertEqual(int(january_rows.loc[1001, "label"]), 1)
        self.assertEqual(int(january_rows.loc[1002, "label"]), 0)
        self.assertEqual(int(january_rows.loc[1001, "horizon_days"]), 21)
        self.assertEqual(january_rows.loc[1001, "fold_role"], None)
        self.assertEqual(str(january_rows.loc[1001, "label_end_date"].date()), "2025-01-22")

    def test_forward_chaining_folds_only_train_on_earlier_snapshots(self) -> None:
        per_user = {
            "u1": {
                "events": pd.DataFrame(
                    [
                        {"user_id": "u1", "date": "2024-08-01", "type": "buy", "item_id": 1001},
                        {"user_id": "u1", "date": "2024-08-15", "type": "buy", "item_id": 1001},
                        {"user_id": "u1", "date": "2024-09-05", "type": "buy", "item_id": 1002},
                        {"user_id": "u1", "date": "2024-10-10", "type": "buy", "item_id": 1001},
                        {"user_id": "u1", "date": "2024-11-10", "type": "buy", "item_id": 1002},
                        {"user_id": "u1", "date": "2024-12-10", "type": "buy", "item_id": 1001},
                        {"user_id": "u1", "date": "2025-01-10", "type": "buy", "item_id": 1002},
                    ]
                )
            }
        }
        cfg = {
            "slot1": {"min_days_since_last_buy": 3, "min_prob_threshold": 0.0},
            "rolling_windows": {
                "label_horizon_days": 28,
                "horizon_grid_days": [21, 28],
                "snapshot_start_date": "2024-08-01",
                "validation_start_date": "2024-10-01",
            },
        }

        snapshots = build_slot1_rolling_snapshots(
            per_user=per_user,
            catalog_df=self.catalog,
            cfg=cfg,
            final_cutoff="2025-02-01",
            final_eval_end="2025-03-01",
            horizon_days=28,
        )
        folds = build_forward_chaining_folds(snapshots, validation_start_date="2024-10-01")

        self.assertTrue(folds)
        for fold in folds:
            validation_cutoff = pd.Timestamp(fold["validation_cutoff_date"])
            self.assertGreaterEqual(validation_cutoff, pd.Timestamp("2024-10-01"))
            for snapshot in fold["train_snapshots"]:
                self.assertLess(pd.Timestamp(snapshot["cutoff_date"]), validation_cutoff)

    def test_supervised_cfg_rejects_snapshots_on_final_holdout_boundary(self) -> None:
        cfg = {
            "rolling_windows": {
                "label_horizon_days": 21,
                "snapshot_start_date": "2025-02-01",
                "validation_start_date": "2025-02-01",
            }
        }

        with self.assertRaisesRegex(ValueError, "snapshot_start_date"):
            resolve_rolling_windows_cfg(
                cfg=cfg,
                final_cutoff="2025-02-01",
                final_eval_end="2025-03-01",
            )

    def test_logistic_baseline_training_and_scoring(self) -> None:
        u1_events = pd.DataFrame(
            [
                {"user_id": "u1", "date": "2024-08-01", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-08-15", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-09-01", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-09-15", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-10-10", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-11-10", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-12-10", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2025-01-10", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2025-02-10", "type": "buy", "item_id": 1001},
            ]
        )
        u2_events = pd.DataFrame(
            [
                {"user_id": "u2", "date": "2024-08-05", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-08-20", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-09-05", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-09-25", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-10-15", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-11-15", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-12-15", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2025-01-15", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2025-02-11", "type": "buy", "item_id": 1002},
            ]
        )

        per_user = {}
        for user_id, events in {"u1": u1_events, "u2": u2_events}.items():
            train_df, eval_df = split_train_eval(events, cutoff="2025-02-01", eval_end="2025-03-01")
            per_user[user_id] = {"events": events, "train": train_df, "eval": eval_df}

        train_events = {uid: data["train"] for uid, data in per_user.items()}
        stats = build_slot1_stats(train_events, self.catalog)

        model_bundle = train_slot1_logistic_model(
            per_user=per_user,
            cutoff="2025-02-01",
            stats=stats,
            catalog_df=self.catalog,
            cfg={
                "slot1": {"min_days_since_last_buy": 3, "min_prob_threshold": 0.55},
                "split": {"cutoff_date": "2025-02-01", "eval_end_date": "2025-03-01"},
                "rolling_windows": {
                    "label_horizon_days": 28,
                    "horizon_grid_days": [21, 28],
                    "snapshot_start_date": "2024-08-01",
                    "validation_start_date": "2024-10-01",
                },
            },
        )
        self.assertTrue(model_bundle.get("enabled", False))
        self.assertIn("training_snapshot_dates", model_bundle)
        self.assertTrue(all(date < "2025-02-01" for date in model_bundle["training_snapshot_dates"]))
        self.assertIn("horizon_report", model_bundle)

        scored = score_slot1_candidates(
            user_id="u1",
            user_train_df=per_user["u1"]["train"],
            ref_date=pd.Timestamp("2025-02-01"),
            stats=stats,
            catalog_df=self.catalog,
            cfg={"slot1": {"min_days_since_last_buy": 3, "min_prob_threshold": 0.55}},
        )
        rescored = score_slot1_candidates_with_model(scored, model_bundle)

        self.assertFalse(rescored.empty)
        self.assertTrue(((rescored["prob"] >= 0.0) & (rescored["prob"] <= 1.0)).all())
        self.assertIn("heuristic_prob", rescored.columns)

    def test_logistic_tunes_multiple_hyperparameters(self) -> None:
        u1_events = pd.DataFrame(
            [
                {"user_id": "u1", "date": "2024-08-01", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-08-15", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-09-01", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-09-15", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-10-10", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-11-10", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-12-10", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2025-01-10", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2025-02-10", "type": "buy", "item_id": 1001},
            ]
        )
        u2_events = pd.DataFrame(
            [
                {"user_id": "u2", "date": "2024-08-05", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-08-20", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-09-05", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-09-25", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-10-15", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-11-15", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-12-15", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2025-01-15", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2025-02-11", "type": "buy", "item_id": 1002},
            ]
        )

        per_user = {}
        for user_id, events in {"u1": u1_events, "u2": u2_events}.items():
            train_df, eval_df = split_train_eval(events, cutoff="2025-02-01", eval_end="2025-03-01")
            per_user[user_id] = {"events": events, "train": train_df, "eval": eval_df}

        train_events = {uid: data["train"] for uid, data in per_user.items()}
        stats = build_slot1_stats(train_events, self.catalog)

        model_bundle = train_slot1_logistic_model(
            per_user=per_user,
            cutoff="2025-02-01",
            stats=stats,
            catalog_df=self.catalog,
            cfg={
                "slot1": {"min_days_since_last_buy": 3, "min_prob_threshold": 0.55},
                "split": {"cutoff_date": "2025-02-01", "eval_end_date": "2025-03-01"},
                "rolling_windows": {
                    "label_horizon_days": 28,
                    "horizon_grid_days": [21, 28],
                    "snapshot_start_date": "2024-08-01",
                    "validation_start_date": "2024-10-01",
                },
                "slot1_logistic": {
                    "tune": True,
                    "c_values": [0.01, 1.0],
                    "penalties": ["l1", "l2"],
                    "solvers": ["liblinear"],
                    "class_weight_options": ["balanced", None],
                    "max_iter_values": [500, 1000],
                    "fit_intercept_options": [True, False],
                },
            },
        )

        self.assertTrue(model_bundle.get("enabled", False))
        self.assertTrue(model_bundle.get("tuned", False))
        self.assertIn(model_bundle.get("penalty"), {"l1", "l2"})
        self.assertEqual(model_bundle.get("solver"), "liblinear")
        self.assertIn(model_bundle.get("class_weight"), {"balanced", None})
        self.assertIn(model_bundle.get("max_iter"), {500, 1000})
        self.assertIn(model_bundle.get("fit_intercept"), {True, False})
        self.assertIn("cv_scores_by_params", model_bundle)
        self.assertTrue(len(model_bundle["cv_scores_by_params"]) > 1)
        self.assertIn("horizon_report", model_bundle)

    def test_catboost_training_and_scoring_or_clear_missing_dependency(self) -> None:
        u1_train = pd.DataFrame(
            [
                {"user_id": "u1", "date": "2024-08-01", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-08-15", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-09-01", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-09-15", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-10-10", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-11-10", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-12-10", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2025-01-10", "type": "buy", "item_id": 1002},
            ]
        )
        u1_eval = pd.DataFrame(
            [
                {"user_id": "u1", "date": "2025-02-10", "type": "buy", "item_id": 1001},
            ]
        )
        u2_train = pd.DataFrame(
            [
                {"user_id": "u2", "date": "2024-08-05", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-08-20", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-09-05", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-09-25", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-10-15", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-11-15", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-12-15", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2025-01-15", "type": "buy", "item_id": 1001},
            ]
        )
        u2_eval = pd.DataFrame(
            [
                {"user_id": "u2", "date": "2025-02-11", "type": "buy", "item_id": 1002},
            ]
        )

        per_user = {
            "u1": {"train": u1_train, "eval": u1_eval},
            "u2": {"train": u2_train, "eval": u2_eval},
        }
        train_events = {uid: data["train"] for uid, data in per_user.items()}
        stats = build_slot1_stats(train_events, self.catalog)

        model_bundle = train_slot1_catboost_model(
            per_user=per_user,
            cutoff="2025-02-01",
            stats=stats,
            catalog_df=self.catalog,
            cfg={
                "slot1": {"min_days_since_last_buy": 3, "min_prob_threshold": 0.0},
                "split": {"cutoff_date": "2025-02-01", "eval_end_date": "2025-03-01"},
                "slot1_supervised": {
                    "label_horizon_days": 28,
                    "horizon_grid_days": [21, 28],
                    "snapshot_start_date": "2024-08-01",
                    "validation_start_date": "2024-10-01",
                },
                "slot1_catboost": {
                    "tune": False,
                    "default_iterations": 25,
                    "default_learning_rate": 0.1,
                    "default_depth": 3,
                    "default_l2_leaf_reg": 1.0,
                    "default_min_data_in_leaf": 1,
                    "default_auto_class_weights": "Balanced",
                    "thread_count": 1,
                },
            },
        )

        if not CATBOOST_AVAILABLE:
            self.assertFalse(model_bundle.get("enabled", False))
            self.assertEqual(model_bundle.get("reason"), "catboost_not_installed")
            return

        self.assertTrue(model_bundle.get("enabled", False))
        self.assertEqual(model_bundle.get("model_name"), "catboost_classifier")
        self.assertIn("feature_importance", model_bundle)
        self.assertIn("category_id", model_bundle.get("feature_columns", []))
        self.assertIn("category_id", model_bundle.get("cat_feature_columns", []))

        scored = score_slot1_candidates(
            user_id="u1",
            user_train_df=u1_train,
            ref_date=pd.Timestamp("2025-02-01"),
            stats=stats,
            catalog_df=self.catalog,
            cfg={"slot1": {"min_days_since_last_buy": 3, "min_prob_threshold": 0.0}},
        )
        rescored = score_slot1_candidates_with_model(scored, model_bundle)

        self.assertFalse(rescored.empty)
        self.assertTrue(((rescored["prob"] >= 0.0) & (rescored["prob"] <= 1.0)).all())
        self.assertIn("heuristic_prob", rescored.columns)

    def test_catboost_tunes_hyperparameters(self) -> None:
        u1_train = pd.DataFrame(
            [
                {"user_id": "u1", "date": "2024-08-01", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-08-15", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-09-01", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-09-15", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-10-10", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-11-10", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-12-10", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2025-01-10", "type": "buy", "item_id": 1002},
            ]
        )
        u1_eval = pd.DataFrame(
            [
                {"user_id": "u1", "date": "2025-02-10", "type": "buy", "item_id": 1001},
            ]
        )
        u2_train = pd.DataFrame(
            [
                {"user_id": "u2", "date": "2024-08-05", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-08-20", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-09-05", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-09-25", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-10-15", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-11-15", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-12-15", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2025-01-15", "type": "buy", "item_id": 1001},
            ]
        )
        u2_eval = pd.DataFrame(
            [
                {"user_id": "u2", "date": "2025-02-11", "type": "buy", "item_id": 1002},
            ]
        )

        per_user = {
            "u1": {"train": u1_train, "eval": u1_eval},
            "u2": {"train": u2_train, "eval": u2_eval},
        }
        train_events = {uid: data["train"] for uid, data in per_user.items()}
        stats = build_slot1_stats(train_events, self.catalog)

        model_bundle = train_slot1_catboost_model(
            per_user=per_user,
            cutoff="2025-02-01",
            stats=stats,
            catalog_df=self.catalog,
            cfg={
                "slot1": {"min_days_since_last_buy": 3, "min_prob_threshold": 0.0},
                "split": {"cutoff_date": "2025-02-01", "eval_end_date": "2025-03-01"},
                "slot1_supervised": {
                    "label_horizon_days": 28,
                    "horizon_grid_days": [21, 28],
                    "snapshot_start_date": "2024-08-01",
                    "validation_start_date": "2024-10-01",
                },
                "slot1_catboost": {
                    "tune": True,
                    "cv_folds": 2,
                    "iterations_values": [10, 20],
                    "learning_rate_values": [0.05, 0.1],
                    "depth_values": [2, 3],
                    "l2_leaf_reg_values": [1.0],
                    "min_data_in_leaf_values": [1],
                    "auto_class_weights_options": ["Balanced", None],
                    "thread_count": 1,
                },
            },
        )

        if not CATBOOST_AVAILABLE:
            self.assertFalse(model_bundle.get("enabled", False))
            self.assertEqual(model_bundle.get("reason"), "catboost_not_installed")
            return

        self.assertTrue(model_bundle.get("enabled", False))
        self.assertTrue(model_bundle.get("tuned", False))
        self.assertIn(model_bundle.get("iterations"), {10, 20})
        self.assertIn(model_bundle.get("learning_rate"), {0.05, 0.1})
        self.assertIn(model_bundle.get("depth"), {2, 3})
        self.assertIn(model_bundle.get("auto_class_weights"), {"Balanced", None})
        self.assertIn("cv_scores_by_params", model_bundle)
        self.assertTrue(len(model_bundle["cv_scores_by_params"]) > 1)

    def test_catboost_temporal_tuning_uses_slot1_hit_and_logs_ap(self) -> None:
        user_events = {
            "u1": pd.DataFrame(
                [
                    {"user_id": "u1", "date": "2024-08-01", "type": "buy", "item_id": 1001},
                    {"user_id": "u1", "date": "2024-08-15", "type": "buy", "item_id": 1001},
                    {"user_id": "u1", "date": "2024-09-01", "type": "buy", "item_id": 1002},
                    {"user_id": "u1", "date": "2024-09-15", "type": "buy", "item_id": 1002},
                    {"user_id": "u1", "date": "2024-10-10", "type": "buy", "item_id": 1001},
                    {"user_id": "u1", "date": "2024-11-10", "type": "buy", "item_id": 1002},
                    {"user_id": "u1", "date": "2024-12-10", "type": "buy", "item_id": 1001},
                    {"user_id": "u1", "date": "2025-01-10", "type": "buy", "item_id": 1002},
                ]
            ),
            "u2": pd.DataFrame(
                [
                    {"user_id": "u2", "date": "2024-08-05", "type": "buy", "item_id": 1001},
                    {"user_id": "u2", "date": "2024-08-20", "type": "buy", "item_id": 1001},
                    {"user_id": "u2", "date": "2024-09-05", "type": "buy", "item_id": 1002},
                    {"user_id": "u2", "date": "2024-09-25", "type": "buy", "item_id": 1002},
                    {"user_id": "u2", "date": "2024-10-15", "type": "buy", "item_id": 1002},
                    {"user_id": "u2", "date": "2024-11-15", "type": "buy", "item_id": 1001},
                    {"user_id": "u2", "date": "2024-12-15", "type": "buy", "item_id": 1002},
                    {"user_id": "u2", "date": "2025-01-15", "type": "buy", "item_id": 1001},
                ]
            ),
        }

        per_user = {}
        for user_id, events in user_events.items():
            train_df, eval_df = split_train_eval(events, cutoff="2025-01-01", eval_end="2025-02-01")
            per_user[user_id] = {
                "events": events,
                "train": train_df,
                "eval": eval_df,
            }

        train_events = {uid: data["train"] for uid, data in per_user.items()}
        stats = build_slot1_stats(train_events, self.catalog)

        model_bundle = train_slot1_catboost_model(
            per_user=per_user,
            cutoff="2025-02-01",
            stats=stats,
            catalog_df=self.catalog,
            cfg={
                "slot1": {"min_days_since_last_buy": 3, "min_prob_threshold": 0.0},
                "split": {
                    "cutoff_date": "2025-02-01",
                    "eval_end_date": "2025-03-01",
                },
                "slot1_supervised": {
                    "label_horizon_days": 28,
                    "horizon_grid_days": [21, 28],
                    "snapshot_start_date": "2024-08-01",
                    "validation_start_date": "2024-10-01",
                },
                "slot1_catboost": {
                    "tune": True,
                    "iterations_values": [10, 20],
                    "learning_rate_values": [0.05, 0.1],
                    "depth_values": [2, 3],
                    "l2_leaf_reg_values": [1.0],
                    "min_data_in_leaf_values": [1],
                    "auto_class_weights_options": ["Balanced", None],
                    "thread_count": 1,
                },
            },
        )

        if not CATBOOST_AVAILABLE:
            self.assertFalse(model_bundle.get("enabled", False))
            self.assertEqual(model_bundle.get("reason"), "catboost_not_installed")
            return

        self.assertTrue(model_bundle.get("enabled", False))
        self.assertTrue(model_bundle.get("tuned", False))
        self.assertEqual(model_bundle.get("selection_metric"), "slot1_hit@1")
        self.assertEqual(model_bundle.get("selection_tie_break_metric"), "average_precision")
        self.assertIn("best_average_precision", model_bundle)
        self.assertIn("horizon_report", model_bundle)
        self.assertEqual(model_bundle.get("slot1_horizon_days"), 28)
        self.assertIn("recommended_horizon_days", model_bundle)
        self.assertIn("cv_scores_by_params", model_bundle)
        self.assertTrue(len(model_bundle["cv_scores_by_params"]) > 1)
        self.assertTrue(all(date < "2025-02-01" for date in model_bundle["training_snapshot_dates"]))

        first_score = model_bundle["cv_scores_by_params"][0]
        self.assertIn("slot1_hit@1", first_score)
        self.assertIn("average_precision", first_score)
        self.assertIn("fold_metrics", first_score)
        self.assertEqual(len(model_bundle["horizon_report"]["horizons"]), 2)

    def test_biweekly_snapshot_cadence_generates_expected_cutoffs_and_leakage_guard(self) -> None:
        per_user = {
            "u1": {
                "events": pd.DataFrame(
                    [
                        {"user_id": "u1", "date": "2024-06-01", "type": "buy", "item_id": 1001},
                        {"user_id": "u1", "date": "2024-08-01", "type": "buy", "item_id": 1002},
                    ]
                )
            }
        }
        cfg = {
            "rolling_windows": {
                "label_horizon_days": 28,
                "horizon_grid_days": [21, 28],
                "snapshot_start_date": "2024-06-01",
                "validation_start_date": "2024-09-01",
                "snapshot_cadence": "biweekly",
            }
        }
        snapshots = build_rolling_window_snapshots(
            per_user=per_user,
            cfg=cfg,
            final_cutoff="2025-02-01",
            final_eval_end="2025-03-01",
            horizon_days=28,
        )
        cutoff_dates = [snapshot["cutoff_date"] for snapshot in snapshots]
        self.assertTrue(cutoff_dates)
        self.assertEqual(cutoff_dates[:3], ["2024-06-01", "2024-06-15", "2024-06-29"])
        for cutoff_date in cutoff_dates:
            cutoff_ts = pd.Timestamp(cutoff_date)
            self.assertLessEqual(cutoff_ts + pd.Timedelta(days=28), pd.Timestamp("2025-02-01"))

    def test_logistic_stability_selection_prefers_lower_variance(self) -> None:
        evaluations = [
            {
                "params": {"name": "high_mean_high_var"},
                "mean_slot1_hit@1": 0.4,
                "slot1_hit@1": 0.4,
                "stability_adjusted_score": 0.34,
                "average_precision": 0.4,
            },
            {
                "params": {"name": "lower_mean_stable"},
                "mean_slot1_hit@1": 0.39,
                "slot1_hit@1": 0.39,
                "stability_adjusted_score": 0.39,
                "average_precision": 0.1,
            },
        ]
        selected = select_best_logistic_eval(evaluations)
        assert selected is not None
        self.assertEqual(selected["params"]["name"], "lower_mean_stable")

    def test_logistic_stability_selection_tie_breaks_by_mean_then_ap(self) -> None:
        evaluations = [
            {
                "params": {"name": "same_adjusted_lower_mean"},
                "mean_slot1_hit@1": 0.35,
                "slot1_hit@1": 0.35,
                "stability_adjusted_score": 0.3,
                "average_precision": 0.9,
            },
            {
                "params": {"name": "same_adjusted_higher_mean"},
                "mean_slot1_hit@1": 0.4,
                "slot1_hit@1": 0.4,
                "stability_adjusted_score": 0.3,
                "average_precision": 0.1,
            },
            {
                "params": {"name": "same_adjusted_same_mean_higher_ap"},
                "mean_slot1_hit@1": 0.4,
                "slot1_hit@1": 0.4,
                "stability_adjusted_score": 0.3,
                "average_precision": 0.2,
            },
        ]
        selected = select_best_logistic_eval(evaluations)
        assert selected is not None
        self.assertEqual(selected["params"]["name"], "same_adjusted_same_mean_higher_ap")

    def test_catboost_stability_selection_prefers_lower_variance(self) -> None:
        evaluations = [
            {
                "params": {"name": "high_mean_high_var"},
                "mean_slot1_hit@1": 0.4,
                "slot1_hit@1": 0.4,
                "stability_adjusted_score": 0.34,
                "average_precision": 0.4,
            },
            {
                "params": {"name": "lower_mean_stable"},
                "mean_slot1_hit@1": 0.39,
                "slot1_hit@1": 0.39,
                "stability_adjusted_score": 0.39,
                "average_precision": 0.1,
            },
        ]
        selected = select_best_catboost_eval(evaluations)
        assert selected is not None
        self.assertEqual(selected["params"]["name"], "lower_mean_stable")

    def test_catboost_stability_selection_tie_breaks_by_mean_then_ap(self) -> None:
        evaluations = [
            {
                "params": {"name": "same_adjusted_lower_mean"},
                "mean_slot1_hit@1": 0.35,
                "slot1_hit@1": 0.35,
                "stability_adjusted_score": 0.3,
                "average_precision": 0.9,
            },
            {
                "params": {"name": "same_adjusted_higher_mean"},
                "mean_slot1_hit@1": 0.4,
                "slot1_hit@1": 0.4,
                "stability_adjusted_score": 0.3,
                "average_precision": 0.1,
            },
            {
                "params": {"name": "same_adjusted_same_mean_higher_ap"},
                "mean_slot1_hit@1": 0.4,
                "slot1_hit@1": 0.4,
                "stability_adjusted_score": 0.3,
                "average_precision": 0.2,
            },
        ]
        selected = select_best_catboost_eval(evaluations)
        assert selected is not None
        self.assertEqual(selected["params"]["name"], "same_adjusted_same_mean_higher_ap")

    def test_gap_variability_features_present_and_default_with_insufficient_gaps(self) -> None:
        user_events = pd.DataFrame(
            [
                {"user_id": "u1", "date": "2024-01-01", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-01-11", "type": "buy", "item_id": 1001},  # one positive gap
                {"user_id": "u1", "date": "2024-01-01", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-01-08", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-01-20", "type": "buy", "item_id": 1002},  # two positive gaps
            ]
        )
        stats = build_slot1_stats({"u1": user_events}, self.catalog)
        scored = score_slot1_candidates(
            user_id="u1",
            user_train_df=user_events,
            ref_date=pd.Timestamp("2024-02-01"),
            stats=stats,
            catalog_df=self.catalog,
            cfg={"slot1": {"min_days_since_last_buy": 3, "min_prob_threshold": 0.0}},
        )
        for column in ["gap_mean_days", "gap_std_days", "gap_cv", "last_gap_days", "last_gap_over_mu"]:
            self.assertIn(column, scored.columns)
            self.assertTrue(pd.to_numeric(scored[column], errors="coerce").notna().all())

        row_1001 = scored.loc[scored["item_id"] == 1001].iloc[0]
        self.assertEqual(float(row_1001["gap_mean_days"]), 0.0)
        self.assertEqual(float(row_1001["gap_std_days"]), 0.0)
        self.assertEqual(float(row_1001["gap_cv"]), 0.0)
        self.assertEqual(float(row_1001["last_gap_days"]), 0.0)
        self.assertEqual(float(row_1001["last_gap_over_mu"]), 0.0)

    def test_training_table_includes_gap_variability_feature_columns(self) -> None:
        events = pd.DataFrame(
            [
                {"user_id": "u1", "date": "2024-01-01", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-01-11", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-01-22", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-02-10", "type": "buy", "item_id": 1001},
            ]
        )
        train_df, eval_df = split_train_eval(events, cutoff="2024-02-01", eval_end="2024-03-01")
        stats = build_slot1_stats({"u1": train_df}, self.catalog)
        table = build_slot1_training_table(
            per_user={"u1": {"train": train_df, "eval": eval_df}},
            cutoff="2024-02-01",
            stats=stats,
            catalog_df=self.catalog,
            cfg={"slot1": {"min_days_since_last_buy": 3, "min_prob_threshold": 0.0}},
            label_end="2024-03-01",
            horizon_days=28,
        )
        for column in ["gap_mean_days", "gap_std_days", "gap_cv", "last_gap_days", "last_gap_over_mu"]:
            self.assertIn(column, table.columns)
            self.assertTrue(pd.to_numeric(table[column], errors="coerce").notna().all())

    def test_supervised_reports_include_stability_fields_with_biweekly_cadence(self) -> None:
        u1_events = pd.DataFrame(
            [
                {"user_id": "u1", "date": "2024-08-01", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-08-15", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-09-01", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-09-15", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-10-10", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2024-11-10", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2024-12-10", "type": "buy", "item_id": 1001},
                {"user_id": "u1", "date": "2025-01-10", "type": "buy", "item_id": 1002},
                {"user_id": "u1", "date": "2025-02-10", "type": "buy", "item_id": 1001},
            ]
        )
        u2_events = pd.DataFrame(
            [
                {"user_id": "u2", "date": "2024-08-05", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-08-20", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-09-05", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-09-25", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-10-15", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2024-11-15", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2024-12-15", "type": "buy", "item_id": 1002},
                {"user_id": "u2", "date": "2025-01-15", "type": "buy", "item_id": 1001},
                {"user_id": "u2", "date": "2025-02-11", "type": "buy", "item_id": 1002},
            ]
        )
        per_user = {}
        for user_id, events in {"u1": u1_events, "u2": u2_events}.items():
            train_df, eval_df = split_train_eval(events, cutoff="2025-02-01", eval_end="2025-03-01")
            per_user[user_id] = {"events": events, "train": train_df, "eval": eval_df}
        train_events = {uid: data["train"] for uid, data in per_user.items()}
        stats = build_slot1_stats(train_events, self.catalog)
        base_cfg = {
            "slot1": {"min_days_since_last_buy": 3, "min_prob_threshold": 0.0},
            "split": {"cutoff_date": "2025-02-01", "eval_end_date": "2025-03-01"},
            "rolling_windows": {
                "label_horizon_days": 28,
                "horizon_grid_days": [21, 28],
                "snapshot_start_date": "2024-08-01",
                "validation_start_date": "2024-10-01",
                "snapshot_cadence": "biweekly",
            },
            "slot1_validation": {
                "candidate_pool": "repeat_only",
                "selection_metric": "slot1_hit@1",
                "tie_break_metric": "average_precision",
                "stability_lambda": 0.2,
            },
        }

        logistic_bundle = train_slot1_logistic_model(
            per_user=per_user,
            cutoff="2025-02-01",
            stats=stats,
            catalog_df=self.catalog,
            cfg={**base_cfg, "slot1_logistic": {"tune": True, "c_values": [0.01, 0.1], "penalties": ["l2"]}},
        )
        self.assertIn("best_slot1_hit_std", logistic_bundle)
        self.assertIn("best_stability_adjusted_score", logistic_bundle)
        self.assertEqual(float(logistic_bundle["stability_lambda"]), 0.2)
        self.assertEqual(logistic_bundle["horizon_report"]["snapshot_cadence"], "biweekly")
        self.assertEqual(float(logistic_bundle["horizon_report"]["stability_lambda"]), 0.2)

        catboost_bundle = train_slot1_catboost_model(
            per_user=per_user,
            cutoff="2025-02-01",
            stats=stats,
            catalog_df=self.catalog,
            cfg={
                **base_cfg,
                "slot1_catboost": {
                    "tune": True,
                    "iterations_values": [10],
                    "learning_rate_values": [0.1],
                    "depth_values": [2],
                    "l2_leaf_reg_values": [1.0],
                    "min_data_in_leaf_values": [1],
                    "auto_class_weights_options": ["Balanced"],
                    "thread_count": 1,
                },
            },
        )
        if CATBOOST_AVAILABLE:
            self.assertIn("best_slot1_hit_std", catboost_bundle)
            self.assertIn("best_stability_adjusted_score", catboost_bundle)
            self.assertEqual(float(catboost_bundle["stability_lambda"]), 0.2)
            self.assertEqual(catboost_bundle["horizon_report"]["snapshot_cadence"], "biweekly")
            self.assertEqual(float(catboost_bundle["horizon_report"]["stability_lambda"]), 0.2)

    def test_supervised_configs_use_biweekly_cadence_and_stability_lambda(self) -> None:
        logistic_cfg = (Path("configs") / "logistic.yaml").read_text(encoding="utf-8")
        catboost_cfg = (Path("configs") / "catboost.yaml").read_text(encoding="utf-8")
        self.assertIn("snapshot_cadence: biweekly", logistic_cfg)
        self.assertIn("stability_lambda: 0.2", logistic_cfg)
        self.assertIn("snapshot_cadence: biweekly", catboost_cfg)
        self.assertIn("stability_lambda: 0.2", catboost_cfg)


if __name__ == "__main__":
    unittest.main()
