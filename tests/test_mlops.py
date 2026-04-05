import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from run_mlops import main as run_mlops_main
from src.mlops.contracts import build_version_set, stable_hash
from src.mlops.reporting import load_yaml_config, prepare_context
from src.mlops.registry import read_jsonl, resolve_registry_paths
from src.slot1_logistic import SLOT1_FEATURE_COLUMNS


class _SerializableBinaryModel:
    def predict_proba(self, x):
        row_count = len(x)
        if row_count == 0:
            return np.zeros((0, 2), dtype=float)
        probabilities = np.linspace(0.4, 0.6, num=row_count, dtype=float)
        return np.column_stack([1.0 - probabilities, probabilities])


def _write_catalog(path: Path) -> None:
    rows = [
        {
            "item_id": 1,
            "title": "red apple juice pack",
            "category_id": 10,
            "condition": "new",
            "listing_type": "gold_special",
            "shipping_type": "drop_off",
            "status": "active",
            "seller_info": {"seller_reputation": "green"},
            "tags": ["juice"],
            "price": {"price": 10.0, "currency_id": "ARS"},
            "stats": {"views": {"2024-12": 20}, "buys": {"2024-12": 5}},
        },
        {
            "item_id": 2,
            "title": "green apple snack box",
            "category_id": 11,
            "condition": "new",
            "listing_type": "gold_special",
            "shipping_type": "drop_off",
            "status": "active",
            "seller_info": {"seller_reputation": "green"},
            "tags": ["fruit"],
            "price": {"price": 13.0, "currency_id": "ARS"},
            "stats": {"views": {"2024-12": 18}, "buys": {"2024-12": 4}},
        },
        {
            "item_id": 3,
            "title": "garden hose reinforced 20m",
            "category_id": 12,
            "condition": "new",
            "listing_type": "gold_special",
            "shipping_type": "drop_off",
            "status": "active",
            "seller_info": {"seller_reputation": "green"},
            "tags": ["garden"],
            "price": {"price": 40.0, "currency_id": "ARS"},
            "stats": {"views": {"2024-12": 9}, "buys": {"2024-12": 2}},
        },
        {
            "item_id": 4,
            "title": "cordless power drill compact",
            "category_id": 13,
            "condition": "new",
            "listing_type": "gold_special",
            "shipping_type": "drop_off",
            "status": "active",
            "seller_info": {"seller_reputation": "green"},
            "tags": ["tools"],
            "price": {"price": 250.0, "currency_id": "ARS"},
            "stats": {"views": {"2024-12": 7}, "buys": {"2024-12": 1}},
        },
        {
            "item_id": 5,
            "title": "organic coffee beans premium",
            "category_id": 14,
            "condition": "new",
            "listing_type": "gold_special",
            "shipping_type": "drop_off",
            "status": "active",
            "seller_info": {"seller_reputation": "green"},
            "tags": ["coffee"],
            "price": {"price": 28.0, "currency_id": "ARS"},
            "stats": {"views": {"2024-12": 14}, "buys": {"2024-12": 3}},
        },
        {
            "item_id": 6,
            "title": "yoga mat fitness blue",
            "category_id": 15,
            "condition": "new",
            "listing_type": "gold_special",
            "shipping_type": "drop_off",
            "status": "active",
            "seller_info": {"seller_reputation": "green"},
            "tags": ["fitness"],
            "price": {"price": 35.0, "currency_id": "ARS"},
            "stats": {"views": {"2024-12": 11}, "buys": {"2024-12": 2}},
        },
    ]

    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_user_events(path: Path, extra_eval_event: bool = False) -> None:
    payload = [
        {"date": "2025-01-10", "type": "buy", "item_id": 1},
        {"date": "2025-01-15", "type": "view", "item_id": 2},
        {"date": "2025-01-20", "type": "view", "item_id": 5},
        {"date": "2025-02-10", "type": "buy", "item_id": 2},
        {"date": "2025-02-15", "type": "view", "item_id": 4},
    ]
    if extra_eval_event:
        payload.append({"date": "2025-02-20", "type": "view", "item_id": 6})
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_pipeline_config(
    path: Path,
    data_dir: Path,
    artifacts_dir: Path,
    n_components: int = 4,
    min_prob_threshold: float = 0.55,
    slot1_model: str = "heuristic",
) -> None:
    lines = [
        "paths:",
        f"  data_dir: {data_dir}",
        f"  artifacts_dir: {artifacts_dir}",
        "  catalog_file: mini_catalog.json",
        "  user_glob: user*_activity.json",
        "split:",
        "  cutoff_date: '2025-02-01'",
        "  eval_end_date: '2025-03-01'",
        "slot1:",
        f"  model: {slot1_model}",
        "  min_days_since_last_buy: 3",
        f"  min_prob_threshold: {min_prob_threshold}",
    ]
    if slot1_model == "logistic":
        lines.extend(
            [
                "rolling_windows:",
                "  label_horizon_days: 28",
                "  horizon_grid_days: [21, 28]",
                "  snapshot_start_date: '2024-06-01'",
                "  validation_start_date: '2024-09-01'",
                "  snapshot_cadence: monthly",
                "slot1_validation:",
                "  candidate_pool: repeat_only",
                "  selection_metric: slot1_hit@1",
                "  tie_break_metric: average_precision",
                "slot1_logistic:",
                "  tune: false",
            ]
        )
    lines.extend(
        [
            "discovery:",
            "  w_behavior: 0.20",
            "  w_content: 0.60",
            "  w_price: 0.15",
            "  w_quality: 0.10",
            "  w_freshness: 0.05",
            "  mmr_lambda: 0.75",
            "  max_same_category_in_4: 2",
            "  near_duplicate_title_threshold: 0.9",
            "  recent_window_days: 14",
            "  max_profile_events: 20",
            "  max_candidates: 20",
            "  per_category_limit: 20",
            "  global_quality_fallback: 20",
            "embeddings:",
            "  enabled: true",
            "  provider: tfidf_svd",
            "  force_rebuild: true",
            "  semantic_top_k: 5",
            "  content_blend_weight: 0.45",
            "  buy_base_weight: 1.0",
            "  view_base_weight: 0.35",
            "  buy_decay_days: 45.0",
            "  view_decay_days: 21.0",
            "  recent_item_top_n: 5",
            "  providers:",
            "    tfidf_svd:",
            "      min_df: 1",
            "      max_features: 64",
            "      ngram_max: 2",
            f"      n_components: {n_components}",
            "evaluation:",
            "  buy_gain: 3.0",
            "  view_gain: 1.0",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_lifecycle_config(
    path: Path,
    artifacts_dir: Path,
    ild_minimum: float,
    promote_on_success: bool = False,
) -> None:
    promote_text = "true" if promote_on_success else "false"
    lines = [
        "paths:",
        f"  artifacts_dir: {artifacts_dir}",
        "  registry_dir: mlops",
        "  run_registry_file: run_registry.jsonl",
        "  version_registry_file: version_registry.jsonl",
        "  active_deployment_file: active_deployment.json",
        "deployment:",
        "  name: local-batch",
        "promotion:",
        "  mode: manual",
        "  required_artifacts:",
        "    - recommendations.json",
        "    - metrics.json",
        "    - retrieval_metrics.json",
        "    - slot1_model_report.json",
        "  required_embedding_artifacts:",
        "    - item_embedding_index.json",
        "    - item_embeddings.npy",
        "  gates:",
        "    - metric: slot1_hit@1",
        "      max_regression: 0.05",
        "    - metric: candidate_recall",
        "      max_regression: 0.05",
        "    - metric: ndcg@4",
        "      max_regression: 0.02",
        "    - metric: ild@4",
        f"      minimum_absolute: {ild_minimum}",
        "orchestration:",
        "  engine: airflow",
        "  dag_id: recommender_lifecycle",
        "  owner: mlops",
        "  schedule: '@daily'",
        f"  promote_on_success: {promote_text}",
        "  tasks:",
        "    - prepare_context",
        "    - run_pipeline",
        "    - validate_metrics",
        "    - register_versions",
        "    - promote_candidate",
        "    - publish_report",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _run_cli(argv: list[str]) -> dict:
    with patch.object(sys, "argv", argv):
        with patch("sys.stdout", new=io.StringIO()) as stdout:
            run_mlops_main()
            return json.loads(stdout.getvalue())


def _load_manifest(artifacts_dir: Path, run_id: str) -> dict:
    return json.loads((artifacts_dir / "runs" / run_id / "run_manifest.json").read_text(encoding="utf-8"))


def _load_report(artifacts_dir: Path, run_id: str) -> dict:
    return json.loads((artifacts_dir / "runs" / run_id / "promotion_report.json").read_text(encoding="utf-8"))


def _mock_logistic_bundle() -> dict:
    return {
        "enabled": True,
        "model_name": "logistic_regression",
        "model": _SerializableBinaryModel(),
        "feature_columns": SLOT1_FEATURE_COLUMNS,
        "training_rows": 8,
        "positive_rate": 0.5,
        "training_snapshot_count": 2,
        "training_snapshot_dates": ["2025-01-01", "2025-02-01"],
        "coef_by_feature": {column: 0.1 for column in SLOT1_FEATURE_COLUMNS},
        "intercept": 0.0,
        "c_value": 1.0,
        "penalty": "l2",
        "solver": "liblinear",
        "class_weight": "balanced",
        "max_iter": 100,
        "fit_intercept": True,
        "slot1_horizon_days": 28,
        "slot1_eval_end_date": "2025-03-01",
        "configured_horizon_days": 28,
        "recommended_horizon_days": 28,
        "horizon_report": {
            "configured_horizon_days": 28,
            "recommended_horizon_days": 28,
            "selection_metric": "slot1_hit@1",
            "tie_break_metric": "average_precision",
            "candidate_pool": "repeat_only",
            "snapshot_cadence": "monthly",
            "snapshot_start_date": "2024-06-01",
            "validation_start_date": "2024-09-01",
            "final_holdout_start_date": "2025-02-01",
            "final_holdout_end_date": "2025-03-01",
            "slot1_eval_end_date": "2025-03-01",
            "label_window_semantics": "[cutoff_date, label_end_date)",
            "cv_strategy": "forward_chaining_time_series",
            "horizons": [],
        },
        "tuned": False,
        "selection_metric": "slot1_hit@1",
        "selection_tie_break_metric": "average_precision",
        "reason": "mocked_bundle",
        "cv_scores_by_params": [],
        "best_cv_score": None,
        "best_average_precision": None,
        "fold_metrics": [],
    }


class MlopsTests(unittest.TestCase):
    def test_prepare_context_generates_retry_stable_airflow_run_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            data_dir = tmp_root / "data"
            artifacts_dir = tmp_root / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)
            _write_catalog(data_dir / "mini_catalog.json")
            _write_user_events(data_dir / "user1_activity.json")

            pipeline_cfg = tmp_root / "pipeline.yaml"
            lifecycle_cfg = tmp_root / "lifecycle.yaml"
            _write_pipeline_config(pipeline_cfg, data_dir, artifacts_dir)
            _write_lifecycle_config(lifecycle_cfg, artifacts_dir, ild_minimum=0.0)

            first = prepare_context(
                pipeline_config_path=pipeline_cfg,
                lifecycle_config_path=lifecycle_cfg,
                orchestration_engine="airflow",
                dag_id="recommender_lifecycle",
                dag_run_id="manual__2026-04-05T00:00:00+00:00",
                attempt=1,
            )
            second = prepare_context(
                pipeline_config_path=pipeline_cfg,
                lifecycle_config_path=lifecycle_cfg,
                orchestration_engine="airflow",
                dag_id="recommender_lifecycle",
                dag_run_id="manual__2026-04-05T00:00:00+00:00",
                attempt=3,
            )

            self.assertEqual(first["run_id"], second["run_id"])
            context = json.loads(Path(second["context_path"]).read_text(encoding="utf-8"))
            self.assertEqual(context["orchestration"]["task_attempt"], 3)

    def test_build_version_set_contract(self) -> None:
        provider_settings = {"model": "intfloat/multilingual-e5-small", "batch_size": 64}
        versions = build_version_set(
            run_id="20260405T131059Z",
            deployment_name="local-batch",
            data_snapshot_signature="12345678abcdef",
            pipeline_config_hash="fedcba9876543210",
            slot1_active_model="catboost_classifier",
            slot1_config_hash="11223344deadbeef",
            embedding_metadata={
                "provider": "sentence_transformers",
                "model_name": "intfloat/multilingual-e5-small",
                "catalog_signature": "abcdef123456",
                "provider_settings": provider_settings,
            },
        )

        self.assertEqual(versions.run_version, "run/20260405T131059Z")
        self.assertEqual(versions.data_version, "data/12345678")
        self.assertEqual(versions.slot1_version, "slot1/catboost_classifier/12345678/11223344")
        self.assertEqual(versions.discovery_version, "discovery/fedcba98")
        self.assertEqual(
            versions.embedding_version,
            "embeddings/sentence_transformers/intfloat_multilingual-e5-small/abcdef12/"
            f"{stable_hash(provider_settings)[:8]}",
        )
        self.assertEqual(versions.deployment_version, "deployment/local-batch/20260405T131059Z")

    def test_run_mlops_run_writes_task_outputs_and_validated_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            data_dir = tmp_root / "data"
            artifacts_dir = tmp_root / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            _write_catalog(data_dir / "mini_catalog.json")
            _write_user_events(data_dir / "user1_activity.json")
            pipeline_cfg = tmp_root / "pipeline.yaml"
            lifecycle_cfg = tmp_root / "lifecycle.yaml"
            _write_pipeline_config(pipeline_cfg, data_dir, artifacts_dir)
            _write_lifecycle_config(lifecycle_cfg, artifacts_dir, ild_minimum=0.0)

            payload = _run_cli(
                [
                    "run_mlops.py",
                    "run",
                    "--pipeline-config",
                    str(pipeline_cfg),
                    "--lifecycle-config",
                    str(lifecycle_cfg),
                ]
            )

            run_id = payload["run_id"]
            run_dir = artifacts_dir / "runs" / run_id
            self.assertTrue((run_dir / "airflow_context.json").exists())
            self.assertTrue((run_dir / "pipeline_summary.json").exists())
            self.assertTrue((run_dir / "run_manifest.json").exists())
            self.assertTrue((run_dir / "promotion_report.json").exists())
            self.assertTrue((run_dir / "lifecycle_report.json").exists())

            lifecycle_cfg_payload = load_yaml_config(lifecycle_cfg)
            registry_paths = resolve_registry_paths(artifacts_dir, lifecycle_cfg_payload)
            run_rows = read_jsonl(registry_paths["run_registry"])
            version_rows = read_jsonl(registry_paths["version_registry"])
            self.assertEqual(len([row for row in run_rows if row["event_type"] == "run_registered"]), 1)
            self.assertTrue(all(row["event_id"] for row in run_rows))
            self.assertTrue(any(row["version_type"] == "embedding" for row in version_rows))
            self.assertTrue(all(row["version_status"] == "validated" for row in version_rows))

            manifest = _load_manifest(artifacts_dir, run_id)
            self.assertEqual(manifest["promotion_status"], "validated")
            self.assertIn("orchestration", manifest)
            self.assertIn("lineage", manifest)
            self.assertEqual(manifest["versions"]["run_version"], f"run/{run_id}")
            self.assertEqual(manifest["components"]["embeddings"]["provider"], "tfidf_svd")
            self.assertFalse(manifest["components"]["slot1"]["model_artifact"]["created"])
            self.assertIsNotNone(manifest["versions"]["embedding_version"])

    def test_supervised_run_tracks_slot1_model_artifact_and_promotes_by_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            data_dir = tmp_root / "data"
            artifacts_dir = tmp_root / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            _write_catalog(data_dir / "mini_catalog.json")
            _write_user_events(data_dir / "user1_activity.json")
            pipeline_cfg = tmp_root / "pipeline.yaml"
            lifecycle_cfg = tmp_root / "lifecycle.yaml"
            _write_pipeline_config(pipeline_cfg, data_dir, artifacts_dir, slot1_model="logistic")
            _write_lifecycle_config(lifecycle_cfg, artifacts_dir, ild_minimum=0.0)

            with patch("src.pipeline.train_slot1_logistic_model", return_value=_mock_logistic_bundle()):
                payload = _run_cli(
                    [
                        "run_mlops.py",
                        "run",
                        "--pipeline-config",
                        str(pipeline_cfg),
                        "--lifecycle-config",
                        str(lifecycle_cfg),
                    ]
                )

            run_id = payload["run_id"]
            run_dir = artifacts_dir / "runs" / run_id
            model_path = run_dir / "models" / "slot1_model.joblib"
            self.assertTrue(model_path.exists())
            self.assertFalse((artifacts_dir / "slot1_model.joblib").exists())

            manifest = _load_manifest(artifacts_dir, run_id)
            model_artifact = manifest["components"]["slot1"]["model_artifact"]
            self.assertTrue(model_artifact["created"])
            self.assertEqual(model_artifact["format"], "joblib")
            self.assertTrue(model_artifact["path"].endswith(f"/runs/{run_id}/models/slot1_model.joblib"))

            cfg = load_yaml_config(lifecycle_cfg)
            registry_paths = resolve_registry_paths(artifacts_dir, cfg)
            version_rows = read_jsonl(registry_paths["version_registry"])
            slot1_rows = [row for row in version_rows if row["version_type"] == "slot1"]
            self.assertTrue(
                any(
                    any(ref.get("name") == "slot1_model.joblib" for ref in row.get("artifact_refs", []))
                    for row in slot1_rows
                )
            )

            _run_cli(["run_mlops.py", "promote", "--run-id", run_id, "--lifecycle-config", str(lifecycle_cfg)])

            active_deployment = json.loads(registry_paths["active_deployment"].read_text(encoding="utf-8"))
            self.assertEqual(active_deployment["run_id"], run_id)
            self.assertEqual(active_deployment["slot1_model_artifact"]["path"], model_artifact["path"])
            self.assertTrue(active_deployment["slot1_model_artifact"]["created"])

    def test_register_versions_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            data_dir = tmp_root / "data"
            artifacts_dir = tmp_root / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            _write_catalog(data_dir / "mini_catalog.json")
            _write_user_events(data_dir / "user1_activity.json")
            pipeline_cfg = tmp_root / "pipeline.yaml"
            lifecycle_cfg = tmp_root / "lifecycle.yaml"
            _write_pipeline_config(pipeline_cfg, data_dir, artifacts_dir)
            _write_lifecycle_config(lifecycle_cfg, artifacts_dir, ild_minimum=0.0)

            payload = _run_cli(
                [
                    "run_mlops.py",
                    "run",
                    "--pipeline-config",
                    str(pipeline_cfg),
                    "--lifecycle-config",
                    str(lifecycle_cfg),
                ]
            )

            cfg = load_yaml_config(lifecycle_cfg)
            registry_paths = resolve_registry_paths(artifacts_dir, cfg)
            before_run_rows = read_jsonl(registry_paths["run_registry"])
            before_version_rows = read_jsonl(registry_paths["version_registry"])

            _run_cli(
                [
                    "run_mlops.py",
                    "register-versions",
                    "--run-id",
                    payload["run_id"],
                    "--lifecycle-config",
                    str(lifecycle_cfg),
                ]
            )

            after_run_rows = read_jsonl(registry_paths["run_registry"])
            after_version_rows = read_jsonl(registry_paths["version_registry"])
            self.assertEqual(before_run_rows, after_run_rows)
            self.assertEqual(before_version_rows, after_version_rows)

    def test_promote_is_idempotent_for_same_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            data_dir = tmp_root / "data"
            artifacts_dir = tmp_root / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            _write_catalog(data_dir / "mini_catalog.json")
            _write_user_events(data_dir / "user1_activity.json")
            pipeline_cfg = tmp_root / "pipeline.yaml"
            lifecycle_cfg = tmp_root / "lifecycle.yaml"
            _write_pipeline_config(pipeline_cfg, data_dir, artifacts_dir)
            _write_lifecycle_config(lifecycle_cfg, artifacts_dir, ild_minimum=0.0)

            payload = _run_cli(
                [
                    "run_mlops.py",
                    "run",
                    "--pipeline-config",
                    str(pipeline_cfg),
                    "--lifecycle-config",
                    str(lifecycle_cfg),
                ]
            )
            run_id = payload["run_id"]

            _run_cli(["run_mlops.py", "promote", "--run-id", run_id, "--lifecycle-config", str(lifecycle_cfg)])
            _run_cli(["run_mlops.py", "promote", "--run-id", run_id, "--lifecycle-config", str(lifecycle_cfg)])

            cfg = load_yaml_config(lifecycle_cfg)
            registry_paths = resolve_registry_paths(artifacts_dir, cfg)
            run_rows = read_jsonl(registry_paths["run_registry"])
            promoted_events = [row for row in run_rows if row["event_type"] == "run_promoted"]
            self.assertEqual(len(promoted_events), 1)

            version_rows = read_jsonl(registry_paths["version_registry"])
            promoted_version_events = [row for row in version_rows if row["version_status"] == "promoted"]
            self.assertGreaterEqual(len(promoted_version_events), 1)
            self.assertEqual(len(promoted_version_events), len({row["event_id"] for row in promoted_version_events}))

    def test_same_embedding_asset_reuses_embedding_version_across_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            data_dir = tmp_root / "data"
            artifacts_dir = tmp_root / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            _write_catalog(data_dir / "mini_catalog.json")
            _write_user_events(data_dir / "user1_activity.json")
            pipeline_cfg = tmp_root / "pipeline.yaml"
            lifecycle_cfg = tmp_root / "lifecycle.yaml"
            _write_pipeline_config(pipeline_cfg, data_dir, artifacts_dir, n_components=4)
            _write_lifecycle_config(lifecycle_cfg, artifacts_dir, ild_minimum=0.0)

            first = _run_cli(["run_mlops.py", "run", "--pipeline-config", str(pipeline_cfg), "--lifecycle-config", str(lifecycle_cfg)])
            second = _run_cli(["run_mlops.py", "run", "--pipeline-config", str(pipeline_cfg), "--lifecycle-config", str(lifecycle_cfg)])

            first_manifest = _load_manifest(artifacts_dir, first["run_id"])
            second_manifest = _load_manifest(artifacts_dir, second["run_id"])
            self.assertEqual(first_manifest["versions"]["embedding_version"], second_manifest["versions"]["embedding_version"])

    def test_changed_embedding_settings_changes_embedding_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            data_dir = tmp_root / "data"
            artifacts_dir = tmp_root / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            _write_catalog(data_dir / "mini_catalog.json")
            _write_user_events(data_dir / "user1_activity.json")
            first_cfg = tmp_root / "pipeline_first.yaml"
            second_cfg = tmp_root / "pipeline_second.yaml"
            lifecycle_cfg = tmp_root / "lifecycle.yaml"
            _write_pipeline_config(first_cfg, data_dir, artifacts_dir, n_components=4)
            _write_pipeline_config(second_cfg, data_dir, artifacts_dir, n_components=3)
            _write_lifecycle_config(lifecycle_cfg, artifacts_dir, ild_minimum=0.0)

            first = _run_cli(["run_mlops.py", "run", "--pipeline-config", str(first_cfg), "--lifecycle-config", str(lifecycle_cfg)])
            second = _run_cli(["run_mlops.py", "run", "--pipeline-config", str(second_cfg), "--lifecycle-config", str(lifecycle_cfg)])

            first_manifest = _load_manifest(artifacts_dir, first["run_id"])
            second_manifest = _load_manifest(artifacts_dir, second["run_id"])
            self.assertNotEqual(first_manifest["versions"]["embedding_version"], second_manifest["versions"]["embedding_version"])

    def test_changed_slot1_config_changes_slot1_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            data_dir = tmp_root / "data"
            artifacts_dir = tmp_root / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            _write_catalog(data_dir / "mini_catalog.json")
            _write_user_events(data_dir / "user1_activity.json")
            first_cfg = tmp_root / "pipeline_first.yaml"
            second_cfg = tmp_root / "pipeline_second.yaml"
            lifecycle_cfg = tmp_root / "lifecycle.yaml"
            _write_pipeline_config(first_cfg, data_dir, artifacts_dir, min_prob_threshold=0.55)
            _write_pipeline_config(second_cfg, data_dir, artifacts_dir, min_prob_threshold=0.70)
            _write_lifecycle_config(lifecycle_cfg, artifacts_dir, ild_minimum=0.0)

            first = _run_cli(["run_mlops.py", "run", "--pipeline-config", str(first_cfg), "--lifecycle-config", str(lifecycle_cfg)])
            second = _run_cli(["run_mlops.py", "run", "--pipeline-config", str(second_cfg), "--lifecycle-config", str(lifecycle_cfg)])

            first_manifest = _load_manifest(artifacts_dir, first["run_id"])
            second_manifest = _load_manifest(artifacts_dir, second["run_id"])
            self.assertNotEqual(first_manifest["versions"]["slot1_version"], second_manifest["versions"]["slot1_version"])

    def test_changed_data_snapshot_changes_slot1_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            data_dir = tmp_root / "data"
            artifacts_dir = tmp_root / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            _write_catalog(data_dir / "mini_catalog.json")
            user_events_path = data_dir / "user1_activity.json"
            _write_user_events(user_events_path, extra_eval_event=False)
            pipeline_cfg = tmp_root / "pipeline.yaml"
            lifecycle_cfg = tmp_root / "lifecycle.yaml"
            _write_pipeline_config(pipeline_cfg, data_dir, artifacts_dir)
            _write_lifecycle_config(lifecycle_cfg, artifacts_dir, ild_minimum=0.0)

            first = _run_cli(["run_mlops.py", "run", "--pipeline-config", str(pipeline_cfg), "--lifecycle-config", str(lifecycle_cfg)])
            _write_user_events(user_events_path, extra_eval_event=True)
            second = _run_cli(["run_mlops.py", "run", "--pipeline-config", str(pipeline_cfg), "--lifecycle-config", str(lifecycle_cfg)])

            first_manifest = _load_manifest(artifacts_dir, first["run_id"])
            second_manifest = _load_manifest(artifacts_dir, second["run_id"])
            self.assertNotEqual(first_manifest["versions"]["slot1_version"], second_manifest["versions"]["slot1_version"])

    def test_promoting_second_deployment_supersedes_previous(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            data_dir = tmp_root / "data"
            artifacts_dir = tmp_root / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            _write_catalog(data_dir / "mini_catalog.json")
            _write_user_events(data_dir / "user1_activity.json")
            pipeline_cfg = tmp_root / "pipeline.yaml"
            lifecycle_cfg = tmp_root / "lifecycle.yaml"
            _write_pipeline_config(pipeline_cfg, data_dir, artifacts_dir)
            _write_lifecycle_config(lifecycle_cfg, artifacts_dir, ild_minimum=0.0)

            first = _run_cli(["run_mlops.py", "run", "--pipeline-config", str(pipeline_cfg), "--lifecycle-config", str(lifecycle_cfg)])
            _run_cli(["run_mlops.py", "promote", "--run-id", first["run_id"], "--lifecycle-config", str(lifecycle_cfg)])

            second = _run_cli(["run_mlops.py", "run", "--pipeline-config", str(pipeline_cfg), "--lifecycle-config", str(lifecycle_cfg)])
            _run_cli(["run_mlops.py", "promote", "--run-id", second["run_id"], "--lifecycle-config", str(lifecycle_cfg)])

            cfg = load_yaml_config(lifecycle_cfg)
            registry_paths = resolve_registry_paths(artifacts_dir, cfg)
            active_deployment = json.loads(registry_paths["active_deployment"].read_text(encoding="utf-8"))
            self.assertEqual(active_deployment["run_id"], second["run_id"])

            first_manifest = _load_manifest(artifacts_dir, first["run_id"])
            version_rows = read_jsonl(registry_paths["version_registry"])
            superseded = [
                row
                for row in version_rows
                if row["version_type"] == "deployment"
                and row["version"] == first_manifest["versions"]["deployment_version"]
                and row["version_status"] == "superseded"
            ]
            self.assertEqual(len(superseded), 1)

    def test_promotion_rejects_supervised_run_missing_model_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            data_dir = tmp_root / "data"
            artifacts_dir = tmp_root / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            _write_catalog(data_dir / "mini_catalog.json")
            _write_user_events(data_dir / "user1_activity.json")
            pipeline_cfg = tmp_root / "pipeline.yaml"
            lifecycle_cfg = tmp_root / "lifecycle.yaml"
            _write_pipeline_config(pipeline_cfg, data_dir, artifacts_dir, slot1_model="logistic")
            _write_lifecycle_config(lifecycle_cfg, artifacts_dir, ild_minimum=0.0)

            with patch("src.pipeline.train_slot1_logistic_model", return_value=_mock_logistic_bundle()):
                payload = _run_cli(
                    [
                        "run_mlops.py",
                        "run",
                        "--pipeline-config",
                        str(pipeline_cfg),
                        "--lifecycle-config",
                        str(lifecycle_cfg),
                    ]
                )

            model_path = artifacts_dir / "runs" / payload["run_id"] / "models" / "slot1_model.joblib"
            self.assertTrue(model_path.exists())
            model_path.unlink()

            _run_cli(
                [
                    "run_mlops.py",
                    "promote",
                    "--run-id",
                    payload["run_id"],
                    "--lifecycle-config",
                    str(lifecycle_cfg),
                ]
            )

            manifest = _load_manifest(artifacts_dir, payload["run_id"])
            report = _load_report(artifacts_dir, payload["run_id"])
            self.assertEqual(manifest["promotion_status"], "rejected")
            self.assertFalse(report["promotion_applied"])
            self.assertTrue(
                any(check["artifact"] == "slot1_model.joblib" and not check["passed"] for check in report["artifact_checks"])
            )

    def test_promotion_failure_keeps_active_deployment_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            data_dir = tmp_root / "data"
            artifacts_dir = tmp_root / "artifacts"
            data_dir.mkdir(parents=True, exist_ok=True)

            _write_catalog(data_dir / "mini_catalog.json")
            _write_user_events(data_dir / "user1_activity.json")
            pipeline_cfg = tmp_root / "pipeline.yaml"
            permissive_cfg = tmp_root / "lifecycle.yaml"
            strict_cfg = tmp_root / "lifecycle_strict.yaml"
            _write_pipeline_config(pipeline_cfg, data_dir, artifacts_dir)
            _write_lifecycle_config(permissive_cfg, artifacts_dir, ild_minimum=0.0)
            _write_lifecycle_config(strict_cfg, artifacts_dir, ild_minimum=1.1)

            baseline = _run_cli(["run_mlops.py", "run", "--pipeline-config", str(pipeline_cfg), "--lifecycle-config", str(permissive_cfg)])
            _run_cli(["run_mlops.py", "promote", "--run-id", baseline["run_id"], "--lifecycle-config", str(permissive_cfg)])

            candidate = _run_cli(["run_mlops.py", "run", "--pipeline-config", str(pipeline_cfg), "--lifecycle-config", str(strict_cfg)])
            _run_cli(["run_mlops.py", "promote", "--run-id", candidate["run_id"], "--lifecycle-config", str(strict_cfg)])

            cfg = load_yaml_config(permissive_cfg)
            registry_paths = resolve_registry_paths(artifacts_dir, cfg)
            active_deployment = json.loads(registry_paths["active_deployment"].read_text(encoding="utf-8"))
            self.assertEqual(active_deployment["run_id"], baseline["run_id"])

            candidate_manifest = _load_manifest(artifacts_dir, candidate["run_id"])
            candidate_report = _load_report(artifacts_dir, candidate["run_id"])
            self.assertEqual(candidate_manifest["promotion_status"], "rejected")
            self.assertFalse(candidate_report["promotion_applied"])
