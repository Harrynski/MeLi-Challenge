import importlib.util
import unittest
from pathlib import Path


class AirflowContractTests(unittest.TestCase):
    def test_dag_contract_imports_and_matches_expected_shape(self) -> None:
        dag_path = (
            Path(__file__).resolve().parents[1]
            / "orchestration"
            / "airflow"
            / "dags"
            / "recommender_lifecycle.py"
        )
        spec = importlib.util.spec_from_file_location("recommender_lifecycle_dag", dag_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        contract = module.DAG_CONTRACT
        self.assertEqual(contract["dag_id"], "recommender_lifecycle")
        self.assertEqual(
            contract["task_sequence"],
            [
                "prepare_context",
                "run_pipeline",
                "validate_metrics",
                "register_versions",
                "promote_candidate",
                "publish_report",
            ],
        )
        self.assertEqual(
            contract["params"],
            {
                "pipeline_config": "configs/default.yaml",
                "lifecycle_config": "configs/mlops_local.yaml",
                "slot1_model": None,
                "promote_on_success": False,
            },
        )

        self.assertEqual(contract["dependencies"]["prepare_context"], ["run_pipeline"])
        self.assertEqual(contract["dependencies"]["run_pipeline"], ["validate_metrics"])
        self.assertEqual(contract["dependencies"]["validate_metrics"], ["register_versions"])
        self.assertEqual(contract["dependencies"]["register_versions"], ["promote_candidate"])
        self.assertEqual(contract["dependencies"]["promote_candidate"], ["publish_report"])

        allowed_keys = {
            "run_id",
            "context_path",
            "pipeline_summary_path",
            "manifest_path",
            "promotion_report_path",
            "decision",
            "all_checks_passed",
            "run_registry_path",
            "version_registry_path",
            "version_status",
            "promotion_status",
            "promotion_applied",
            "active_deployment_path",
            "lifecycle_report_path",
        }
        for task_id, keys in contract["xcom_contract"].items():
            self.assertTrue(keys, f"{task_id} should declare an XCom contract")
            self.assertTrue(set(keys) <= allowed_keys)

        if module.AIRFLOW_AVAILABLE:
            self.assertIsNotNone(module.dag)
            self.assertEqual(sorted(module.dag.task_ids), sorted(contract["task_sequence"]))
