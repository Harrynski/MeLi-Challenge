from __future__ import annotations

from src.mlops.reporting import (
    prepare_context,
    promote_candidate_task,
    publish_report_task,
    register_versions_task,
    run_pipeline_task,
    validate_metrics_task,
)


DAG_ID = "recommender_lifecycle"
TASK_SEQUENCE = [
    "prepare_context",
    "run_pipeline",
    "validate_metrics",
    "register_versions",
    "promote_candidate",
    "publish_report",
]
DAG_PARAMS = {
    "pipeline_config": "configs/default.yaml",
    "lifecycle_config": "configs/mlops_local.yaml",
    "slot1_model": None,
    "promote_on_success": False,
}


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def build_dag_contract() -> dict:
    xcom_contract = {
        "prepare_context": ["run_id", "context_path"],
        "run_pipeline": ["run_id", "pipeline_summary_path"],
        "validate_metrics": ["run_id", "manifest_path", "promotion_report_path", "decision", "all_checks_passed"],
        "register_versions": ["run_id", "manifest_path", "promotion_report_path", "run_registry_path", "version_registry_path", "version_status"],
        "promote_candidate": ["run_id", "promotion_report_path", "promotion_status", "promotion_applied", "active_deployment_path"],
        "publish_report": ["run_id", "lifecycle_report_path"],
    }
    return {
        "dag_id": DAG_ID,
        "task_sequence": list(TASK_SEQUENCE),
        "params": dict(DAG_PARAMS),
        "xcom_contract": xcom_contract,
        "dependencies": {
            "prepare_context": ["run_pipeline"],
            "run_pipeline": ["validate_metrics"],
            "validate_metrics": ["register_versions"],
            "register_versions": ["promote_candidate"],
            "promote_candidate": ["publish_report"],
            "publish_report": [],
        },
    }


AIRFLOW_AVAILABLE = False
dag = None

try:  # pragma: no cover - exercised only when Airflow is installed locally
    from airflow.decorators import dag as airflow_dag
    from airflow.decorators import task
    import pendulum

    AIRFLOW_AVAILABLE = True

    @airflow_dag(
        dag_id=DAG_ID,
        schedule="@daily",
        start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
        catchup=False,
        params=DAG_PARAMS,
        tags=["mlops", "recommender"],
    )
    def recommender_lifecycle():
        @task(task_id="prepare_context")
        def prepare_context_airflow(
            pipeline_config: str,
            lifecycle_config: str,
            slot1_model: str | None,
            promote_on_success: bool,
            dag_run_id: str,
        ) -> dict:
            return prepare_context(
                pipeline_config_path=pipeline_config,
                lifecycle_config_path=lifecycle_config,
                slot1_model_override=None if str(slot1_model).strip().lower() in {"", "none", "null"} else str(slot1_model),
                orchestration_engine="airflow",
                dag_id=DAG_ID,
                dag_run_id=dag_run_id,
                attempt=1,
                promote_on_success=_as_bool(promote_on_success),
            )

        @task(task_id="run_pipeline")
        def run_pipeline_airflow(context_payload: dict) -> dict:
            return run_pipeline_task(context_payload["context_path"])

        @task(task_id="validate_metrics")
        def validate_metrics_airflow(run_payload: dict, lifecycle_config: str) -> dict:
            return validate_metrics_task(run_id=run_payload["run_id"], lifecycle_config_path=lifecycle_config)

        @task(task_id="register_versions")
        def register_versions_airflow(validation_payload: dict, lifecycle_config: str) -> dict:
            return register_versions_task(run_id=validation_payload["run_id"], lifecycle_config_path=lifecycle_config)

        @task(task_id="promote_candidate")
        def promote_candidate_airflow(validation_payload: dict, lifecycle_config: str, promote_on_success: bool) -> dict:
            return promote_candidate_task(
                run_id=validation_payload["run_id"],
                lifecycle_config_path=lifecycle_config,
                apply_promotion=_as_bool(promote_on_success),
            )

        @task(task_id="publish_report")
        def publish_report_airflow(validation_payload: dict, lifecycle_config: str) -> dict:
            return publish_report_task(run_id=validation_payload["run_id"], lifecycle_config_path=lifecycle_config)

        context_payload = prepare_context_airflow(
            pipeline_config="{{ params.pipeline_config }}",
            lifecycle_config="{{ params.lifecycle_config }}",
            slot1_model="{{ params.slot1_model }}",
            promote_on_success="{{ params.promote_on_success }}",
            dag_run_id="{{ dag_run.run_id }}",
        )
        run_payload = run_pipeline_airflow(context_payload)
        validation_payload = validate_metrics_airflow(run_payload, "{{ params.lifecycle_config }}")
        registration_payload = register_versions_airflow(validation_payload, "{{ params.lifecycle_config }}")
        promotion_payload = promote_candidate_airflow(
            validation_payload,
            "{{ params.lifecycle_config }}",
            "{{ params.promote_on_success }}",
        )
        publish_report_airflow(validation_payload, "{{ params.lifecycle_config }}")

    dag = recommender_lifecycle()
except ImportError:
    AIRFLOW_AVAILABLE = False
    dag = None


DAG_CONTRACT = build_dag_contract()
