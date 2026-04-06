from __future__ import annotations

import argparse
import json

from run import load_local_env
from src.mlops.reporting import (
    prepare_context,
    promote_candidate_task,
    publish_report_task,
    register_versions_task,
    run_pipeline_task,
    run_workflow,
    validate_metrics_task,
)


def _add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pipeline-config", default="configs/default.yaml", help="Path to the pipeline YAML config")
    parser.add_argument(
        "--lifecycle-config",
        default="configs/mlops_local.yaml",
        help="Path to the lifecycle YAML config",
    )
    parser.add_argument(
        "--slot1-model",
        choices=["heuristic", "logistic", "catboost"],
        default=None,
        help="Optional override for slot1.model from the pipeline config",
    )
    parser.add_argument("--run-id", default=None, help="Optional deterministic run identifier")
    parser.add_argument(
        "--orchestration-engine",
        default="local_cli",
        help="Execution engine label such as local_cli or airflow",
    )
    parser.add_argument("--dag-id", default=None, help="Optional Airflow DAG id")
    parser.add_argument("--dag-run-id", default=None, help="Optional Airflow DAG run id")
    parser.add_argument("--attempt", type=int, default=1, help="Current task attempt number")
    parser.add_argument(
        "--promote-on-success",
        action="store_true",
        help="Promote the run automatically after validation and registration",
    )


def main() -> None:
    load_local_env()

    parser = argparse.ArgumentParser(description="Run the local-first MLOps lifecycle wrapper")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the full lifecycle flow")
    _add_common_run_args(run_parser)

    prepare_parser = subparsers.add_parser("prepare-context", help="Create or refresh the lifecycle context file")
    _add_common_run_args(prepare_parser)

    run_pipeline_parser = subparsers.add_parser("run-pipeline", help="Execute the recommender pipeline for a prepared context")
    run_pipeline_parser.add_argument("--context-path", required=True, help="Path to airflow_context.json")

    validate_parser = subparsers.add_parser("validate", help="Build the manifest and evaluate promotion gates")
    validate_parser.add_argument("--run-id", required=True, help="Run identifier to validate")
    validate_parser.add_argument(
        "--lifecycle-config",
        default="configs/mlops_local.yaml",
        help="Path to the lifecycle YAML config",
    )

    report_parser = subparsers.add_parser("report", help="Backward-compatible alias for validate")
    report_parser.add_argument("--run-id", required=True, help="Run identifier to validate")
    report_parser.add_argument(
        "--lifecycle-config",
        default="configs/mlops_local.yaml",
        help="Path to the lifecycle YAML config",
    )

    register_parser = subparsers.add_parser("register-versions", help="Register the run and version records")
    register_parser.add_argument("--run-id", required=True, help="Run identifier to register")
    register_parser.add_argument(
        "--lifecycle-config",
        default="configs/mlops_local.yaml",
        help="Path to the lifecycle YAML config",
    )

    promote_parser = subparsers.add_parser("promote", help="Promote a run to the active local deployment")
    promote_parser.add_argument("--run-id", required=True, help="Run identifier to promote")
    promote_parser.add_argument(
        "--lifecycle-config",
        default="configs/mlops_local.yaml",
        help="Path to the lifecycle YAML config",
    )
    promote_parser.add_argument(
        "--no-apply",
        action="store_true",
        help="Evaluate the promotion step without updating the active deployment",
    )

    publish_parser = subparsers.add_parser("publish-report", help="Write the combined lifecycle report")
    publish_parser.add_argument("--run-id", required=True, help="Run identifier to publish")
    publish_parser.add_argument(
        "--lifecycle-config",
        default="configs/mlops_local.yaml",
        help="Path to the lifecycle YAML config",
    )

    args = parser.parse_args()
    if args.command == "run":
        payload = run_workflow(
            pipeline_config_path=args.pipeline_config,
            lifecycle_config_path=args.lifecycle_config,
            slot1_model_override=args.slot1_model,
            run_id=args.run_id,
            orchestration_engine=args.orchestration_engine,
            dag_id=args.dag_id,
            dag_run_id=args.dag_run_id,
            attempt=args.attempt,
            promote_on_success=args.promote_on_success,
        )
    elif args.command == "prepare-context":
        payload = prepare_context(
            pipeline_config_path=args.pipeline_config,
            lifecycle_config_path=args.lifecycle_config,
            slot1_model_override=args.slot1_model,
            run_id=args.run_id,
            orchestration_engine=args.orchestration_engine,
            dag_id=args.dag_id,
            dag_run_id=args.dag_run_id,
            attempt=args.attempt,
            promote_on_success=args.promote_on_success,
        )
    elif args.command == "run-pipeline":
        payload = run_pipeline_task(context_path=args.context_path)
    elif args.command in {"validate", "report"}:
        payload = validate_metrics_task(run_id=args.run_id, lifecycle_config_path=args.lifecycle_config)
    elif args.command == "register-versions":
        payload = register_versions_task(run_id=args.run_id, lifecycle_config_path=args.lifecycle_config)
    elif args.command == "promote":
        payload = promote_candidate_task(
            run_id=args.run_id,
            lifecycle_config_path=args.lifecycle_config,
            apply_promotion=not args.no_apply,
        )
    else:
        payload = publish_report_task(run_id=args.run_id, lifecycle_config_path=args.lifecycle_config)

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
