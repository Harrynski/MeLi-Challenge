# Airflow Versioning Contract

When Airflow is introduced later, it should read and write the same lifecycle files already used by the local CLI wrapper.

## Inputs

- pipeline config path
- lifecycle config path
- optional slot-1 override
- current active deployment from `artifacts/mlops/active_deployment.json`

## Task Responsibilities

### `prepare_context`

- resolve config paths
- capture execution timestamp
- derive one retry-stable `run_id`
- resolve target artifact directories
- write `artifacts/runs/<run_id>/airflow_context.json`

### `run_pipeline`

- execute the pipeline with the `run_id` from `prepare_context`
- write `pipeline_summary.json`
- create a supervised Slot-1 model artifact under `artifacts/runs/<run_id>/models/` when the active Slot-1 path is learned
- expose only `run_id` and `pipeline_summary_path`

### `validate_metrics`

- build or refresh `run_manifest.json`
- execute the same promotion checks as `run_mlops.py validate`
- write or refresh `promotion_report.json`

### `register_versions`

- append immutable records to:
  - `run_registry.jsonl`
  - `version_registry.jsonl`
- use deterministic `event_id` values so task retries are idempotent

### `promote_candidate`

- call the same logic as `run_mlops.py promote`
- update `active_deployment.json` only if all checks pass
- mark the previous active deployment version as `superseded`
- store the promoted Slot-1 model artifact reference instead of copying the model binary

### `publish_report`

- surface the final decision and metric summary to logs, notifications, or dashboard sinks
- write `lifecycle_report.json`

## DAG Params

- `pipeline_config`
- `lifecycle_config`
- `slot1_model`
- `promote_on_success` defaulting to `false`

## Non-Goals

- No Airflow-specific registry schema
- No separate Airflow-only version format
- No vendor-specific storage assumptions
- No duplicate deployment copy of the model artifact

Airflow should orchestrate the lifecycle, not redefine it.
