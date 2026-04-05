# Airflow Layout

This folder now contains the real runtime layout for the future lifecycle DAG while still keeping Airflow optional in this branch.

Planned DAG stages:

- `prepare_context`
- `run_pipeline`
- `validate_metrics`
- `register_versions`
- `promote_candidate`
- `publish_report`

Runtime path:

- `orchestration/airflow/dags/recommender_lifecycle.py`

That DAG imports cleanly even when Airflow is not installed. In that case it exposes a `DAG_CONTRACT` object so tests and reviewers can verify task order, params, and XCom payloads without requiring a scheduler.

Optional local runtime:

- install with `pip install -r requirements-airflow.txt`
- run a smoke test with `airflow dags test recommender_lifecycle 2026-04-05`

The `run_pipeline` task uses the same pipeline function as the CLI wrapper, so supervised Slot-1 runs create the same per-run model artifact under `artifacts/runs/<RUN_ID>/models/`.

The existing `.example` file stays as a simplified documentation artifact.
