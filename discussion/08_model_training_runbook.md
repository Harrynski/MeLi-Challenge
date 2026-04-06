# Model Training And Logging Runbook

This runbook is the fastest way to verify the new supervised Slot-1 artifact flow on branch `experiment/mlops-lifecycle`.

The important detail is that `configs/default.yaml` uses `slot1.model: heuristic`, so it will not create a persisted model file. To test model persistence, use `configs/logistic.yaml` or `configs/catboost.yaml`.

## 1. Prepare The Environment

Run everything from the repo root.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

If you want the optional real Airflow smoke test later:

```bash
.venv/bin/pip install -r requirements-airflow.txt
```

## 2. Run A Supervised Training + Lifecycle Pass

This is the recommended happy path because it trains a logistic Slot-1 model, writes the persisted model artifact, and also writes the lifecycle metadata.

```bash
mkdir -p tmp/manual-runs

.venv/bin/python run_mlops.py run \
  --pipeline-config configs/logistic.yaml \
  --lifecycle-config configs/mlops_local.yaml \
  | tee tmp/manual-runs/logistic_run.json
```

Extract the `run_id`:

```bash
RUN_ID=$(.venv/bin/python -c "import json; print(json.load(open('tmp/manual-runs/logistic_run.json'))['run_id'])")
echo "$RUN_ID"
```

## 3. Verify The Model File Exists

The supervised model binary should be inside the run-scoped folder, not in top-level `artifacts/`.

```bash
ls -lah "artifacts/runs/$RUN_ID/models"
```

Expected file for logistic:

```text
artifacts/runs/<RUN_ID>/models/slot1_model.joblib
```

If you run CatBoost instead, the expected file is:

```text
artifacts/runs/<RUN_ID>/models/slot1_model.cbm
```

You can also inspect the model artifact metadata recorded in the Slot-1 report:

```bash
.venv/bin/python -m json.tool "artifacts/runs/$RUN_ID/slot1_model_report.json"
```

Look for:

- `active_model`
- `enabled`
- `model_artifact.created`
- `model_artifact.path`
- `model_artifact.sha256`
- `model_artifact.size_bytes`

## 4. Verify The Lifecycle Logs

These files should exist after the `run_mlops.py run` command:

```text
artifacts/runs/<RUN_ID>/airflow_context.json
artifacts/runs/<RUN_ID>/pipeline_summary.json
artifacts/runs/<RUN_ID>/run_manifest.json
artifacts/runs/<RUN_ID>/promotion_report.json
artifacts/runs/<RUN_ID>/lifecycle_report.json
artifacts/mlops/run_registry.jsonl
artifacts/mlops/version_registry.jsonl
```

Inspect the manifest:

```bash
.venv/bin/python -m json.tool "artifacts/runs/$RUN_ID/run_manifest.json"
```

Confirm that:

- `components.slot1.model_artifact.created` is `true`
- the model artifact is listed in `artifacts`
- `versions.slot1_version` is present

Inspect the promotion report:

```bash
.venv/bin/python -m json.tool "artifacts/runs/$RUN_ID/promotion_report.json"
```

Confirm that the artifact checks include the model file and that the run is at least `validated` before promotion.

Inspect the registry files:

```bash
tail -n 20 artifacts/mlops/run_registry.jsonl
tail -n 20 artifacts/mlops/version_registry.jsonl
```

In the version registry, the Slot-1 rows should include the model binary in `artifact_refs`.

## 5. Promote The Run

The `run` command validates and registers the run, but promotion is still manual by default.

```bash
.venv/bin/python run_mlops.py promote \
  --run-id "$RUN_ID" \
  --lifecycle-config configs/mlops_local.yaml \
  | tee "tmp/manual-runs/promote_$RUN_ID.json"
```

Inspect the active deployment file:

```bash
.venv/bin/python -m json.tool artifacts/mlops/active_deployment.json
```

Confirm that:

- `run_id` matches your promoted run
- `deployment_version` matches the manifest
- `slot1_model_artifact.path` points to the run-scoped model file
- the model file was referenced, not copied somewhere else

## 6. Airflow-Shaped Local Test

If you want to test the Airflow contract without installing and operating a scheduler, run the same lifecycle path with Airflow-style metadata:

```bash
.venv/bin/python run_mlops.py run \
  --pipeline-config configs/logistic.yaml \
  --lifecycle-config configs/mlops_local.yaml \
  --orchestration-engine airflow \
  --dag-id recommender_lifecycle \
  --dag-run-id manual__2026-04-05T00:00:00+00:00 \
  | tee tmp/manual-runs/logistic_airflow_shaped.json
```

This should still create:

- `airflow_context.json`
- `pipeline_summary.json`
- the supervised model artifact under `artifacts/runs/<RUN_ID>/models/`

The main benefit of this path is that it proves the exact same codepath used by the Airflow DAG can create the model file and lifecycle records.

## 7. Optional Real Airflow Smoke

Airflow is optional in this branch. If you installed `requirements-airflow.txt`, you can do a basic DAG smoke test:

```bash
airflow dags test recommender_lifecycle 2026-04-05
```

Important note:

- the current DAG default param points to `configs/default.yaml`
- `configs/default.yaml` is heuristic, so it will not create a supervised model artifact

So if your goal is specifically to verify model-file creation, use the logistic CLI flow above or update the DAG params to point at `configs/logistic.yaml` before running the smoke test.

## 8. Optional CatBoost Variant

If you want to test the CatBoost artifact path instead:

```bash
.venv/bin/python run_mlops.py run \
  --pipeline-config configs/catboost.yaml \
  --lifecycle-config configs/mlops_local.yaml \
  | tee tmp/manual-runs/catboost_run.json
```

Expected model file:

```text
artifacts/runs/<RUN_ID>/models/slot1_model.cbm
```

If CatBoost is not installed correctly, the pipeline should fail with a clear `catboost` dependency error.
