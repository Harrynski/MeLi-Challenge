# Local-First MLOps Lifecycle

This branch adds a thin lifecycle layer around the existing recommender instead of rewriting the pipeline. The current `src/pipeline.py` remains the source of truth for data loading, model selection, embedding creation, recommendation generation, and offline evaluation. The new `run_mlops.py` wrapper adds the operational pieces we want to show in the interview:

- immutable run identifiers,
- run manifests,
- local registries,
- manual promotion,
- versioned slot-1 and embedding assets,
- Airflow-ready orchestration contracts.

## Why this shape

The project is still best described as a scheduled batch pipeline, not an online serving system. The local MLOps design therefore optimizes for:

- reproducibility,
- easy local testing,
- low setup overhead,
- a clean story for later productionization.

The wrapper is intentionally file-based. Every run produces the existing recommendation and evaluation artifacts, plus lifecycle metadata under:

- `artifacts/runs/<RUN_ID>/run_manifest.json`
- `artifacts/runs/<RUN_ID>/promotion_report.json`
- `artifacts/runs/<RUN_ID>/models/slot1_model.joblib` or `slot1_model.cbm` for supervised Slot-1 runs
- `artifacts/mlops/run_registry.jsonl`
- `artifacts/mlops/version_registry.jsonl`
- `artifacts/mlops/active_deployment.json`

## Lifecycle Flow

1. `run_mlops.py run` executes the pipeline and captures immutable run context.
2. A run manifest is written with git state, config hashes, data snapshot signature, metrics, artifact hashes, derived component versions, and supervised model artifact metadata when Slot-1 is learned.
3. The run is appended to the local registries.
4. `run_mlops.py report` evaluates the run against the current active deployment without changing the active deployment.
5. `run_mlops.py promote` performs the same checks and, if they pass, marks the run as the active local deployment by referencing the winning run's persisted model artifact instead of copying it.

## Versioning Contract

- `run_version = run/<RUN_ID>`
- `data_version = data/<data_snapshot_signature_prefix>`
- `slot1_version = slot1/<active_model>/<data_signature_prefix>/<slot1_config_hash_prefix>`
- `embedding_version = embeddings/<provider>/<model_name>/<catalog_signature_prefix>/<provider_settings_hash_prefix>`
- `discovery_version = discovery/<pipeline_config_hash_prefix>`
- `deployment_version = deployment/<deployment_name>/<RUN_ID>`

This keeps embeddings first-class while also making learned Slot-1 binaries explicit run artifacts. The logical Slot-1 version stays config-and-data based, and the actual model file is tracked via artifact hash and path.

## Local Commands

Run a tracked batch:

```bash
.venv/bin/python run_mlops.py run \
  --pipeline-config configs/default.yaml \
  --lifecycle-config configs/mlops_local.yaml
```

Generate a readiness report:

```bash
.venv/bin/python run_mlops.py report \
  --run-id <RUN_ID> \
  --lifecycle-config configs/mlops_local.yaml
```

Promote a run:

```bash
.venv/bin/python run_mlops.py promote \
  --run-id <RUN_ID> \
  --lifecycle-config configs/mlops_local.yaml
```

## Why manual promotion

For the interview scope, manual promotion is the safest middle ground:

- every run is tracked,
- gates are still enforced,
- but activation remains an explicit decision.

That is simple enough for local testing while still demonstrating a real lifecycle.
