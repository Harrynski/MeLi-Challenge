# User Guide

This guide explains how to use the project end to end: local setup, baseline runs, supervised model training, embedding experiments, Docker, the local-first MLOps lifecycle, tests, and the optional Airflow flow.

## What This Project Does

The repository builds a personalized 5-item carousel per user:

- Slot 1 predicts the most likely repurchase item.
- Slots 2-5 generate discovery recommendations.
- The pipeline writes recommendations, offline metrics, retrieval diagnostics, and optional supervised Slot-1 model artifacts.
- A local-first MLOps wrapper tracks runs, validates metrics, registers versions, and supports manual promotion.

## Recommended Environment

Use the repo root as your working directory for every command in this guide.

Recommended local runtime:

- Python `3.11`
- `git`
- `docker` and `docker compose` if you want the containerized flow

Notes:

- The repo includes a `Dockerfile` built on `python:3.11-slim`, so Python `3.11` is the safest local choice too.
- `.env` is auto-loaded by both `run.py` and `run_mlops.py`.
- Some embedding modes need network access on the first run.

## Project Entry Points

Main commands:

- `python run.py --config <CONFIG>`: run the recommender pipeline directly
- `python run_mlops.py <SUBCOMMAND>`: run the tracked lifecycle wrapper

Useful config files:

| File | Purpose |
| --- | --- |
| `configs/default.yaml` | Baseline pipeline with heuristic Slot-1 and TF-IDF + SVD embeddings |
| `configs/logistic.yaml` | Supervised logistic Slot-1 run |
| `configs/catboost.yaml` | Supervised CatBoost Slot-1 run |
| `configs/e5_local.yaml` | Local dense embedding experiment with `sentence_transformers` |
| `configs/gemini_free.yaml` | Gemini OpenAI-compatible embedding run |
| `configs/gemini_free_small.yaml` | Smaller, cheaper Gemini embedding scope |
| `configs/mlops_local.yaml` | Local lifecycle, promotion gates, registries, and Airflow-oriented settings |

## 1. Local Installation

Create and activate the virtual environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Optional Airflow extras:

```bash
pip install -r requirements-airflow.txt
```

Troubleshooting (macOS): if the Airflow install fails trying to compile `google-re2` with an error like `fatal error: 'absl/strings/string_view.h' file not found`, it usually means pip fell back to building a C++ extension from source. The two most reliable fixes are:

- Use Python 3.11 for your `.venv` (this matches the repo `Dockerfile`) and upgrade pip so wheels are preferred.
- If you still need Airflow locally, install it using Apache Airflow's official constraints file for your exact Airflow + Python version (Airflow recommends this to avoid brittle source builds). Example pattern:

```bash
AIRFLOW_VERSION=2.10.0
PYTHON_VERSION=3.11
pip install "apache-airflow==${AIRFLOW_VERSION}" \
  --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PYTHON_VERSION}.txt"
```

The main Python dependencies are:

- `numpy`
- `pandas`
- `scikit-learn`
- `joblib`
- `sentence-transformers`
- `catboost`
- `PyYAML`

## 2. Local Secrets And API Keys

If you want to run the Gemini embedding configs:

```bash
cp .env.example .env
```

Then set:

```bash
GEMINI_API_KEY=...
```

Notes:

- You do not need to `export` the key manually if it is present in `.env`.
- Existing shell environment variables take precedence over `.env`.

## 3. Data And Artifact Layout

Expected input data:

- Catalog NDJSON: `data/MLA_150K_2025.json`
- User histories: `data/user*_activity.json`

Generated outputs:

- Latest convenience outputs under `artifacts/`
- Run-scoped snapshots under `artifacts/runs/<RUN_ID>/`

Common artifacts:

- `artifacts/recommendations.json`
- `artifacts/metrics.json`
- `artifacts/retrieval_metrics.json`
- `artifacts/slot1_model_report.json`
- `artifacts/slot1_horizon_report.json`
- `artifacts/item_embeddings.npy`
- `artifacts/item_embedding_index.json`

Supervised Slot-1 model artifacts are run-scoped:

- Logistic: `artifacts/runs/<RUN_ID>/models/slot1_model.joblib`
- CatBoost: `artifacts/runs/<RUN_ID>/models/slot1_model.cbm`

## 4. Fastest Local Start

Run the baseline pipeline:

```bash
. .venv/bin/activate
python run.py --config configs/default.yaml
```

This uses:

- heuristic Slot-1
- TF-IDF + SVD embeddings
- retrieval + weighted scoring + MMR for discovery

Check the outputs:

```bash
ls artifacts
python -m json.tool artifacts/metrics.json
python -m json.tool artifacts/recommendations.json
```

## 5. Running The Recommender With Different Configs

### Baseline Heuristic Run

```bash
python run.py --config configs/default.yaml
```

Behavior:

- Slot-1 stays heuristic
- no persisted Slot-1 model binary is created

### Logistic Slot-1 Training Run

```bash
python run.py --config configs/logistic.yaml
```

Behavior:

- trains a supervised logistic Slot-1 model
- writes the usual run artifacts
- persists `slot1_model.joblib` inside the run folder

### CatBoost Slot-1 Training Run

```bash
python run.py --config configs/catboost.yaml
```

Behavior:

- trains a supervised CatBoost Slot-1 model
- persists `slot1_model.cbm` inside the run folder

If `catboost` is not installed correctly, the pipeline should fail with a clear dependency error.

### Override Slot-1 From The CLI

You can override the config’s Slot-1 mode directly:

```bash
python run.py --config configs/default.yaml --slot1-model logistic
python run.py --config configs/default.yaml --slot1-model catboost
```

### Local Dense Embedding Run

```bash
python run.py --config configs/e5_local.yaml
```

Behavior:

- keeps the same recommender architecture
- swaps the semantic provider to `sentence_transformers`
- first run downloads model weights from Hugging Face

### Gemini API Embedding Run

```bash
python run.py --config configs/gemini_free.yaml
```

Behavior:

- uses the OpenAI-compatible Gemini embeddings endpoint
- requires `GEMINI_API_KEY`
- uses `train_candidate_union` embedding scope
- supports resumable partial embedding checkpoints

### Smaller Gemini Benchmark Run

```bash
python run.py --config configs/gemini_free_small.yaml
```

Behavior:

- same Gemini provider path
- adds `embeddings.scope_max_items: 1000`
- useful when you want a cheaper, smaller API-backed run

### Discovery Weight Tuning Run

```bash
python run_discovery_tuning.py --config configs/default.yaml
```

Behavior:

- runs forward-chaining temporal tuning for discovery weights
- optimizes for `ndcg@4` with `hit@4` tie-breaks
- enforces guardrails for `candidate_recall` and `ild@4`
- writes `artifacts/discovery_weights.json` plus tuning reports

To consume learned weights in pipeline runs, set:

```yaml
discovery_weights:
  mode: learned
  learned_weights_path: discovery_weights.json
```

## 6. How Model Training Works

Slot-1 supports three modes:

- `heuristic`
- `logistic`
- `catboost`

The supervised Slot-1 paths:

- build training rows from rolling historical snapshots
- use forward-chaining validation
- compare horizon candidates from `rolling_windows.horizon_grid_days`
- keep the configured final horizon for the actual final fit
- write a `slot1_horizon_report.json` artifact when a supervised path is used

Relevant config blocks:

- `slot1`
- `rolling_windows`
- `slot1_validation`
- `slot1_logistic`
- `slot1_catboost`

Important practical rule:

- `configs/default.yaml` will not create a model artifact because it keeps `slot1.model: heuristic`

## 7. Local-First MLOps Workflow

The lifecycle wrapper sits on top of the same pipeline and adds:

- immutable `run_id`s
- `airflow_context.json`
- `pipeline_summary.json`
- `run_manifest.json`
- `promotion_report.json`
- `lifecycle_report.json`
- append-only local registries
- manual promotion by default

### Full Tracked Run

```bash
. .venv/bin/activate
python run_mlops.py run \
  --pipeline-config configs/default.yaml \
  --lifecycle-config configs/mlops_local.yaml
```

This does the full sequence:

1. prepare context
2. run pipeline
3. validate metrics
4. register versions
5. evaluate promotion
6. publish report

### Full Tracked Run With Supervised Slot-1

```bash
python run_mlops.py run \
  --pipeline-config configs/logistic.yaml \
  --lifecycle-config configs/mlops_local.yaml
```

This is the best quick check when you want both:

- lifecycle metadata
- a persisted Slot-1 model artifact

### Extract The Run ID

If you want to keep the JSON payload:

```bash
mkdir -p tmp/manual-runs

python run_mlops.py run \
  --pipeline-config configs/logistic.yaml \
  --lifecycle-config configs/mlops_local.yaml \
  | tee tmp/manual-runs/logistic_run.json
```

Then extract the `run_id`:

```bash
RUN_ID=$(.venv/bin/python -c "import json; print(json.load(open('tmp/manual-runs/logistic_run.json'))['run_id'])")
echo "$RUN_ID"
```

### Validate A Completed Run

```bash
python run_mlops.py validate \
  --run-id <RUN_ID> \
  --lifecycle-config configs/mlops_local.yaml
```

`report` is a backward-compatible alias:

```bash
python run_mlops.py report \
  --run-id <RUN_ID> \
  --lifecycle-config configs/mlops_local.yaml
```

### Register Versions Explicitly

```bash
python run_mlops.py register-versions \
  --run-id <RUN_ID> \
  --lifecycle-config configs/mlops_local.yaml
```

### Promote A Validated Run

```bash
python run_mlops.py promote \
  --run-id <RUN_ID> \
  --lifecycle-config configs/mlops_local.yaml
```

Dry-run promotion without applying it:

```bash
python run_mlops.py promote \
  --run-id <RUN_ID> \
  --lifecycle-config configs/mlops_local.yaml \
  --no-apply
```

### Publish The Final Lifecycle Report

```bash
python run_mlops.py publish-report \
  --run-id <RUN_ID> \
  --lifecycle-config configs/mlops_local.yaml
```

### MLOps Files To Inspect

Run-scoped:

- `artifacts/runs/<RUN_ID>/airflow_context.json`
- `artifacts/runs/<RUN_ID>/pipeline_summary.json`
- `artifacts/runs/<RUN_ID>/run_manifest.json`
- `artifacts/runs/<RUN_ID>/promotion_report.json`
- `artifacts/runs/<RUN_ID>/lifecycle_report.json`

Registry-level:

- `artifacts/mlops/run_registry.jsonl`
- `artifacts/mlops/version_registry.jsonl`
- `artifacts/mlops/active_deployment.json`

## 8. Docker Usage

### Build The Image

```bash
docker build -t meli-recommender .
```

The image:

- uses `python:3.11-slim`
- installs `requirements.txt`
- defaults to running `run_mlops.py run --pipeline-config configs/default.yaml --lifecycle-config configs/mlops_local.yaml`

### Run The Default Container Command

If you want outputs written back to your host repo, mount the project directory:

```bash
docker run --rm \
  -v "$PWD:/app" \
  -w /app \
  meli-recommender
```

### Run A Different Pipeline Config In Docker

```bash
docker run --rm \
  -v "$PWD:/app" \
  -w /app \
  meli-recommender \
  python run.py --config configs/logistic.yaml
```

### Run With Gemini From Docker

Pass the `.env` file or explicit environment variables:

```bash
docker run --rm \
  --env-file .env \
  -v "$PWD:/app" \
  -w /app \
  meli-recommender \
  python run.py --config configs/gemini_free_small.yaml
```

### Docker Compose Shortcut

The repo includes `docker-compose.local.yaml`:

```bash
docker compose -f docker-compose.local.yaml run --rm recommender-batch
```

That compose service:

- builds from the local `Dockerfile`
- mounts the repo into `/app`
- loads variables from `.env`
- mounts a named Hugging Face cache volume

## 9. Optional Airflow Flow

Airflow is optional in this branch.

Install the extra dependencies:

```bash
pip install -r requirements-airflow.txt
```

DAG path:

- `orchestration/airflow/dags/recommender_lifecycle.py`

Smoke test:

```bash
airflow dags test recommender_lifecycle 2026-04-05
```

Important caveat:

- the DAG default params point to `configs/default.yaml`
- that means the default DAG smoke test uses heuristic Slot-1
- it will not create a supervised Slot-1 model file unless you change the params to a supervised config

You can also simulate Airflow-shaped metadata locally without running a scheduler:

```bash
python run_mlops.py run \
  --pipeline-config configs/logistic.yaml \
  --lifecycle-config configs/mlops_local.yaml \
  --orchestration-engine airflow \
  --dag-id recommender_lifecycle \
  --dag-run-id manual__2026-04-05T00:00:00+00:00
```

## 10. Tests

Run the full unit and integration test suite:

```bash
. .venv/bin/activate
PYTHONPYCACHEPREFIX=/tmp/pycache python -m unittest discover -s tests -v
```

Shortcut:

```bash
make test
```

If tests fail immediately with errors like `ModuleNotFoundError: No module named 'pandas'` or `numpy`, install the project dependencies first.

## 11. Makefile Shortcuts

Available commands:

- `make test`
- `make mlops-run`
- `make mlops-prepare-context`
- `make mlops-run-pipeline CONTEXT_PATH=<PATH>`
- `make mlops-validate RUN_ID=<RUN_ID>`
- `make mlops-register-versions RUN_ID=<RUN_ID>`
- `make mlops-report RUN_ID=<RUN_ID>`
- `make mlops-promote RUN_ID=<RUN_ID>`
- `make mlops-docker-run`

Examples:

```bash
make mlops-run
make mlops-validate RUN_ID=20260405T131059Z
make mlops-promote RUN_ID=20260405T131059Z
make mlops-docker-run
```

## 12. Troubleshooting

### No Slot-1 Model File Was Created

Expected when using:

- `configs/default.yaml`
- any other config with `slot1.model: heuristic`

Use:

- `configs/logistic.yaml`
- `configs/catboost.yaml`

### CatBoost Run Fails

Make sure you installed:

```bash
pip install -r requirements.txt
```

### First `e5_local` Run Is Slow

Expected. It downloads the SentenceTransformers model weights the first time.

### Gemini Run Fails For Missing Key Or Network Issues

Check:

- `.env` exists
- `GEMINI_API_KEY` is set
- your network access is available
- the provider has not hit a quota window

API-backed embedding builds support resumable partial checkpoints, so rerunning the same config can continue progress instead of starting over.

### Promotion Does Not Apply

Promotion is manual by default and still depends on the gates in `configs/mlops_local.yaml`. Check:

- `artifacts/runs/<RUN_ID>/promotion_report.json`
- `artifacts/runs/<RUN_ID>/run_manifest.json`
- `artifacts/mlops/active_deployment.json`

## 13. Suggested Workflows

### Workflow A: Quick Baseline

1. Install dependencies.
2. Run `python run.py --config configs/default.yaml`.
3. Inspect `artifacts/metrics.json` and `artifacts/recommendations.json`.

### Workflow B: Verify Supervised Slot-1 Training

1. Run `python run.py --config configs/logistic.yaml`.
2. Find the latest run under `artifacts/runs/`.
3. Confirm `models/slot1_model.joblib` exists.
4. Inspect `slot1_model_report.json` and `slot1_horizon_report.json`.

### Workflow C: Verify The MLOps Lifecycle

1. Run `python run_mlops.py run --pipeline-config configs/logistic.yaml --lifecycle-config configs/mlops_local.yaml`.
2. Inspect the run manifest and promotion report.
3. Promote the run manually with `python run_mlops.py promote --run-id <RUN_ID> --lifecycle-config configs/mlops_local.yaml`.
4. Confirm `artifacts/mlops/active_deployment.json` points to the run-scoped model artifact.

### Workflow D: Compare Discovery Embeddings

1. Run the baseline `configs/default.yaml`.
2. Run `configs/e5_local.yaml`.
3. Run `configs/gemini_free_small.yaml` if you have a Gemini key.
4. Compare `artifacts/runs/<RUN_ID>/metrics.json`.
5. Compare `artifacts/runs/<RUN_ID>/retrieval_metrics.json`.

## 14. Related Docs

- [README.md](README.md)
- [AGENTS.md](AGENTS.md)
- [discussion/08_model_training_runbook.md](discussion/08_model_training_runbook.md)
- [discussion/06_mlops_local.md](discussion/06_mlops_local.md)
- [discussion/07_cloud_agnostic_mlops.md](discussion/07_cloud_agnostic_mlops.md)
- [discussion/05_gemini_free_small.md](discussion/05_gemini_free_small.md)
- [orchestration/airflow/README.md](orchestration/airflow/README.md)
- [orchestration/airflow/versioning_contract.md](orchestration/airflow/versioning_contract.md)
