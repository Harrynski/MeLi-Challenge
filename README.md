# MeLi Challenge Recommender (Slots 1-5)

This repository contains a reproducible Python pipeline to build a personalized 5-item carousel per user:

- **Slot 1:** repurchase propensity using the heuristic cycle model by default, with supervised logistic and CatBoost alternatives on the same temporal feature table. Both supervised paths now share rolling pre-holdout snapshots and forward-chaining validation without random splits.
- **Slots 2-5:** discovery recommendations using heuristic retrieval + semantic embedding expansion + weighted scoring + MMR diversification.
- **Offline evaluation:** temporal split with metrics for slot 1 and slots 2-5.

For an end-to-end setup and operations guide, see [USER_GUIDE.md](USER_GUIDE.md).

## One-Page Modeling Summary

We use an asymmetric two-part recommender because slot goals are different:

- **Slot 1 (repurchase precision):** heuristic repurchase cycle features with configurable heuristic, logistic, or CatBoost ranking at inference time, plus shared rolling time-series validation for the supervised paths.
- **Slots 2-5 (discovery relevance + variety):** candidate retrieval, weighted scoring, and MMR reranking.

Why this is the final choice for this dataset:

- Works with sparse data and very low cross-user overlap.
- Uses only available signals (`buy`/`view` events + catalog metadata).
- Produces deterministic, explainable scores and is easy to evaluate offline.

Detailed rationale and option-by-option review:

- `discussion/01_modeling_design.md` (final modeling review and decision)
- `AGENTS.md` (modeling rationale notes)
- `discussion/03_metrics_and_evals.md` (evaluation framework and metrics)

## Project Structure

- `run.py` - CLI entrypoint.
- `run_mlops.py` - lifecycle wrapper for tracked batch runs, validation, registration, and promotion.
- `configs/default.yaml` - default configuration.
- `configs/e5_local.yaml` - local dense embedding experiment for slots 2-5.
- `configs/logistic.yaml` - logistic slot-1 baseline configuration.
- `configs/catboost.yaml` - CatBoost slot-1 configuration.
- `configs/mlops_local.yaml` - local lifecycle, registry, and promotion configuration.
- `src/io_utils.py` - data loading and catalog feature preparation.
- `src/slot1.py` - slot-1 modeling logic.
- `src/slot1_logistic.py` - supervised logistic slot-1 baseline.
- `src/slot1_catboost.py` - supervised CatBoost slot-1 model.
- `src/rolling_windows.py` - shared rolling-window and forward-chaining helpers for temporal model validation.
- `src/slot1_temporal.py` - slot-1-specific snapshot labeling and temporal training helpers.
- `src/slot1_training.py` - shared supervised slot-1 feature-frame and training-table builders.
- `src/discovery.py` - slots 2-5 retrieval/scoring/reranking.
- `src/embeddings.py` - item embedding artifacts, train-only user embeddings, semantic similarity features.
- `src/eval.py` - split and metrics.
- `src/pipeline.py` - end-to-end orchestration.
- `src/mlops/` - manifests, registries, promotion checks, and Airflow-ready task functions.
- `orchestration/airflow/` - optional Airflow DAG layout and contracts.
- `discussion/08_model_training_runbook.md` - step-by-step supervised model training and lifecycle verification guide.
- `tests/` - unit and integration tests.
- `artifacts/` - generated outputs.

## Requirements

Python 3.9+ (Python 3.11 recommended).

Install dependencies:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

## Run the Pipeline

```bash
. .venv/bin/activate
python run.py --config configs/default.yaml
```

Run logistic slot-1 with the dedicated config:

```bash
python run.py --config configs/logistic.yaml
```

This path trains a supervised Slot-1 model and now persists the model binary under the run-scoped folder.

Run CatBoost slot-1 with the dedicated config:

```bash
python run.py --config configs/catboost.yaml
```

This also creates a persisted supervised Slot-1 model artifact when CatBoost is installed.

Override the slot-1 heuristics directly from the CLI:

```bash
python run.py --config configs/default.yaml --slot1-model catboost
```

Historical slot-1 comparison before the rolling-snapshot redesign:

- Logistic tuned run (`20260404T003419Z`): `slot1_hit@1=0.4`
- CatBoost tuned run (`20260404T011958Z`): `slot1_hit@1=0.6`
- Discovery metrics stayed unchanged in that comparison (`hit@4=0.4`, `recall@4=0.0391`, `ndcg@4=0.0298`, `ild@4=0.9330`)

Outputs:

- `artifacts/recommendations.json`
- `artifacts/metrics.json`
- `artifacts/retrieval_metrics.json`
- `artifacts/slot1_model_report.json`
- `artifacts/slot1_horizon_report.json`
- `artifacts/runs/<UTC_TIMESTAMP>/recommendations.json`
- `artifacts/runs/<UTC_TIMESTAMP>/metrics.json`
- `artifacts/runs/<UTC_TIMESTAMP>/retrieval_metrics.json`
- `artifacts/runs/<UTC_TIMESTAMP>/slot1_model_report.json`
- `artifacts/runs/<UTC_TIMESTAMP>/slot1_horizon_report.json`
- `artifacts/runs/<UTC_TIMESTAMP>/models/slot1_model.joblib` for logistic runs
- `artifacts/runs/<UTC_TIMESTAMP>/models/slot1_model.cbm` for CatBoost runs
- `artifacts/item_embeddings.npy`
- `artifacts/item_embedding_index.json`

`configs/default.yaml` keeps `slot1.model: heuristic`, so it does not create a persisted model binary. Use `configs/logistic.yaml` or `configs/catboost.yaml` when you want to verify supervised model artifact creation.

## Run The Lifecycle Wrapper

For the local-first MLOps flow, use `run_mlops.py` instead of `run.py`.

Tracked run:

```bash
. .venv/bin/activate
python run_mlops.py run --pipeline-config configs/logistic.yaml --lifecycle-config configs/mlops_local.yaml
```

Validate a completed run:

```bash
python run_mlops.py validate --run-id <RUN_ID> --lifecycle-config configs/mlops_local.yaml
```

Promote a validated run:

```bash
python run_mlops.py promote --run-id <RUN_ID> --lifecycle-config configs/mlops_local.yaml
```

Lifecycle outputs:

- `artifacts/runs/<RUN_ID>/airflow_context.json`
- `artifacts/runs/<RUN_ID>/pipeline_summary.json`
- `artifacts/runs/<RUN_ID>/run_manifest.json`
- `artifacts/runs/<RUN_ID>/promotion_report.json`
- `artifacts/runs/<RUN_ID>/lifecycle_report.json`
- `artifacts/mlops/run_registry.jsonl`
- `artifacts/mlops/version_registry.jsonl`
- `artifacts/mlops/active_deployment.json`

Airflow remains optional in this branch. If you want the local runtime extras:

```bash
pip install -r requirements-airflow.txt
```

Note for macOS: if you hit a `google-re2` build error (missing `absl/...` headers) while installing the optional Airflow extras, prefer switching to Python 3.11 and upgrading pip so it can pick up prebuilt wheels. If you still need Airflow, install it using Apache Airflow's published constraints file for your exact Airflow + Python version (Airflow recommends this to avoid source builds).

Useful docs:

- [discussion/06_mlops_local.md](/Users/nicnash/Repos/MeLi%20Challenge/discussion/06_mlops_local.md)
- [discussion/07_cloud_agnostic_mlops.md](/Users/nicnash/Repos/MeLi%20Challenge/discussion/07_cloud_agnostic_mlops.md)
- [discussion/08_model_training_runbook.md](/Users/nicnash/Repos/MeLi%20Challenge/discussion/08_model_training_runbook.md)

For an offline-only dense embedding comparison path, use the local dense embedding config:

```bash
. .venv/bin/activate
python run.py --config configs/e5_local.yaml
```

This keeps the current retrieval/scoring/MMR pipeline intact while swapping the semantic provider to a reproducible local model (`sentence_transformers` with `intfloat/multilingual-e5-small`). It avoids API quotas and works without an API key, but as of April 5, 2026 it is not the strongest discovery benchmark in this repo.

The first `e5_local` run downloads model weights from Hugging Face into the user cache. After that, reruns can reuse both the model cache and the repo embedding artifacts.

Equivalent config block:

```yaml
embeddings:
  provider: sentence_transformers
  scope: full_catalog
  semantic_top_k: 250
  content_blend_weight: 0.45
  providers:
    sentence_transformers:
      model: intfloat/multilingual-e5-small
      batch_size: 64
      device: cpu
      normalize_embeddings: true
      local_files_only: false
```

For API-backed comparison runs, use the Gemini free-tier config. It uses Google's OpenAI-compatible embeddings endpoint, so it works with the existing code path without requiring an OpenAI account:

```bash
cp .env.example .env
# Fill in GEMINI_API_KEY inside .env
python run.py --config configs/gemini_free.yaml
```

If you want the strongest current API-backed discovery benchmark while staying inside a small free-tier-friendly scope, use:

```bash
python run.py --config configs/gemini_free_small.yaml
```

Fresh scoped Gemini benchmark on April 5, 2026 (`20260405T131059Z`):

- embeddings completed successfully for `1000` scoped items,
- discovery quality materially improved over the TF-IDF baseline,
- macro metrics reached `hit@4=0.6`, `recall@4=0.0417`, `ndcg@4=0.1265`, `candidate_recall=0.2682`,
- this is now the best current discovery rerun in the repo.

For a deeper explanation of how this config works and why it currently beats the TF-IDF baseline, see [discussion/05_gemini_free_small.md](/Users/nicnash/Repos/MeLi%20Challenge/discussion/05_gemini_free_small.md).

Equivalent config block:

```yaml
embeddings:
  provider: openai_compatible
  providers:
    openai_compatible:
      endpoint_url: https://generativelanguage.googleapis.com/v1beta/openai/embeddings
      model: gemini-embedding-001
      dimensions: 0
      batch_size: 100
      timeout_seconds: 60.0
      max_retries: 20
      retry_backoff_seconds: 2.0
      api_key_env: GEMINI_API_KEY
```

If you want a different OpenAI-compatible provider later, keep `embeddings.provider: openai_compatible` and change only the endpoint URL, model, and `api_key_env`.

The CLI auto-loads `.env` from the repo root on startup, so you do not need to manually `export` the key each time. Existing shell environment variables still take precedence over values in `.env`.

The Gemini config also sets `embeddings.scope: train_candidate_union`, which scopes only the embedding artifacts, not the discovery catalog. In this mode, the embedding build includes the union of train-time heuristic discovery candidates plus all train-time interacted items (`buy`/`view`) needed for user semantic profiles. This keeps the experiment reproducible while making free-tier benchmarking more practical without shrinking the actual discovery recommender.

If you set `embeddings.scope_max_items`, it must be at least as large as that mandatory train-interaction seed set or the pipeline fails fast with a clear error.

`discovery.max_candidates` is now a strict cap on the final merged discovery pool after heuristic retrieval, semantic expansion, deduplication, and bought-item exclusion. That keeps `retrieval_metrics.candidate_count` bounded by the configured limit and makes retrieval latency comparisons more trustworthy.

API-backed embedding builds now checkpoint progress batch-by-batch in the artifacts directory. If a run stops mid-build because of quota/rate limits, rerunning with the same config resumes from the saved partial progress instead of starting over.

Current operational limitation: Gemini still depends on network access, API latency, and quota windows. The resumable checkpointing makes interrupted runs survivable, but `e5_local` remains the simplest offline-only comparison path while `gemini_free_small` is the strongest current quality benchmark.

Current benchmark status on April 5, 2026:

- TF-IDF baseline `configs/default.yaml` (`20260405T023727Z`): `slot1_hit@1=0.4`, `candidate_recall=0.1821`, `best_future_relevant_rank_pre_rerank=501.75`, `hit@4=0.2`, `recall@4=0.0111`, `ndcg@4=0.0148`, `ild@4=0.9380`
- Logistic slot 1 `configs/logistic.yaml` (`20260405T023751Z`): `slot1_hit@1=0.2`; discovery metrics were unchanged from the TF-IDF baseline
- CatBoost slot 1 `configs/catboost.yaml` (`20260405T023904Z`): `slot1_hit@1=0.4`; discovery metrics were unchanged from the TF-IDF baseline
- Local dense `configs/e5_local.yaml` (`20260405T024100Z`): `slot1_hit@1=0.4`, `candidate_recall=0.1821`, `best_future_relevant_rank_pre_rerank=477.0`, `hit@4=0.0`, `recall@4=0.0`, `ndcg@4=0.0`, `ild@4=0.9394`
- Scoped Gemini `configs/gemini_free_small.yaml` (`20260405T131059Z`): `slot1_hit@1=0.4`, `candidate_recall=0.2682`, `best_future_relevant_rank_pre_rerank=155.0`, `hit@4=0.6`, `recall@4=0.0417`, `ndcg@4=0.1265`, `ild@4=0.9786`
- Interpretation: after the full-fidelity scope fix and strict final candidate cap, `gemini_free_small` is the best current discovery configuration in the repo. `slot1` remains tied at `0.4` for heuristic, CatBoost, and Gemini-backed discovery runs because slot 1 is largely independent of the discovery embedding provider.

## Trainable Discovery Weights

Discovery scoring can now run in two modes:

- `discovery_weights.mode: static` (default): use config-defined/fallback weights
- `discovery_weights.mode: learned`: load tuned weights from `artifacts/discovery_weights.json`

Tune weights offline with forward-chaining temporal validation:

```bash
. .venv/bin/activate
python run_discovery_tuning.py --config configs/default.yaml
```

This writes:

- `artifacts/discovery_weights.json`
- `artifacts/discovery_weights_report.json`
- `artifacts/discovery_horizon_report.json`

The tuner optimizes `ndcg@4`, tie-breaks on `hit@4`, and applies guardrails on `candidate_recall` and `ild@4`.

## Run Tests

```bash
. .venv/bin/activate
PYTHONPYCACHEPREFIX=/tmp/pycache python -m unittest discover -s tests -v
```

## Output Schema

### `artifacts/recommendations.json`

List of user recommendation objects:

```json
[
  {
    "user_id": "user1",
    "recommended_items": [123, 456, 789, 101112, 131415],
    "slot1": {
      "item_id": 123,
      "score": 0.82,
      "method": "probability",
      "explanation": {
        "days_since_last_buy": 37,
        "mu_cycle_days": 28.0,
        "overdue_ratio": 1.32,
        "buy_days": 6
      }
    },
    "slots_2_5": [
      {
        "item_id": 456,
        "slot": 2,
        "score": 0.71,
        "B": 0.80,
        "C": 0.60,
        "P": 0.75,
        "Q": 0.55,
        "F": 0.30
      }
    ]
  }
]
```

### `artifacts/metrics.json`

```json
{
  "per_user": [
    {
      "user_id": "user1",
      "slot1_hit@1": 1,
      "hit@4": 1,
      "recall@4": 0.12,
      "ndcg@4": 0.33,
      "ild@4": 0.56
    }
  ],
  "macro": {
    "slot1_hit@1": 0.6,
    "hit@4": 0.8,
    "recall@4": 0.1,
    "ndcg@4": 0.28,
    "ild@4": 0.52
  },
  "run_id": "20260404T000000Z",
  "slot1_horizon_days": 28,
  "slot1_eval_end_date": "2025-03-01",
  "configured_horizon_days": 28,
  "recommended_horizon_days": 21
}
```

### `artifacts/slot1_horizon_report.json`

Supervised slot-1 rolling-validation summary with:

- configured vs recommended horizon,
- per-horizon forward-chaining fold metrics,
- selected params for each horizon,
- leakage-boundary metadata for the final February 2025 holdout.

## Default Modeling Choices

- **Temporal split:** train `< 2025-02-01`, evaluate `2025-02-01` to `2025-03-01`.
- **Rolling windows:** `rolling_windows` controls the horizon-specific label window `[cutoff_date, cutoff_date + label_horizon_days)`, defaulting to `28` days.
- **Slot 1 temporal selection:** `slot1_validation` controls slot-1-specific temporal settings like selection metric, tie-break metric, and candidate-pool policy.
- **Legacy config compatibility:** the old `slot1_supervised` config key is still accepted as an alias while the repo finishes migrating to `rolling_windows`.
- **Slot 1 final evaluation:** discovery still uses the full February 2025 holdout month, while slot-1 metrics use the configured shorter horizon window.
- **Slot 1 threshold:** min `days_since_last_buy >= 3`, select if `p >= 0.55`, else fallback due+freq.
- **Supervised slot-1 configs:** `configs/logistic.yaml` keeps the calibrated baseline, while `configs/catboost.yaml` uses `min_prob_threshold=0.0` so slot-1 selection follows the learned ranking directly.
- **Supervised slot-1 training:** logistic and CatBoost final fits are trained only on monthly snapshots whose label windows end before `2025-02-01`.
- **Supervised slot-1 tuning:** the shared rolling-window path compares `21`- and `28`-day horizons with forward-chaining temporal validation, selects params by historical `slot1_hit@1`, and still logs mean average precision for each parameter set.
- **Embeddings:** persisted item embeddings via either local `tfidf_svd` or an API-backed OpenAI-compatible endpoint (for example Gemini), train-only recency-weighted user embeddings, semantic top-`250` candidate expansion.
- **Embedding scope:** `full_catalog` by default; `train_candidate_union` is available for free-tier/API experiments where embedding the entire catalog would be too expensive or slow.
- **Slots 2-5 score:**
  - `S = 0.20B + 0.60C + 0.15P + 0.10Q + 0.05F`
- **Diversification:** MMR `lambda=0.75`, max 2 items per category, near-duplicate title filter.

## Notes

- Event types used: `buy` and `view`.
- Catalog format expected: NDJSON (`MLA_150K_2025.json`).
- User activity format expected: JSON array (`user*_activity.json`).
- Embedding artifacts are cached under `artifacts/` and reused unless the catalog text recipe or provider settings change.
- `.env` is ignored by Git for local secrets, while `.env.example` is the tracked template each user should copy and fill in.
- `configs/gemini_free.yaml` is the recommended external-provider config for reviewer reproduction because it avoids an OpenAI dependency and uses `GEMINI_API_KEY`.
- `configs/gemini_free_small.yaml` uses the same provider path but caps the train-candidate-union embedding scope to a smaller deterministic subset for faster free-tier experiments.
- Every pipeline execution creates a timestamped run folder under `artifacts/runs/` so prior run outputs are preserved.
- Logistic pipeline supports optional hyperparameter tuning (`C`, `penalty`, `solver`, `class_weight`, `max_iter`, `fit_intercept`) via the `slot1_logistic` config block.
- CatBoost and logistic slot-1 pipelines share the same rolling-window path; `rolling_windows` controls horizon selection, snapshot dates, and time-series validation boundaries, while `slot1_validation` controls slot-1-specific selection/tie-break settings.
- The CatBoost horizon report keeps the configured final horizon manual; the pipeline logs the recommended horizon but does not automatically switch to it.
- The API provider batches embedding requests, uses env-based auth by default, and keeps using the same local artifact cache after the first successful build.
