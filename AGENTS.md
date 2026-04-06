# Agent Notes: Modeling Rationale

This document explains the current modeling choices in the repo, what has been implemented, and how to run/compare the available slot-1 approaches.

## 1) Problem Framing

The task requires **5 personalized items per user** with asymmetric goals:

- **Slot 1:** likely repurchase (precision-oriented).
- **Slots 2-5:** relevant discovery (coverage/diversity-oriented).

Given this asymmetry, we use **two different ranking logics** instead of one monolithic model.

## 2) Slot 1: Three Implemented Approaches

Slot 1 now has three implementations, all active in the codebase:

- `src/slot1.py`: heuristic hierarchical repurchase model.
- `src/slot1_logistic.py`: supervised logistic baseline built on top of slot-1 heuristic features, now using the same rolling-snapshot temporal protocol as CatBoost.
- `src/slot1_catboost.py`: supervised CatBoost classifier on top of the same candidate/label framing, trained from rolling historical snapshots before the final February 2025 holdout.
- `src/rolling_windows.py`: shared rolling-window and forward-chaining helpers intended to be reusable beyond slot 1.
- `src/slot1_temporal.py`: slot-1-specific snapshot labeling and temporal training helpers layered on top of the generic rolling-window machinery.
- `src/slot1_training.py`: shared slot-1 feature-frame and labeled training-table builders reused by the supervised models.

The pipeline chooses via config:

- `slot1.model: heuristic` (default in `configs/default.yaml`)
- `slot1.model: logistic` (used in `configs/logistic.yaml`)
- `slot1.model: catboost` (used in `configs/catboost.yaml`)

### 2.1 Heuristic hierarchical repurchase propensity

This model uses:

- user-item repurchase gaps (most specific), then fallback to
- user-category gaps, then
- global-category gaps, then
- global gap prior.

### Why this was selected

1. **Data sparsity per user-item:** many user-item pairs have few repeat buys.
2. **Need for robust fallback:** pure user-item survival modeling is brittle with sparse histories.
3. **Interpretability:** easy to explain in interviews and docs ("item is overdue relative to expected cycle").
4. **Temporal behavior fit:** repurchases are naturally interval-driven.

Practical protections:

- dedupe same-day duplicate buys,
- use only positive inter-buy gaps,
- clamp estimated cycle (`mu`) into sensible bounds,
- thresholded selection (`p >= 0.55`),
- deterministic fallback score when confidence is low.

### 2.2 Logistic regression baseline (supervised)

This model is trained each run when `slot1.model=logistic`:

- training rows are user-item candidates from rolling historical snapshots before the final holdout,
- labels are whether each candidate appears in future buys in each snapshot's forward label window,
- features reuse slot-1 timing/support signals from heuristic scoring,
- estimator is logistic regression with class balancing,
- tuning and final fit use the same rolling-window / forward-chaining temporal path as CatBoost.

Current implementation details:

- pipeline: `StandardScaler -> LogisticRegression`
- fixed seed (`random_state=42`)
- optional hyperparameter tuning via config (`slot1_logistic.tune`) using CV average precision.
- tunable grid keys:
  - `c_values`
  - `penalties`
  - `solvers`
  - `class_weight_options`
  - `max_iter_values`
  - `fit_intercept_options`
- invalid solver/penalty combinations are filtered before CV.

Recent run note (UTC `20260404T003419Z`):

- best params: `C=0.01`, `penalty=l2`, `solver=liblinear`, `class_weight=balanced`, `max_iter=500`, `fit_intercept=false`
- best CV AP improved vs prior tuned run (`0.3339` vs `0.3298`)
- offline macro metrics remained unchanged on this dataset (`slot1_hit@1=0.4`, `hit@4=0.4`, `recall@4=0.0391`, `ndcg@4=0.0298`, `ild@4=0.9330`)

This is intentionally a strong baseline before moving to a heavier tabular model.

### 2.3 CatBoost classifier (final tabular slot-1 model)

This model is trained each run when `slot1.model=catboost`:

- training rows are built from monthly historical slot-1 snapshots whose label windows end before `2025-02-01`,
- features include the slot-1 timing/support features plus heuristic `prob` and `due_freq_score`,
- `category_id` is exposed as a categorical feature,
- estimator is `CatBoostClassifier`,
- optional hyperparameter tuning runs via config (`slot1_catboost.tune`) using forward-chaining temporal validation on `slot1_hit@1`, with average precision retained as a logged secondary diagnostic and tie-breaker,
- horizon comparison is controlled by the shared `rolling_windows` config plus slot-1-specific `slot1_validation` settings, currently limited to `21`- and `28`-day slot-1 label windows,
- final fit always uses the explicitly configured horizon, while the pipeline logs a recommended horizon separately in `slot1_horizon_report.json`.

Important caveat:

- the previously logged CatBoost run IDs in `artifacts/runs/` were produced before this rolling-snapshot redesign,
- the code now enforces pre-February training/validation snapshots and horizon-specific slot-1 evaluation,
- a fresh post-redesign benchmark run is still needed if we want updated offline numbers in the docs.

This is now the strongest slot-1 path in the repo before moving on to learning the discovery ranker.

## 3) Why Slots 2-5 Use Retrieval + Weighted Ranking + MMR

### Choice
A three-step approach:

1. **Candidate retrieval** from top user-interest categories and quality priors.
2. **Weighted scoring** with five components: behavior, content, price fit, quality prior, freshness.
3. **MMR reranking** to enforce diversity and avoid near-duplicates.

### Why this was selected

1. **No reliance on cross-user overlap:** collaborative filtering is weak with very few users and low overlap.
2. **Uses available signals directly:** event history + catalog metadata (title/category/price/stats).
3. **Balances relevance and exploration:** weighted score handles relevance; MMR enforces variety.
4. **Production-like architecture:** candidate generation and reranking are scalable patterns.

### Component rationale

- **Behavior (B):** strongest signal from recent buys/views.
- **Content (C):** aligns item text/category with user profile.
- **Price fit (P):** reduces unrealistic recommendations outside typical spend.
- **Quality (Q):** avoids low-quality tail items.
- **Freshness (F):** avoids repeatedly showing recently interacted items.

## 4) Why Not Pure CF / Heavy LLM Dependence

### Collaborative filtering (ALS/matrix factorization)
Not chosen as primary method because the challenge dataset is too small and sparse across users for stable latent-factor learning.

### LLM-only ranking
Not chosen as core ranker because reproducibility and deterministic evaluation are required; heuristic/feature ranking is easier to validate and compare offline.

(LLM can still be used later for explanation generation or optional rerank experiments.)

## 5) Evaluation Rationale

Temporal split (`train < 2025-02-01`, evaluate through `2025-03-01`) was chosen to simulate forward-looking recommendation behavior and avoid leakage.

- **Slot 1 metric:** `slot1_hit@1` (repurchase precision signal) on the horizon-specific window `[2025-02-01, 2025-02-01 + label_horizon_days)`.
- **Slots 2-5 metrics:** `hit@4`, `recall@4`, `ndcg@4`, `ild@4`.

This combination captures both relevance and diversity, matching the carousel objective.

## 6) Run Artifacts and Reproducibility

Every pipeline run now writes:

- stable latest files under `artifacts/`,
- preserved snapshot files under `artifacts/runs/<UTC_TIMESTAMP>/`.

Saved JSON outputs per run:

- `recommendations.json`
- `metrics.json`
- `retrieval_metrics.json`
- `slot1_model_report.json`
- `slot1_horizon_report.json`
- `models/slot1_model.joblib` for logistic runs
- `models/slot1_model.cbm` for CatBoost runs

The slot-1 model report records:

- requested/active slot-1 model,
- logistic or CatBoost training diagnostics when enabled (rows, positive rate, coefficients/importances, tuning details),
- supervised model artifact metadata when a learned slot-1 path is active,
- configured horizon metadata (`slot1_horizon_days`, `slot1_eval_end_date`, configured vs recommended horizon),
- rolling horizon comparison details in the dedicated horizon report artifact.

### Current local MLOps state

The repo now has a thin local-first lifecycle wrapper on top of the pipeline:

- `run_mlops.py` orchestrates tracked runs, validation, registration, promotion, and final reporting,
- `src/mlops/` owns the manifest, registry, versioning, and promotion logic,
- `orchestration/airflow/dags/recommender_lifecycle.py` exposes the same lifecycle as an optional Airflow DAG,
- promotion is manual by default and updates `artifacts/mlops/active_deployment.json`,
- promotion references the winning run's persisted Slot-1 model artifact instead of copying it into a second deployment folder,
- embeddings remain shared cached artifacts while Slot-1 supervised models are per-run artifacts.

The main lifecycle files to inspect first are:

- `artifacts/runs/<RUN_ID>/run_manifest.json`
- `artifacts/runs/<RUN_ID>/promotion_report.json`
- `artifacts/mlops/run_registry.jsonl`
- `artifacts/mlops/version_registry.jsonl`
- `artifacts/mlops/active_deployment.json`

The best quick-start doc for manual verification is `discussion/08_model_training_runbook.md`.

## 7) Tradeoffs and Defaults

- The current approach prioritizes **robustness + explainability + reproducibility**.
- It is intentionally not ANN/vector-DB optimized yet.
- It is suitable for challenge delivery and easy to extend in production directions.
- Logistic remains the light baseline; CatBoost is the stronger final tabular slot-1 path.

## 8) Next Iteration Ideas

- learn weights from temporal validation instead of fixed defaults,
- compare denser slot-1 snapshot cadences beyond monthly if compute budget allows,
- add category-level seasonality,
- add calibrated uncertainty for slot-1 propensity,
- add side-by-side automated model comparison artifact (heuristic vs logistic vs CatBoost deltas),
- replace lexical title matching with embedding retrieval when scale requires it.

## 9) API Embedding Findings and Problems

Recent discovery-embedding work added a reviewer-friendly Gemini path via OpenAI-compatible embeddings plus resumable batch checkpointing.

Findings:

- the repo can now build and cache API-backed item embeddings without relying on OpenAI-specific auth or SDKs,
- the first Gemini smoke test completed successfully on a deterministic `train_candidate_union` subset capped to `1000` items,
- that run (`20260404T170310Z`) confirmed the provider wiring, artifact persistence, and checkpoint/resume flow all work end to end.

Problems observed:

- the `1000`-item capped subset was too aggressive for discovery quality and produced `hit@4=0.0`, `recall@4=0.0`, `ndcg@4=0.0`, and `candidate_recall=0.0`,
- the uncapped `train_candidate_union` scope is about `7,137` items on this dataset, which is still large enough to hit Gemini AI Studio free-tier quota windows during the first build,
- this means Gemini free tier is currently viable for smoke tests and resumable background builds, but not yet a painless one-shot benchmark path.

Practical implication:

- keep `tfidf_svd` as the stable regression guardrail,
- treat `configs/gemini_free_small.yaml` as a connectivity/progress check,
- use the full Gemini scope only when we are comfortable resuming across quota windows or after reducing the candidate universe more carefully.
