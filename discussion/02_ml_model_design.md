# ML Model Design Plan

This document is the design brief for the `experiment/ml-models` branch. It is written for a future implementation agent that will have access to the rest of this repository, including the existing `.md` files and the Python pipeline. The goal is not to produce code directly from this document, but to remove ambiguity about what should be built, why it should be built, and what lessons from the current non-ML system must be preserved.

The current heuristic pipeline is not a failed prototype. It is a working baseline that taught us where the real bottlenecks are. The ML work should build on those lessons rather than replace them blindly.

## 0. Current implementation handoff status

This document started as a forward-looking design brief. Parts of it are now historical. Before making further changes, a future agent should align with the current repo state:

- `src/rolling_windows.py` is now the generic source of truth for rolling cutoffs, label-horizon validation, snapshot creation, and forward-chaining folds.
- `src/slot1_temporal.py` layers slot-1-specific snapshot labeling and training-table assembly on top of that shared rolling-window machinery.
- `src/slot1_training.py` owns the shared slot-1 supervised feature-frame and labeled training-table builders reused by both supervised slot-1 models.
- `src/slot1_logistic.py` and `src/slot1_catboost.py` now both train from the same rolling historical snapshots and forward-chaining validation path. Logistic no longer uses a one-shot final-split-only training path.
- Config has been renamed to separate generic from slot-specific concerns:
  - `rolling_windows` for generic temporal settings,
  - `slot1_validation` for slot-1-specific selection/tie-break settings,
  - legacy `slot1_supervised` is still accepted as a fallback alias for backward compatibility.
- The final offline holdout is still the February 2025 window (`train < 2025-02-01`, `eval in [2025-02-01, 2025-03-01)`), and supervised training snapshots must have label windows that end before `2025-02-01`.
- The best handoff files today are `README.md`, `AGENTS.md`, `src/rolling_windows.py`, `src/slot1_temporal.py`, `src/slot1_training.py`, `src/slot1_logistic.py`, `src/slot1_catboost.py`, `tests/test_slot1.py`, and `tests/test_pipeline_integration.py`.

Current follow-up opportunities, if a future agent is continuing from here:

- reuse `src/rolling_windows.py` for future ranks 2-5 supervised work instead of building a second temporal split path,
- decide when to remove the legacy `slot1_supervised` config alias after downstream docs/callers no longer depend on it,
- test broader slot-1 candidate pools beyond repeat-only without breaking the precision-oriented evaluation mindset,
- extend the same disciplined temporal protocol to discovery rerankers only after candidate recall and feature tables are stable.
- for API-backed discovery embeddings, note that the repo now supports `embeddings.scope: train_candidate_union`, `scope_max_items`, and resumable batch checkpoints for partial progress recovery.

If this design brief conflicts with the current code, the current code plus `README.md` and `AGENTS.md` should be treated as the latest truth.

## 1. Purpose of this document

This document exists to guide a careful transition from the current deterministic recommender to an ML-assisted recommender. The planned path is:

1. Preserve the current pipeline as a reliable benchmark.
2. Add semantic item embeddings for better retrieval and similarity features.
3. Build a supervised logistic-regression baseline for slot 1 and later ranking tasks.
4. Build a stronger CatBoost-based predictor/ranker after the baseline is stable.
5. Evaluate every change under the same temporal protocol used by the existing pipeline.

This document should be read together with:

- `README.md` for the current project structure and CLI expectations.
- `discussion/01_modeling_design.md` for the original non-ML design rationale.
- `AGENTS.md` for modeling tradeoffs and prior reasoning.
- `discussion/03_metrics_and_evals.md` for the evaluation contract that must be preserved.
- `src/pipeline.py`, `src/slot1.py`, `src/discovery.py`, `src/io_utils.py`, and `src/eval.py` for concrete integration points.

Important note: some prose in the older docs describes the earlier slot-1 scoring idea as "overdue + frequency". The current code in `src/slot1.py` has already evolved beyond that. The implementation agent must treat the current code as the latest truth.

## 2. Current system snapshot

The current system is a two-part asymmetric recommender.

### 2.1 Slot 1

`src/slot1.py` currently uses a hierarchical repurchase model:

- dedupe same-day duplicate buys,
- estimate a cycle length `mu` with fallback chain:
  - user-item,
  - user-category,
  - global-category,
  - global prior,
- compute a cycle-fit score rather than blindly rewarding extreme staleness,
- combine timing fit, repeat support, and a mild recency term into a probability-like score,
- choose the best eligible item.

### 2.2 Slots 2-5

`src/discovery.py` currently uses:

- retrieval from top user-interest categories plus global quality fallback,
- content/behavior/price/quality/freshness features,
- weighted scoring,
- MMR reranking.

The current discovery weights in `configs/default.yaml` are already tuned relative to the earlier version:

- `w_behavior = 0.20`
- `w_content = 0.60`
- `w_price = 0.15`
- `w_quality = 0.10`
- `w_freshness = 0.05`

### 2.3 Evaluation contract

The evaluation contract must remain stable unless there is a deliberate decision to version it.

- Temporal split:
  - train: `< 2025-02-01`
  - eval: `2025-02-01` to `2025-03-01`
- Slot 1:
  - `slot1_hit@1`
- Discovery:
  - `hit@4`
  - `recall@4`
  - `ndcg@4`
  - `ild@4`

This contract is implemented in `src/eval.py` and described in `discussion/03_metrics_and_evals.md`.

## 3. Lessons from the non-ML approach that must not be forgotten

This section is the most important part of the brief. The ML system should explicitly absorb these lessons.

### 3.1 The problem is asymmetric

Slot 1 and slots 2-5 are not the same task.

- Slot 1 is precision-sensitive and repurchase-oriented.
- Slots 2-5 are discovery-oriented and need relevance plus variety.

Do not collapse everything into a single monolithic model too early. If a unified architecture is attempted later, it must still preserve slot-specific objectives and candidate logic.

### 3.2 Temporal hygiene is non-negotiable

All labels, features, embeddings, and negative samples must be generated using only information available before the recommendation timestamp.

This includes:

- user event histories,
- user embeddings,
- user-level aggregates,
- candidate generation,
- label construction,
- hyperparameter tuning.

Item metadata embeddings are safe to precompute globally if they use only static catalog fields. User embeddings are not safe unless they are built from train-period interactions only.

### 3.3 Same-day duplicate buys are real and dangerous

The heuristic work showed that same-day duplicate buys can distort any interval model. They must be deduped consistently for repurchase modeling and for any future label creation that interprets repeated buys as multiple independent events.

Implication for ML:

- slot-1 training data must use deduped buy-days for interval-derived features,
- if labels are window-based, the label definition must be explicit about deduped vs raw buys.

### 3.4 Candidate recall is a real bottleneck

For discovery, the current work showed a familiar pattern:

- some relevant items existed in the candidate pool but were ranked too low,
- some relevant items never made it into the candidate pool.

A better reranker helps only after candidate recall is acceptable. This is why semantic retrieval via embeddings is a planned prerequisite, not a side feature.

### 3.5 Discovery improved only after reducing rigid quality bias

The non-ML tuning work found that over-weighting popularity/quality priors can suppress relevant items. Discovery performance improved after increasing content weight and reducing the quality prior weight.

Implication:

- ML ranking features should include quality priors,
- but the model should not be allowed to become a proxy for "catalog popularity only",
- feature importance and ablation checks are required.

### 3.6 Slot 1 improved when we stopped rewarding "more overdue" by default

The original slot-1 logic over-rewarded stale one-off items. The key improvement was to score whether an item is close to its expected cycle, not merely whether it is old.

Implication:

- the ML version must preserve cycle-aware features,
- the model should see both item-level and category-level timing features,
- it should not reduce to a generic recency/popularity classifier.

### 3.7 There is a ceiling for repeat-only slot 1

The inspection work showed that some users have eval-window buys that are new items, not repeats. A strictly repeat-only slot-1 design cannot hit those cases.

Implication:

- the heuristic slot-1 model has a structural ceiling,
- the supervised slot-1 design should be able to score broader candidates than "items previously bought by the user" if we want to break that ceiling,
- however, this should be phased in carefully so we do not destroy the precision-oriented nature of slot 1.

### 3.8 Pure collaborative filtering is still not a good first answer

The original judgment remains sound:

- only 5 users exist in this challenge dataset,
- cross-user overlap is weak,
- pure CF/ALS/matrix factorization is likely brittle.

This does not mean latent signals are useless. It means:

- do not make CF the core architecture,
- embeddings and semantic retrieval are more promising than pure user-item matrix factorization here,
- if latent models are tried later, they should likely be auxiliary candidate generators or features.

### 3.9 Reproducibility and inspectability still matter

Even in the ML branch, we still need:

- deterministic data prep,
- serializable artifacts,
- reusable train/infer paths,
- stable evaluation scripts,
- explainable feature provenance.

CatBoost and logistic regression are acceptable partly because they preserve reasonable interpretability for tabular signals.

## 4. High-level ML strategy

The recommended ML roadmap is staged, not all-at-once.

### Phase 0: preserve baseline parity

Before introducing ML components:

- keep the current heuristic pipeline runnable,
- do not break `run.py`,
- do not break the JSON output schema,
- keep existing tests passing where possible,
- add new ML code behind explicit flags/config branches rather than replacing everything immediately.

### Phase 1: semantic item embeddings and semantic retrieval

Before training CatBoost, improve the retrieval layer by building item embeddings and user-intent embeddings. This is foundational.

### Phase 2: logistic regression baseline for slot 1

Build the simplest supervised slot-1 model that respects temporal hygiene and can outperform or at least meaningfully benchmark the heuristic model.

### Phase 3: CatBoost model

After the baseline is stable:

- build a stronger slot-1 predictor,
- then optionally use the same design pattern for discovery reranking.

The goal is not to skip to CatBoost immediately. The logistic baseline is critical for validating the data framing, labels, and candidate construction.

## 5. Embedding and semantic retrieval plan

This is the first ML-adjacent feature that should be implemented.

### 5.1 Why embeddings come first

Embeddings help solve the exact weakness already observed in the non-ML pipeline:

- lexical title matching is limited,
- category heuristics are coarse,
- semantic neighbors can surface relevant items that do not share strong token overlap,
- downstream rankers need better candidate recall.

### 5.2 What to embed

Start with item embeddings only.

Minimum text:

- `title`

Optional enriched text if available in the raw catalog:

- category label if a mapping exists,
- condition,
- seller reputation,
- shipping type,
- listing type,
- any structured attributes that can be turned into text safely.

If structured attribute coverage is low or messy, start with `title` plus category ID encoded as a string token, for example:

```text
title: arroz gallo oro x 5 kg
category: 17242341
```

### 5.3 Embedding generation choices

The implementation agent should not hard-code a bias toward local-only embeddings. The correct rule is:

- benchmark a small set of embedding approaches,
- compare retrieval quality under the same temporal setup,
- use the best-performing approach that is operationally acceptable.

This means API-based embeddings with free tiers are explicitly allowed, and if they produce better retrieval quality than local models, they should be used.

Recommended options to evaluate:

1. Sentence-transformers or similar local text embedding model.
2. TF-IDF + SVD if dependency constraints make dense embeddings awkward.
3. External embedding APIs that offer free-tier usage suitable for experimentation.

Recommended decision rule:

- choose the embedding provider based on empirical retrieval performance first,
- use cost, quota limits, latency, and reproducibility as secondary constraints,
- do not assume local is better just because it is local,
- do not assume API is better just because it is more sophisticated.

Practical requirement:

- the embedding implementation should be provider-agnostic,
- the code should make it easy to swap between local and API providers via config,
- item embeddings should be cached and persisted so API quota is not wasted on repeated runs.

### 5.4 Artifact design

Embeddings should be treated as derived artifacts with explicit versioning.

Suggested outputs:

- `artifacts/item_embeddings.npy`
- `artifacts/item_embedding_index.parquet` or `.json`
- metadata linking row index to `item_id`

The metadata should also record:

- embedding provider,
- model name,
- embedding dimension,
- generation date,
- source text recipe used to build each embedding.

Do not bake embeddings invisibly into code. Persist them.

If an API provider is used:

- cache embeddings locally after first generation,
- batch requests where possible,
- make regeneration explicit rather than automatic,
- handle quota exhaustion and rate limits gracefully,
- allow a fallback provider through config when practical.

### 5.5 User embedding construction

Build user-intent embeddings from train-period interactions only.

Recommended default:

- recency-weighted mean of interacted item embeddings,
- stronger weights for buys than views,
- optional separate buy-intent and view-intent vectors.

Suggested weighting:

- buys receive higher base weight than views,
- newer events receive exponentially larger weight,
- same-day duplicate buy events should not explode the user vector.

Potential forms:

- single user vector,
- two-vector scheme:
  - `user_buy_embedding`
  - `user_view_embedding`

The two-vector scheme is more extensible and preferable if not too invasive.

### 5.6 Retrieval usage

Semantic retrieval should first be used to expand the candidate pool, not to fully replace existing retrieval.

Recommended pattern:

1. Keep current heuristic candidates.
2. Add top-`K_semantic` nearest catalog items by cosine similarity to user embedding.
3. Deduplicate.
4. Continue with ranking.

This avoids replacing a known-good retrieval layer before measuring the gain.

### 5.7 Embedding-derived ranking features

Once embeddings exist, add features such as:

- cosine similarity to overall user embedding,
- cosine similarity to buy-only embedding,
- cosine similarity to recent-view embedding,
- max cosine similarity to recent bought items,
- max cosine similarity to recent viewed items,
- mean cosine similarity to top-N recent interactions.

These features should be usable in both logistic regression and CatBoost.

### 5.8 Retrieval evaluation for embeddings

Before training a sophisticated reranker, evaluate the retrieval layer directly.

Metrics to add for analysis:

- recall@K for candidate pool,
- fraction of future relevant items present in candidates,
- best future relevant rank before reranking,
- slot-1 repeat-candidate coverage if slot-1 candidates are expanded beyond historical buys.

This evaluation should be kept separate from the final carousel metrics so the team can distinguish retrieval improvements from reranking improvements.

If API-based embeddings are considered, this evaluation step is the gatekeeper. The implementation agent should not adopt an external provider because it is fashionable or convenient; it should only be adopted if it wins on retrieval quality enough to justify the dependency.

### 5.9 Current Gemini experiment status

The repo now has a practical Gemini AI Studio path, but the first findings are mixed:

- a small smoke-test config capped the train-candidate-union embedding scope to `1000` items and completed successfully,
- that completed run proved the OpenAI-compatible Gemini integration, local artifact caching, and resumable partial-batch checkpointing work,
- however, the resulting discovery quality was not usable (`hit@4=0.0`, `recall@4=0.0`, `ndcg@4=0.0`, `candidate_recall=0.0`), so that cap is too small for a fair quality benchmark,
- the uncapped train-candidate-union scope is about `7,137` items on this dataset and still tends to hit Gemini free-tier quota windows during the first build.

Design implication:

- small-scope Gemini runs are good for validating infrastructure,
- they are not yet evidence that Gemini embeddings improve discovery quality here,
- the next meaningful comparison should increase the scoped item budget gradually while preserving resumability and comparing against the same scoped `tfidf_svd` baseline.

## 6. Slot-1 supervised learning plan

This is the primary ML objective for the first wave.

### 6.1 Core modeling question

We want to predict whether a candidate item should occupy slot 1 at recommendation time.

This must be framed as a supervised ranking or classification problem over candidate items, not as an unconstrained global classifier over every catalog item without candidate logic.

### 6.2 Recommended label framing

There are two sensible label framings. The implementation agent should likely support both, but start with the simpler one.

#### Option A: binary "future buy in eval window"

For a user, recommendation date, and candidate item:

- label `1` if the item is bought in the evaluation window,
- label `0` otherwise.

Pros:

- simple,
- matches the current `slot1_hit@1` metric reasonably well,
- easy for logistic regression.

Cons:

- ignores the exact timing of the buy inside the future window,
- may treat a buy at the end of the window the same as an immediate buy.

#### Option B: "buy within next N days"

Use a shorter post-cutoff horizon such as 7, 14, or 30 days.

Pros:

- closer to the real meaning of "next repurchase",
- better timing sensitivity.

Cons:

- with only 5 users, the label distribution may get too sparse.

Recommendation:

- Start with Option A for the first baseline,
- keep the code flexible so shorter horizons can be tested later.

### 6.3 Candidate set for slot 1

This is a key design choice.

The heuristic slot-1 model currently scores only previously bought items. That preserves the repurchase framing but creates a ceiling when future buys are new items.

Recommended phased approach:

#### Phase 1 candidate pool

Use historical bought items only.

Purpose:

- clean benchmark against the current slot-1 model,
- avoid changing too many degrees of freedom at once.

#### Phase 2 candidate pool

Expand with small additional candidate sources:

- same-category high-similarity items to previously bought items,
- embedding-nearest items to recent buys,
- top discovery items that look repurchase-like.

Purpose:

- test whether slot 1 can go beyond repeat-only behavior,
- address known ceiling cases like users whose eval-window buys are not repeats.

The implementation agent should keep these phases separate in config and reporting.

### 6.4 Positive/negative construction

For each user-time snapshot:

- positives are candidate items bought in the future window,
- negatives are candidate items not bought in the future window.

Because negatives will dominate:

- use class weighting or controlled negative subsampling,
- preserve reproducibility with deterministic sampling seeds,
- keep raw counts logged.

Potential negative strategy:

- include all positives,
- include all previously bought candidates if candidate pool is small,
- if candidate pool becomes large, subsample negatives but preserve:
  - recent interacted negatives,
  - same-category negatives,
  - high-semantic-similarity negatives,
  - random negatives.

This creates "hard negatives" that make the model useful.

### 6.5 Feature families for slot 1

The new ML model must not throw away the best signals already discovered.

#### A. Cycle and timing features

These come directly from the current heuristic success.

- `days_since_last_buy`
- `item_mu_cycle_days`
- `user_category_mu_cycle_days`
- `global_category_mu_cycle_days`
- `overdue_ratio`
- `timing_fit`
- `gap_support`
- time since category-level last buy
- category-cycle-fit

#### B. Repeat support and frequency features

- number of unique buy-days for the item
- number of raw buy events for the item
- number of unique buy-days in the category
- share of user buys from this item
- share of user buys from this category
- count of repeat gaps observed

#### C. Recency features

- days since last view of item
- days since last view of category
- days since last buy in category
- recency-decayed event weights

#### D. User-item interaction features

- prior views before first buy
- view-to-buy ratio
- recent views without recent buys
- number of recent interactions with the item

#### E. Category and catalog priors

- category-level buy intensity
- category-level view intensity
- item quality prior from catalog
- item popularity from monthly stats
- price distance from user median buy price

#### F. Embedding features

- item-to-user cosine
- item-to-buy-profile cosine
- item-to-recent-buy cosine
- item-to-category-history centroid cosine

#### G. Eligibility and guardrail features

- indicator for `days_since_last_buy >= min_days`
- indicator for enough item gap support
- indicator for category gap support

The ML system should use these as features, not hard filters at first, so we can learn whether the model wants to rely on them.

### 6.6 Logistic regression baseline

The logistic baseline is not just a cheap model. It is the first correctness test for the data framing.

Purpose:

- validate labels,
- validate candidate generation,
- identify which features carry signal,
- give a calibrated and interpretable baseline.

Recommended setup:

- model: `sklearn.linear_model.LogisticRegression`
- with class weights or balanced mode,
- standardized numerical features if needed,
- no leakage from future windows,
- report coefficients and calibration quality.

Expected use:

- first supervised slot-1 baseline,
- potentially a feature-screening step before CatBoost.

### 6.7 CatBoost model

CatBoost is the main tabular model target after logistic regression.

Why CatBoost:

- handles nonlinear feature interactions,
- strong tabular performance,
- supports categorical features if we choose to expose them,
- less preprocessing burden than some alternatives.

Recommended role:

- primary slot-1 classifier/ranker after baseline validation.

Potential training modes:

- binary classifier on future-buy labels,
- ranking objective if candidate sets and groups are modeled explicitly.

Recommendation:

- start with binary classification because it is simpler and easier to debug,
- then consider ranking mode if classification probabilities are not enough.

### 6.8 Ranking vs classification for slot 1

Even if training uses classification, inference is ranking:

- score all slot-1 candidates for a user,
- sort by predicted probability,
- pick the top eligible item.

Therefore:

- metrics should include both classification diagnostics and ranking outcomes,
- calibration matters, but ranking quality matters more.

Suggested diagnostics:

- AUC or PR-AUC on candidate labels,
- top-1 hit rate,
- mean reciprocal rank for future-buy items,
- coverage of repeat vs non-repeat future buys.

## 7. Discovery ML plan

The immediate branch priority is slot 1 plus embeddings, but the document should also define how discovery should evolve.

### 7.1 What to keep from the heuristic discovery system

Do not discard the current discovery decomposition yet. Keep:

- heuristic retrieval,
- MMR reranking,
- explicit diversity guardrails,
- price-fit and freshness features,
- behavior-derived user intent,
- explainable decomposition.

### 7.2 What to learn

Replace the fixed weighted sum with a learned reranker after retrieval is improved.

Candidate path:

1. Keep heuristic + semantic retrieval.
2. Build feature table for user-candidate pairs.
3. Train:
   - logistic regression baseline,
   - then CatBoost or ranking model.

Discovery labels can use:

- future buy as high relevance,
- future view as weaker relevance,
- or ordinal targets if supported.

### 7.3 Discovery features

Carry forward the current hand-built features:

- behavior component `B`,
- content component `C`,
- price fit `P`,
- quality prior `Q`,
- freshness `F`,
- category affinity,
- recent interaction suppression,
- semantic similarity features,
- popularity and quality priors,
- possibly pairwise diversity features for post-reranking.

The heuristic features are not obsolete. They are the first ML feature library.

### 7.4 Keep diversity as an explicit post-processing layer

Even with a learned reranker, MMR or a similar diversity-aware post-processing layer should remain.

Reason:

- the ML model may optimize relevance at the expense of redundancy,
- the current system already proved the value of explicit near-duplicate filtering.

## 8. Data design and training table plan

The implementation agent should build explicit training datasets rather than computing features only at runtime.

### 8.1 Suggested training dataset artifacts

Suggested intermediate artifacts:

- `artifacts/ml/slot1_train.parquet`
- `artifacts/ml/slot1_valid.parquet`
- `artifacts/ml/discovery_train.parquet`
- `artifacts/ml/discovery_valid.parquet`

Each row should correspond to:

- a user,
- a recommendation timestamp or split point,
- a candidate item,
- engineered features,
- label(s),
- metadata columns for analysis.

### 8.2 Key columns to include

- `user_id`
- `item_id`
- `category_id`
- `snapshot_date`
- all feature columns
- label columns
- train/eval fold identifier
- candidate source tags

Candidate source tags are important for later analysis. Example:

- `historical_buy_candidate`
- `heuristic_category_candidate`
- `semantic_candidate`
- `global_quality_candidate`

### 8.3 Temporal snapshot strategy

This is now implemented for supervised slot-1 training and should remain the default pattern for future models.

Current behavior:

- generate multiple monthly historical cutoffs from the train period,
- construct each snapshot using only events before that cutoff,
- label on the next horizon-specific forward window,
- train/tune with forward-chaining folds so later snapshots are never used to train earlier ones.

The shared implementation lives in `src/rolling_windows.py`, with slot-1-specific assembly in `src/slot1_temporal.py`.

Any future supervised model for ranks 2-5 should reuse that same rolling-window layer rather than introducing another ad hoc split builder.

## 9. Leakage prevention checklist

The implementation agent should treat this as a hard checklist.

### 9.1 Never use eval-period user events in features

No exceptions.

### 9.2 Do not let catalog monthly stats leak future relative to the cutoff unless they are truly pre-cutoff

This repo currently uses catalog monthly aggregate stats as given. If those stats reflect periods that extend beyond the evaluation date, they may encode future information.

The implementation agent must inspect whether the provided monthly `views` and `buys` fields are safe. If they are not safely time-aligned, there are two acceptable responses:

1. Treat them as challenge-provided static side information and document the limitation.
2. Exclude or isolate them in ablation runs so we can measure dependence on them.

This point deserves explicit treatment in any ML experiment report.

### 9.3 User embeddings must be recomputed per snapshot

Do not precompute user embeddings over full histories and reuse them in training.

### 9.4 Hard negatives must come from the candidate set visible at that time

Negative sampling should not depend on future relevance status in any indirect way.

## 10. Repo integration plan

The implementation agent should avoid turning the repo into a second, disconnected pipeline.

### 10.1 Preferred module additions

Several of the originally proposed modules now exist under more specific names:

- `src/embeddings.py`
- `src/rolling_windows.py`
- `src/slot1_temporal.py`
- `src/slot1_training.py`
- `src/slot1_logistic.py`
- `src/slot1_catboost.py`

If discovery ranking becomes supervised later, prefer mirroring this structure:

- generic rolling-window utilities stay in `src/rolling_windows.py`,
- discovery-specific temporal/table builders should live in a discovery-scoped module,
- model-specific trainers should stay thin and consume the shared temporal/table layer.

### 10.2 Config design

The current config layout already separates generic temporal settings from slot-1-specific choices:

- `embeddings:`
- `rolling_windows:`
- `slot1_validation:`
- `slot1_logistic:`
- `slot1_catboost:`

This separation should be preserved as more supervised models are added.

Rule of thumb:

- put cadence, cutoff, horizon, and fold-boundary settings in `rolling_windows`,
- put task-specific metrics, candidate-pool rules, and tie-break logic in a task-scoped block such as `slot1_validation`,
- keep model-specific estimator/tuning settings in model-scoped blocks.

Legacy `slot1_supervised` config is still supported as an alias, but new work should target `rolling_windows` and task-scoped validation blocks directly.

### 10.3 Pipeline integration strategy

Avoid replacing `run.py` immediately.

Better approach:

- keep current `run.py` working,
- allow config-driven selection between heuristic and ML components,
- preserve output schema so evaluation and downstream docs remain stable.

For example:

- heuristic slot1 + heuristic discovery,
- ML slot1 + heuristic discovery,
- ML slot1 + heuristic+semantic retrieval + heuristic ranking,
- ML slot1 + ML discovery reranking.

This lets experiments stay incremental.

## 11. Recommended experiment order

The future implementation agent should not attempt everything at once.

### Stage A: infrastructure

1. Add embedding module and item embedding artifact generation.
2. Add user-embedding construction from train events.
3. Add retrieval-analysis utilities and candidate recall reporting.

### Stage B: slot-1 supervised baseline

1. Build slot-1 feature table.
2. Train logistic regression.
3. Compare against heuristic slot 1 under the same evaluation split.
4. Report feature coefficients and error cases.

Status note: this stage is now implemented, and logistic uses the same rolling-window / forward-chaining protocol as CatBoost.

### Stage C: stronger slot-1 model

1. Train CatBoost on the same dataset.
2. Compare:
   - heuristic slot 1,
   - logistic regression,
   - CatBoost.
3. Add ablations:
   - without embeddings,
   - without catalog quality priors,
   - repeat-only candidates vs expanded candidates.

Status note: CatBoost now shares the same temporal snapshot path as logistic, so future comparisons should focus on feature quality, candidate-pool scope, and horizon choice rather than differing train/validation protocols.

### Stage D: discovery retrieval upgrade

1. Add semantic candidates.
2. Measure candidate recall gain.
3. Keep heuristic ranking first.

### Stage E: discovery ML reranker

1. Train logistic baseline on discovery features.
2. Train CatBoost reranker/classifier.
3. Preserve MMR post-processing.

## 12. What success looks like

The branch should not be judged by model sophistication. It should be judged by disciplined improvements over the baseline.

### 12.1 Slot 1 success criteria

Minimum:

- match the heuristic slot-1 metric in a reproducible way.

Target:

- improve `slot1_hit@1` over the current heuristic branch.

Stretch:

- improve both repeat cases and cases where future buys are not pure repeats by using expanded candidates.

### 12.2 Discovery success criteria

Minimum:

- improve candidate recall@K with semantic retrieval.

Target:

- improve `hit@4`, `recall@4`, or `ndcg@4` without a severe collapse in `ild@4`.

### 12.3 Engineering success criteria

- no evaluation leakage,
- reproducible artifacts,
- config-driven experiments,
- output schema preserved,
- tests for key feature logic and data framing.

## 13. Testing requirements for the future implementation agent

The ML branch will need more than just unit tests on helper functions.

### 13.1 Unit tests

Add tests for:

- embedding artifact row-to-item alignment,
- user-embedding construction from train-only data,
- feature-table generation,
- negative sampling determinism,
- temporal snapshot correctness,
- semantic candidate deduplication,
- candidate source tagging.

### 13.2 Integration tests

Add integration tests that verify:

- ML config can run end to end,
- output schema stays unchanged,
- no empty artifact files,
- model artifacts are created when requested,
- inference works from saved artifacts.

Current repo coverage already includes slot-1 temporal/integration checks in `tests/test_slot1.py` and `tests/test_pipeline_integration.py`. Future work should extend those tests instead of creating a separate validation path for each new model.

### 13.3 Analysis scripts or notebooks

Even if not checked in as notebooks, the branch should include a reproducible analysis path for:

- feature importance,
- coefficient review,
- retrieval recall,
- per-user error inspection.

## 14. Risks and likely failure modes

The implementation agent should plan around these risks, not discover them late.

### 14.1 Tiny effective sample size

Only 5 users exist, so naive train/eval framing may leave very little supervised signal.

Mitigation:

- use multiple historical snapshots,
- keep models simple first,
- favor robust features over deep architectures.

### 14.2 Spurious popularity learning

A model may learn to over-predict popular items via catalog stats.

Mitigation:

- ablate popularity features,
- track candidate-source dependence,
- inspect feature importance.

### 14.3 Retrieval/ranking confusion

A poor ranking model can be blamed for missing items that were never retrieved.

Mitigation:

- separately evaluate retrieval recall,
- log whether each future relevant item existed in the candidate set.

### 14.4 Semantic embeddings that look good but add no recall

This is common if the metadata is too thin or too noisy.

Mitigation:

- measure retrieval recall directly,
- compare TF-IDF lexical retrieval vs dense embeddings,
- do not assume embeddings help without evidence.
- avoid reading too much into tiny-scope free-tier smoke tests; a very small embedding scope can fail by excluding relevant items before semantic quality even has a chance to matter.

### 14.5 Overfitting to a single cutoff

Mitigation:

- generate multiple historical training snapshots,
- keep the official cutoff as the final comparison.

## 15. Explicit recommendations to the future implementation agent

If there is limited time, follow this order exactly:

1. Build item embeddings and user embeddings.
2. Evaluate semantic retrieval recall@K before training CatBoost.
3. Implement a slot-1 logistic regression baseline on expanded tabular features.
4. Only after the baseline is trustworthy, train CatBoost.
5. Keep the heuristic discovery system alive while upgrading retrieval.
6. Do not replace MMR until the learned reranker has clearly better relevance.
7. Treat the current heuristic feature set as the first feature library, not as something to discard.

If the next task is to add another supervised model, keep the same architecture boundary:

1. reuse `src/rolling_windows.py` for generic windows/folds,
2. add task-specific temporal/table assembly in a task-scoped helper module,
3. keep the model trainer focused on estimator-specific fitting/tuning only,
4. avoid introducing another parallel temporal-validation implementation.

## 16. Concrete implementation notes by existing file

This section is intentionally practical.

### `src/io_utils.py`

Good place to add:

- richer catalog text preparation,
- structured text assembly for embeddings,
- helpers to persist/load embedding artifacts.

### `src/pipeline.py`

Should remain the top-level orchestration path. Prefer config switches over parallel ad hoc entrypoints.

### `src/slot1.py`

Use as the source of truth for:

- dedupe rules,
- cycle estimation,
- current successful timing features.

Do not throw these away. Reuse them in `ml_features.py`.

### `src/discovery.py`

Use as the source of truth for:

- current candidate generation,
- current user intent definitions,
- current discovery feature ideas.

### `src/eval.py`

Preserve current metric definitions. If retrieval analysis metrics are added, add them alongside the existing evaluation rather than silently modifying it.

## 17. Final guidance

The ML branch should be evolutionary, not revolutionary.

The current heuristic system already taught us:

- what features matter,
- where leakage risks live,
- where the hard ceiling is,
- and where the candidate bottlenecks are.

The right next step is not "replace everything with CatBoost". The right next step is:

- improve candidate recall with embeddings,
- turn the strongest heuristic signals into supervised features,
- validate with logistic regression,
- then scale up to CatBoost.

That is the intended spirit of this branch.
