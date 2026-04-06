# Improved Local Embeddings Handoff

Historical note on April 5, 2026: this handoff captures the repo state before the full-fidelity scoped-embeddings fix and the latest Gemini reruns. `configs/gemini_free_small.yaml` is no longer only a plumbing check; the April 5, 2026 benchmark made it the best current discovery configuration. Use [discussion/05_gemini_free_small.md](/Users/nicnash/Repos/MeLi%20Challenge/discussion/05_gemini_free_small.md) for the current Gemini-specific guidance and metric comparison.

## Summary

This repo’s discovery stack is already in the right overall shape: heuristic retrieval, optional semantic expansion, weighted `B/C/P/Q/F` scoring, then MMR reranking. The practical issue is the semantic provider. API-backed embeddings are now deprioritized for core evaluation because quota windows and network dependence make retrieval benchmarking noisy and slow to iterate.

The main path to continue from here is a local dense provider that drops into the existing embedding interface without changing the rest of discovery.

Lock in this direction:
- Add a new local provider named `sentence_transformers`.
- Use `intfloat/multilingual-e5-small` as the default local dense model.
- Keep `tfidf_svd` in the repo as the baseline and fallback provider.
- Keep the current discovery architecture intact: heuristic retrieval + semantic expansion + weighted scoring + MMR.
- Do not implement CatBoost for slots 2-5 yet.
- Do not replace the repo default config yet; make the new path an explicit experiment config first.

The goal of this work is not “fancier embeddings.” The goal is to improve slots 2-5 candidate recall and pre-rerank relevant-item rank without API quotas or network fragility.

`configs/gemini_free_small.yaml` remains useful only as a plumbing/progress-check config. It proved the OpenAI-compatible API path works, but its tiny scoped run is not a meaningful quality benchmark. Local dense embeddings are the main path to evaluate retrieval-quality improvements for slots 2-5.

## Status Update

Implementation is complete in the repo:

- `sentence_transformers` is now a supported provider in `src/embeddings.py`
- `configs/e5_local.yaml` exists as the explicit local dense experiment config
- tests cover provider defaults, cache reuse/invalidation, missing dependency behavior, and mocked end-to-end pipeline compatibility
- `sentence-transformers` was installed into the project virtualenv and the full test suite passed on April 4, 2026

First full benchmark comparison on April 4, 2026:

- TF-IDF baseline `configs/default.yaml` run `20260404T185403Z`:
  - `candidate_recall=0.2268`
  - `best_future_relevant_rank_pre_rerank=485.5`
  - `hit@4=0.2`
  - `recall@4=0.0111`
  - `ndcg@4=0.0148`
  - `ild@4=0.9330`
- Local dense `configs/e5_local.yaml` run `20260404T223715Z`:
  - `candidate_recall=0.2268`
  - `best_future_relevant_rank_pre_rerank=464.75`
  - `hit@4=0.0`
  - `recall@4=0.0`
  - `ndcg@4=0.0`
  - `ild@4=0.9639`

Interpretation:

- The first dense run did not improve candidate recall.
- It did slightly improve the best pre-rerank relevant-item rank.
- That improvement did not translate into better final ranking quality; downstream discovery metrics collapsed.
- Because of that, `tfidf_svd` should remain the repo default and `sentence_transformers` should stay experimental until tuning shows better retrieval or ranking outcomes.

## Key Changes

### 1. Add a local dense embedding provider

In [src/embeddings.py](/Users/nicnash/Repos/MeLi%20Challenge/src/embeddings.py):

- Extend provider normalization so `embeddings.provider` accepts `sentence_transformers`.
- Add a provider settings reader for `embeddings.providers.sentence_transformers`.
- Add a build function that:
  - loads a SentenceTransformer model once,
  - encodes catalog `embedding_text` in batches,
  - L2-normalizes the resulting matrix,
  - returns the same artifact shape and metadata style already used by the existing providers.
- Reuse the current artifact cache contract:
  - `artifacts/item_embeddings.npy`
  - `artifacts/item_embedding_index.json`
- Include in metadata:
  - `provider: sentence_transformers`
  - `model_name: intfloat/multilingual-e5-small`
  - `provider_settings`
  - `embedding_dimension`
  - `catalog_signature`
  - `source_text_recipe`
- Do not add partial-batch checkpointing for the local provider in v1.
- If the dependency is missing and this provider is selected, raise a clear runtime error telling the user to install the new requirement.

Default provider settings to implement:
- `model: intfloat/multilingual-e5-small`
- `batch_size: 64`
- `device: cpu`
- `normalize_embeddings: true`
- `local_files_only: false`

Implementation choice:
- Encode item texts as documents.
- Keep user vectors as recency-weighted averages of item vectors.
- Do not add a separate query-text encoder path in v1.

### 2. Keep the current discovery pipeline shape

Do not redesign [src/discovery.py](/Users/nicnash/Repos/MeLi%20Challenge/src/discovery.py).

Keep all of this unchanged:
- heuristic candidate retrieval,
- semantic candidate expansion through `ItemEmbeddingStore.topk(...)`,
- existing similarity features from `candidate_embedding_features(...)`,
- lexical content score,
- weighted `B/C/P/Q/F` score,
- MMR reranking.

Important v1 interpretation of “hybrid”:
- hybrid means heuristic retrieval + lexical title matching + dense semantic embeddings,
- not dual-provider retrieval with both TF-IDF and dense stores active at the same time.

This keeps the implementation small and lets us compare providers fairly.

### 3. Add a reproducible local experiment config

Add a new config file:
- [configs/e5_local.yaml](/Users/nicnash/Repos/MeLi%20Challenge/configs)

Set it up as follows:
- same split/eval behavior as `configs/default.yaml`
- `embeddings.provider: sentence_transformers`
- `embeddings.enabled: true`
- `embeddings.force_rebuild: false`
- `embeddings.scope: full_catalog`
- `embeddings.semantic_top_k: 250`
- `embeddings.content_blend_weight: 0.45`
- `embeddings.providers.sentence_transformers.model: intfloat/multilingual-e5-small`
- `embeddings.providers.sentence_transformers.batch_size: 64`
- `embeddings.providers.sentence_transformers.device: cpu`

Do not change `configs/default.yaml` in this task.

### 4. Update dependency and docs

In `requirements.txt`:
- add `sentence-transformers`

Do not add extra provider-specific SDKs beyond what `sentence-transformers` needs transitively.

In [README.md](/Users/nicnash/Repos/MeLi%20Challenge/README.md):
- document the new local provider,
- position it as the recommended next-step path for discovery experiments,
- explain that it avoids API quotas and is the preferred reproducible benchmark path,
- keep Gemini/API configs documented as optional comparison paths rather than the main recommendation.

In the handoff doc `discussion/09_improved_local_embeddings.md`:
- summarize why API embeddings were deprioritized,
- state that `gemini_free_small` was only a plumbing test,
- state that local dense embeddings are now the main path to evaluate retrieval quality improvements for slots 2-5.

### 5. Define the evaluation sequence for the next agent

After implementation, run these experiments in order:

1. Current baseline:
   - `configs/default.yaml`
   - record `candidate_recall`, `best_future_relevant_rank_pre_rerank`, `hit@4`, `recall@4`, `ndcg@4`, `ild@4`

2. Local dense baseline:
   - `configs/e5_local.yaml`
   - compare against the same metrics

3. If local dense is promising, tune only these knobs first:
   - `semantic_top_k`: `250`, `400`, `500`
   - `content_blend_weight`: `0.45`, `0.60`

Decision rule:
- prioritize `candidate_recall` and `best_future_relevant_rank_pre_rerank` first,
- only then judge `hit@4`, `recall@4`, and `ndcg@4`,
- keep `ild@4` from collapsing materially.

Do not start a slots 2-5 CatBoost reranker unless local dense retrieval improves recall or at least materially improves pre-rerank relevant ranks.

## Interfaces And Defaults

Public/config interface additions:

```yaml
embeddings:
  provider: sentence_transformers
  providers:
    sentence_transformers:
      model: intfloat/multilingual-e5-small
      batch_size: 64
      device: cpu
      normalize_embeddings: true
      local_files_only: false
```

No changes to public JSON output shapes are required.

No changes to `ItemEmbeddingStore`, `UserEmbeddingProfile`, or recommendation payload structure are required.

## Test Plan

Add tests without downloading real models during CI.

Unit tests:
- provider alias resolution accepts `sentence_transformers`
- provider settings are read with the defaults above
- cache reuse works when provider/settings/signature are unchanged
- cache invalidates when the local model name changes
- missing dependency produces a clean actionable error

Integration-style tests:
- monkeypatch the SentenceTransformer class to return deterministic vectors
- verify `ensure_item_embeddings(...)` builds a valid local dense store
- verify `build_user_embedding_profile(...)` works unchanged with the dense store
- verify `candidate_embedding_features(...)` produces non-empty similarity columns
- add one pipeline test using a mocked local provider config to confirm end-to-end compatibility

Acceptance scenarios:
- local dense build completes without any API key
- artifacts are reused on the second run
- the run produces recommendations and metrics with no schema regressions
- the local dense run is benchmarkable against the existing TF-IDF baseline

## Assumptions

- The catalog language mix justifies a multilingual model, so `intfloat/multilingual-e5-small` is the default.
- CPU execution is the default target; no GPU-specific behavior is required in v1.
- First run may download model weights from Hugging Face into the user cache; weights are not stored in the repo.
- Weighted averaging of item embeddings remains the user-profile construction method in v1.
- “Hybrid” in this plan means heuristic + lexical + dense semantic signals, not simultaneous TF-IDF and dense embedding stores.
- If local dense embeddings do not beat `tfidf_svd` on retrieval diagnostics, the repo should keep `tfidf_svd` as the default provider and treat the new provider as experimental only.
