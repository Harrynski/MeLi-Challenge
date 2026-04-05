# Gemini Free Small

## Summary

`configs/gemini_free_small.yaml` is now the best current discovery benchmark in this repo.

On the April 5, 2026 rerun (`20260405T131059Z`), it beat the TF-IDF baseline on every important slots 2-5 metric while keeping slot 1 unchanged:

- `slot1_hit@1`: `0.4` vs `0.4`
- `hit@4`: `0.6` vs `0.2`
- `recall@4`: `0.0417` vs `0.0111`
- `ndcg@4`: `0.1265` vs `0.0148`
- `candidate_recall`: `0.2682` vs `0.1821`
- `best_future_relevant_rank_pre_rerank`: `155.0` vs `501.75`

Benchmark artifacts:

- TF-IDF baseline: `20260405T023727Z`
- Gemini small: `20260405T131059Z`

## How It Works

`gemini_free_small` does not change the overall recommender architecture. It only swaps the discovery embedding provider and limits the embedding build to a smaller, curated subset.

What stays the same as `configs/default.yaml`:

- same train/eval temporal split
- same slot 1 logic
- same heuristic discovery retrieval
- same weighted `B/C/P/Q/F` scoring
- same MMR reranking
- same strict final `max_candidates` cap of `2000`

What changes:

- `embeddings.provider: openai_compatible`
- endpoint: `https://generativelanguage.googleapis.com/v1beta/openai/embeddings`
- model: `gemini-embedding-001`
- `embeddings.scope: train_candidate_union`
- `embeddings.scope_max_items: 1000`

In practice, the run works like this:

1. The pipeline still builds discovery intent and retrieves candidates from the full prepared catalog.
2. The embedding store is built only for a scoped subset, not the full catalog.
3. That scoped subset includes:
   - all pre-cutoff `buy` and `view` items needed for user semantic profiles
   - plus the union of train-time heuristic discovery candidates
   - then trimmed deterministically to `1000` items
4. Gemini embeddings are requested in batches through the OpenAI-compatible API path.
5. Those embeddings are used for semantic nearest-neighbor expansion and semantic similarity features inside the existing discovery scorer.
6. Final recommendation assembly still goes through the same scoring and diversification stack as the baseline.

This means the config is not “a different recommender.” It is the same recommender with a stronger semantic provider and a cheaper embedding scope.

## Why It Beat The TF-IDF Baseline

Latest comparison on April 5, 2026:

| Metric | TF-IDF baseline | Gemini small |
| --- | ---: | ---: |
| `slot1_hit@1` | `0.4` | `0.4` |
| `hit@4` | `0.2` | `0.6` |
| `recall@4` | `0.0111` | `0.0417` |
| `ndcg@4` | `0.0148` | `0.1265` |
| `candidate_recall` | `0.1821` | `0.2682` |
| `best_future_relevant_rank_pre_rerank` | `501.75` | `155.0` |

The concrete takeaways:

- Slots 2-5 hit rate improved from `20%` to `60%`.
- Discovery recall improved by about `3.75x`.
- NDCG improved by about `8.6x`.
- Candidate recall improved by about `47%` relative.
- Relevant items appeared much earlier before reranking (`155.0` vs `501.75`).

Inference from the metrics:

- Gemini’s dense embeddings are likely retrieving semantically related items that the TF-IDF + SVD baseline misses or ranks much later.
- The recent full-fidelity scope fix matters here. Earlier small-scope Gemini runs were unfairly weak because scope affected more than the embedding store. After the fix, the full catalog still drives retrieval and ranking, while Gemini improves only the semantic layer.
- The strict final `max_candidates` cap also makes this comparison fairer, because both runs now operate under the same bounded candidate-pool contract.

## Why Slot 1 Did Not Change

`slot1_hit@1` stayed at `0.4` in both runs because slot 1 is still driven by the repurchase model path, not by the discovery embedding provider.

That is useful: it means the gain from `gemini_free_small` is concentrated in slots 2-5 rather than being mixed with a separate slot 1 change.

## Tradeoffs

`gemini_free_small` is better than the TF-IDF baseline on current quality metrics, but it is not free operationally.

- It requires a valid `GEMINI_API_KEY`.
- It depends on network access and API availability.
- It can take several minutes even at the `1000`-item scope.
- Free-tier quota windows can still interrupt the first build.
- Resumable embedding checkpoints reduce pain, but they do not remove quota limits.

So the practical guidance is:

- use `gemini_free_small` when you want the best current discovery benchmark
- use `e5_local` when you want an offline-only dense comparison path
- keep TF-IDF as the simplest baseline reference

## Bottom Line

As of April 5, 2026, `configs/gemini_free_small.yaml` is no longer just a plumbing smoke test. It is the best-performing discovery configuration currently benchmarked in this repo, and it clearly outperforms the TF-IDF baseline on the latest rerun.
