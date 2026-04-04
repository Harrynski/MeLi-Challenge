# Modeling Design Review and Final Choice

## 0) Current implementation note

This document captures the original modeling review that led to the current heuristic-first architecture. Some parts are now historical.

For the latest repo state, future agents should also read `README.md`, `agent.md`, and `ml_model_design.md`. In particular:

- `src/rolling_windows.py` now contains the shared rolling-window and forward-chaining logic for supervised training.
- `src/slot1_temporal.py` and `src/slot1_training.py` now contain the slot-1-specific temporal and training-table helpers.
- both `src/slot1_logistic.py` and `src/slot1_catboost.py` use that same rolling temporal path,
- `src/slot1_supervised.py` is now a backward-compatible shim rather than the main implementation surface.

When this document disagrees with current code behavior, treat the current code and the newer handoff docs as authoritative.

## 1) Challenge objective and practical constraints

The MeLi challenge asks for a personalized 5-item carousel per user:

- Slot 1 must be a likely repurchase from that user's prior buys.
- Slots 2-5 must be relevant recommendations.
- The solution must be reproducible and justified.

From the provided data, these constraints matter for model selection:

- Only 5 users are available.
- User activity contains `view` and `buy` events (no search query text, no cart events, no coupon exposure fields).
- User histories are usable over time, but cross-user overlap is very low.
- Catalog metadata is rich enough for content and quality signals (`title`, `category_id`, `price`, monthly `views/buys` stats).

These realities make robust, fallback-heavy modeling more reliable than heavy collaborative or black-box approaches.

---

## 2) Detailed review of previous options

## 2.1 Slot 1 (repurchase item)

### Option A: RFM / category heuristic

**Idea**  
Estimate an average repurchase cycle (for example by category), then pick items that are "due".

**Strengths**
- Very interpretable.
- Fast to implement and explain.
- Works decently when recurring purchase behavior is clear.

**Weaknesses**
- A pure category average can miss user-specific cadence.
- Can fail for sparse items or mixed durable/consumable behavior in the same category.

**Verdict**  
Good baseline, but should be upgraded with user-item and user-category fallback logic.

---

### Option B: Survival analysis (Weibull/Poisson hazard)

**Idea**  
Model time-to-next-purchase probability formally.

**Strengths**
- Statistically principled for time-to-event problems.
- Handles censoring conceptually.

**Weaknesses in this dataset**
- Per user-item data is sparse for strict survival fitting.
- Many repeated same-day buys require careful deduplication to avoid biased intervals.
- More complexity than needed for small evaluation scale.

**Verdict**  
Useful inspiration, but full per user-item survival is too brittle here. Better to use a simplified cycle-propensity model with shrinkage/fallbacks.

---

### Option C: Binary classifier ("buy in next N days")

**Idea**  
Supervised label for near-future repurchase.

**Strengths**
- Flexible feature interactions.
- Easy to extend when more behavioral features exist.

**Weaknesses in this dataset**
- Feature set originally proposed includes unavailable signals (coupon/discount/search-intent fields).
- Very small user set raises overfitting risk.
- Requires careful temporal labeling and negative sampling to be stable.

**Verdict**  
This was originally not the best primary choice for the first implementation pass. Since then, the repo has added supervised logistic and CatBoost slot-1 paths under a shared rolling-window temporal protocol, while keeping the heuristic model as the baseline and fallback.

---

## 2.2 Slots 2-5 (discovery items)

### Option A: Retrieval + reranking (hybrid)

**Idea**  
Retrieve candidate items from catalog signals, then rerank with relevance + diversity.

**Strengths**
- Matches production recommender architecture patterns.
- Scales to large catalogs.
- Can stay deterministic and reproducible.
- Does not depend on cross-user interaction overlap.

**Weaknesses**
- Needs careful feature weighting and candidate filtering.
- Requires explicit diversity logic to avoid near duplicates.

**Verdict**  
Best fit for this challenge and data.

---

### Option B: Collaborative filtering (ALS / matrix factorization)

**Idea**  
Learn latent user/item factors from interaction matrix.

**Strengths**
- Strong when many users interact with overlapping items.
- Can discover non-obvious associations.

**Weaknesses in this dataset**
- With only 5 users and low overlap, latent factors are unstable.
- Cold-start and sparsity dominate behavior.
- Hard to justify as a reliable primary signal here.

**Verdict**  
Not suitable as the core method for this challenge dataset.

---

### Option C: Association rules (market basket)

**Idea**  
Use frequent co-occurrence rules (A -> B).

**Strengths**
- Fast and simple.
- Useful for short-term complements.

**Weaknesses in this dataset**
- Low support due small user base.
- Can over-focus on local co-occurrence and ignore broader preference relevance.
- Better as an auxiliary feature than a full recommender.

**Verdict**  
Reasonable auxiliary signal, weak as standalone strategy.

---

### Optional LLM reranking

**Potential role**
- Explanation generation or tie-break reranking with strict constraints.

**Concern**
- Original proposal referenced recent search-query text, which is not present in the data.
- We do have `view` and `buy` events by `item_id`, so user intent can be inferred from interacted items, but not from literal query strings.
- For this challenge, deterministic scoring is easier to evaluate and reproduce.

**Verdict**  
Optional add-on, not core ranking logic.

---

## 2.3 Embedding-based extension (recommended next step)

### What embeddings can improve

- Better semantic matching than lexical token overlap (for example, synonyms and phrasing variants in titles).
- Better candidate coverage for slots 2-5 by retrieving "conceptually similar" products.
- A soft user-similarity signal: users may map close in embedding space even without exact item overlap.

### Practical use in this project

1. Build item embeddings from catalog text fields (`title`, optional enriched text if available).
2. Create a user embedding as a time-decayed weighted average of embeddings from viewed/bought items.
3. Retrieve top-N nearest items by cosine similarity.
4. Blend this semantic score into discovery scoring (alongside behavior, price fit, quality prior, freshness).
5. Keep MMR reranking for diversity.

### Limits and caveat

- Embeddings help semantic retrieval and relevance, but they do not solve the low-sample issue for classic collaborative filtering.
- For challenge reproducibility, keep deterministic scoring as primary and treat embedding retrieval as a controlled extension.

**Verdict**  
Strong improvement path for slots 2-5; not a replacement for Slot-1 repurchase logic.

---

## 3) Final modeling choice

We implement a two-part hybrid design:

### Slot 1: Hierarchical repurchase propensity model

Use repurchase-cycle estimation with reliability-weighted fallback:

1. user-item gap estimate (most specific),
2. user-category gap estimate,
3. global-category gap estimate,
4. global prior gap.

Then score items by an overdue + frequency propensity function, with safeguards:

- dedupe same-day duplicate buys,
- require minimum days since last buy,
- probability threshold with deterministic fallback ranking.

This preserves interpretability while being robust to sparse histories.

---

### Slots 2-5: Retrieval + weighted scoring + MMR diversification

1. **Candidate retrieval** from top user-interest categories plus high-quality global fallback.
2. **Scoring** with blended components:
   - behavior signal from time-decayed buys/views,
   - content similarity from title/category profile,
   - price-fit to user range,
   - catalog quality prior,
   - freshness penalty for very recent interactions.
3. **MMR rerank** to improve list-level diversity and avoid near-duplicate recommendations.

This design is scalable, reproducible, and fits available data signals.

---

## 4) Why this final choice is the best fit

- Handles slot asymmetry directly (repurchase precision vs discovery relevance).
- Uses only observed signals in the provided data.
- Works under sparse-user conditions where CF is weak.
- Produces explainable per-item component scores.
- Supports clear offline evaluation with temporal split.

In short: this approach gives the strongest balance of correctness, robustness, and interview-level technical depth for this challenge.
