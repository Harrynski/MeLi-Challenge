# Agent Notes: Modeling Rationale

This document explains why each modeling choice was made for the MeLi carousel challenge and how the design fits the provided data.

## 1) Problem Framing

The task requires **5 personalized items per user** with asymmetric goals:

- **Slot 1:** likely repurchase (precision-oriented).
- **Slots 2-5:** relevant discovery (coverage/diversity-oriented).

Given this asymmetry, we use **two different ranking logics** instead of one monolithic model.

## 2) Why Slot 1 Uses Hierarchical Repurchase Propensity

### Choice
A hierarchical cycle-based propensity model:

- user-item repurchase gaps (most specific), then fallback to
- user-category gaps, then
- global-category gaps, then
- global gap prior.

### Why this was selected

1. **Data sparsity per user-item:** many user-item pairs have few repeat buys.
2. **Need for robust fallback:** pure user-item survival modeling is brittle with sparse histories.
3. **Interpretability:** easy to explain in interviews and docs ("item is overdue relative to expected cycle").
4. **Temporal behavior fit:** repurchases are naturally interval-driven.

### Practical protections

- dedupe same-day duplicate buys,
- use only positive inter-buy gaps,
- clamp estimated cycle (`mu`) into sensible bounds,
- thresholded selection (`p >= 0.55`),
- deterministic fallback score when confidence is low.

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

- **Slot 1 metric:** `slot1_hit@1` (repurchase precision signal).
- **Slots 2-5 metrics:** `hit@4`, `recall@4`, `ndcg@4`, `ild@4`.

This combination captures both relevance and diversity, matching the carousel objective.

## 6) Tradeoffs and Defaults

- The current approach prioritizes **robustness + explainability + reproducibility**.
- It is intentionally not ANN/vector-DB optimized yet.
- It is suitable for challenge delivery and easy to extend in production directions.

## 7) Next Iteration Ideas

- learn weights from temporal validation instead of fixed defaults,
- add category-level seasonality,
- add calibrated uncertainty for slot-1 propensity,
- replace lexical title matching with embedding retrieval when scale requires it.

