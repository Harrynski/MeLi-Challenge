# MeLi Challenge Solution Report

## 1. Objective

The goal is to build a personalized carousel of 5 items for each user. The first slot must be a previously purchased item with high repurchase probability, while the other 4 slots must be relevant recommendations that can be justified technically and evaluated reproducibly.

The final system is designed as an asymmetric hybrid recommender because the carousel actually contains two different recommendation problems:

- Slot 1 is a repurchase prediction problem.
- Slots 2-5 are a discovery recommendation problem.

That distinction is the main design decision behind the whole solution.

## 2. Proposed Solution

The proposed solution uses a two-part architecture:

- For Slot 1, the system estimates repurchase propensity from user purchase history using a hierarchical cycle model, with supervised logistic and CatBoost alternatives available on the same temporal feature table.
- For Slots 2-5, the system uses candidate retrieval, weighted ranking, semantic expansion, and MMR diversification to produce relevant but non-redundant recommendations.

This design fits the challenge because the dataset has only 5 users, very low cross-user overlap, and strong catalog metadata. In that setting, explainable and temporally safe methods are more reliable than pure collaborative filtering or an LLM-only ranking system.

## 3. Solution Components

### 3.1 Data Preparation

The pipeline starts by loading:

- the product catalog,
- the user view and buy histories,
- the configuration that defines the active modeling path.

Then it prepares:

- normalized catalog features such as title, category, price, and catalog-quality priors,
- cleaned user event histories,
- a temporal train/eval split to avoid leakage,
- optional item embeddings for semantic retrieval.

### 3.2 Slot 1: Repurchase Recommendation

Slot 1 is handled separately because it must recommend something the user has already bought.

The base method is a hierarchical repurchase model built from:

1. user-item purchase gaps,
2. user-category purchase gaps,
3. global-category purchase gaps,
4. a global fallback prior.

The key idea is not to reward items just for being old. Instead, the model estimates whether an item is close to its expected repurchase cycle. This avoids over-ranking stale one-off purchases.

Practical safeguards include:

- deduplicating same-day duplicate buys,
- using only positive inter-buy gaps,
- clamping cycle estimates to sensible bounds,
- applying a minimum days-since-last-buy threshold,
- falling back deterministically when confidence is weak.

The repository also includes supervised Slot-1 alternatives:

- logistic regression as the transparent baseline,
- CatBoost as the stronger nonlinear tabular model.

Both supervised models use the same rolling temporal training and validation protocol, so comparisons stay fair.

### 3.3 Slots 2-5: Discovery Recommendation

Slots 2-5 are optimized for discovery relevance and variety rather than repurchase precision.

The discovery pipeline has four stages:

1. Retrieve candidates from the user's top-interest categories plus global quality fallback.
2. Expand candidates semantically using item embeddings when enabled.
3. Score candidates with explicit weighted components:
   `B` behavior affinity, `C` content relevance, `P` price fit, `Q` quality prior, `F` freshness.
4. Rerank with MMR to improve diversity and avoid near-duplicate results.

This architecture was chosen because it is:

- explainable,
- scalable,
- reproducible,
- appropriate for sparse-user data,
- strong enough to combine lexical, behavioral, and semantic signals.

### 3.4 Semantic Embeddings

Embeddings are used as a controlled extension to improve candidate recall and semantic matching, especially for discovery.

The system supports:

- a deterministic local lexical baseline,
- local dense embeddings,
- API-backed dense embeddings through an OpenAI-compatible interface.

The important modeling lesson is that embeddings are useful because they help relevant items enter the candidate pool. If a relevant item never becomes a candidate, reranking cannot recover it.

### 3.5 Final Carousel Assembly

The final output is built by:

1. selecting the best Slot-1 repurchase item,
2. selecting the top 4 discovery items after reranking,
3. combining them into a 5-item ordered carousel,
4. writing recommendations and evaluation artifacts.

## 4. Why These Design Choices

The main rationale for the solution is:

- The challenge is asymmetric, so the recommender should also be asymmetric.
- The dataset is too small and sparse for collaborative filtering to be the main solution.
- Temporal correctness matters more than chasing a more complex but leak-prone model.
- Explicit scoring components are easier to justify than a black-box end-to-end ranker.
- Semantic expansion helps solve the candidate-recall bottleneck in discovery.
- MMR is important because a carousel should not show several almost identical items.

In short, the solution prioritizes robustness, explainability, and evaluation discipline while still leaving room for stronger supervised and semantic components.

## 5. Offline Evaluation

The recommender is evaluated with a temporal split:

- train period: before `2025-02-01`
- evaluation period: `2025-02-01` to `2025-03-01`

The main offline metrics are:

- `slot1_hit@1` for Slot 1,
- `hit@4`, `recall@4`, and `ndcg@4` for discovery relevance,
- `ild@4` for diversity.

These metrics do not replace online experimentation, but they are temporally correct proxies for recommendation quality.

## 6. Flow Diagram

### Mermaid Version

```mermaid
flowchart LR
    A[Input Data<br/>Catalog + User Histories]
    B[Feature Preparation<br/>Clean events, catalog features, temporal split]
    C[Embedding Layer<br/>Load or build item embeddings]
    D[Slot 1 Engine<br/>Repurchase cycle scoring<br/>or supervised slot-1 model]
    E[Discovery Retrieval<br/>Category retrieval + quality fallback]
    F[Semantic Expansion<br/>Nearest-neighbor candidate expansion]
    G[Discovery Ranking<br/>Weighted B/C/P/Q/F score]
    H[Diversification<br/>MMR + duplicate/category controls]
    I[Final Carousel<br/>1 repurchase + 4 discovery items]
    J[Offline Evaluation<br/>slot1_hit@1, hit@4, recall@4, ndcg@4, ild@4]
    K[Artifacts<br/>Recommendations, metrics, reports]

    A --> B
    B --> C
    B --> D
    B --> E
    C --> F
    E --> F
    F --> G
    G --> H
    D --> I
    H --> I
    I --> J
    J --> K
```

### Text Fallback

```text
Catalog + User Histories
        ->
Feature Preparation + Temporal Split
        ->
Slot 1 Repurchase Logic
        + 
Discovery Retrieval -> Semantic Expansion -> Weighted Ranking -> MMR Diversification
        ->
Final 5-Item Carousel
        ->
Offline Evaluation
        ->
Artifacts / Reports
```

## 7. Proposed Production Metric

If this solution were deployed to all Mercado Libre users, the primary quality metric I would propose is:

**Incremental Carousel Purchase Rate**

Definition:

```text
Incremental Carousel Purchase Rate
= Purchase Rate in treatment - Purchase Rate in control
```

Where:

- `treatment` is the experience with the personalized carousel,
- `control` is the baseline carousel or current production alternative,
- `Purchase Rate` is the fraction of exposed users who purchase at least one item that was shown in the carousel within a fixed attribution window, such as 7 days.

More explicitly:

```text
Purchase Rate
= users who bought at least one previously shown carousel item
  ----------------------------------------------------------
                users exposed to the carousel
```

### Why This Is The Best Single Metric

- It is closer to business value than CTR alone.
- It works for both parts of the carousel: repurchase and discovery.
- It measures whether the carousel actually changes user behavior, not just whether it gets clicks.
- It is easy to evaluate through an A/B test.

### Recommended Guardrails

If more context is needed, I would monitor these as secondary guardrails:

- click-through rate,
- add-to-cart rate,
- GMV per thousand impressions,
- diversity and catalog spread,
- latency and failure rate.

But if I must choose only one primary production metric, I would keep **Incremental Carousel Purchase Rate**.

## 8. Conclusion

The proposed solution treats the carousel as two linked but different recommendation tasks. Slot 1 focuses on repurchase precision, while Slots 2-5 focus on discovery relevance and diversity. This leads to a system that is explainable, reproducible, and well aligned with the challenge constraints. The recommended production metric, Incremental Carousel Purchase Rate, keeps the evaluation focused on real business impact rather than only proxy engagement signals.
