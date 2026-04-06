# Metrics and Evaluation Methods

This document explains the evaluation protocol and each metric used by the recommender pipeline.

## Notation (Variables Used Across Metrics)

To avoid ambiguity, we define all symbols used later:

- $u$: user index.
- $r$: rank position in the recommended list (for $@4$, $r \in \{1,2,3,4\}$).
- $p_r$: item recommended at rank $r$.
- $P$: predicted discovery list for slots 2-5:

$$
P = [p_2, p_3, p_4, p_5]
$$

- $V_{eval}$: set of items the user viewed in the eval window.
- $B_{eval}$: set of items the user bought in the eval window.
- $R_{eval}$: set of relevant eval items:

$$
R_{eval} = V_{eval} \cup B_{eval}
$$

- $gain(p_r)$: relevance gain assigned to item at rank $r$ (buy/view/non-relevant mapping defined later).
- $DCG@4$: Discounted Cumulative Gain at cutoff 4.
- $IDCG@4$: Ideal (maximum possible) $DCG@4$ for the same user/eval positives.
- $NDCG@4$: normalized ranking quality:

$$
NDCG@4 = \frac{DCG@4}{IDCG@4}
$$

## 1) Evaluation Objective

The carousel has two different objectives, so we evaluate them separately:

- **Slot 1 (repurchase):** precision on the single top repurchase prediction.
- **Slots 2-5 (discovery):** relevance + ranking quality + diversity.

A combined macro view is then reported for quick model comparison.

## 2) Temporal Evaluation Protocol

We use a **time-based split** to avoid leakage and mimic real inference.

- **Train window:**

$$
\text{date} < \text{2025-02-01}
$$

- **Eval window:**

$$
\text{2025-02-01} \le \text{date} \le \text{2025-03-01}
$$

Why temporal split instead of random split:

- recommender decisions are future-facing,
- random split can leak future behavior into training,
- temporal split better approximates production behavior.

In code, this is implemented in $src/eval.py$ ($split_train_eval$).

## 3) Slot 1 Metrics (Repurchase)

### 3.1 `slot1_hit@1`

Definition:

- Let $p1$ be the predicted Slot-1 item.
- Let $B_eval$ be items bought in the eval window.

$$
slot1\_hit@1 =
\begin{cases}
1 & \text{if } p_1 \in B_{eval} \\
0 & \text{otherwise}
\end{cases}
$$

Interpretation:

- Directly measures whether the single repurchase choice was correct.
- Good for precision-oriented first-slot behavior.

### 3.2 `slot1_future_buy_count`

Definition:

- Number of unique buy items in eval window.

Purpose:

- Context metric to understand user activity level during evaluation.
- Helps interpret hit@1 variability across users.

## 4) Slots 2-5 Metrics (Discovery)

Let predicted discovery list be:

$$
P = [p_2, p_3, p_4, p_5]
$$

So in $recall@4$, **P means the four recommended discovery items**.

Let eval positives be:

- $V_{eval}$: viewed items in eval window
- $B_{eval}$: bought items in eval window

$$
R_{eval} = V_{eval} \cup B_{eval}
$$

### 4.1 `hit@4`

Definition:

$$
Hit@4 =
\begin{cases}
1 & \text{if } P \cap R_{eval} \neq \emptyset \\
0 & \text{otherwise}
\end{cases}
$$

Interpretation:

- Measures whether we surfaced at least one relevant discovery item.

### 4.2 `recall@4`

Definition:

$$
Recall@4 = \frac{|P \cap R_{eval}|}{\max(1, |R_{eval}|)}
$$

Interpretation:

- Coverage of relevant eval items captured by the top-4 list.

### 4.3 `ndcg@4`

We use graded relevance:

- buy gain = $3.0$
- view gain = $1.0$
- non-relevant gain = $0.0$

DCG (Discounted Cumulative Gain):

$$
DCG@4 = \sum_{r=1}^{4} \frac{gain(p_r)}{\log_2(r+1)}
$$

where:

$$
gain(p_r)=
\begin{cases}
3 & \text{if } p_r \in B_{eval} \\
1 & \text{if } p_r \in V_{eval} \\
0 & \text{otherwise}
\end{cases}
$$

NDCG (Normalized Discounted Cumulative Gain):

$$
NDCG@4 = \frac{DCG@4}{IDCG@4}
$$

where $IDCG@4$ is DCG of an ideal top-4 ordering for eval positives.

How to compute $IDCG@4$ in practice:

1. Collect eval-positive items for the user in the eval window.
2. Convert each item to gain using the same relevance mapping:

$$
gain =
\begin{cases}
3 & \text{buy} \\
1 & \text{view} \\
0 & \text{otherwise}
\end{cases}
$$

3. Sort gains in descending order (all buys first, then views).
4. Take the best 4 gains and place them at ranks 1..4.
5. Compute DCG on that ideal list; this value is $IDCG@4$.

Example:

- If eval positives produce gains $[3, 3, 1, 1, 1]$, ideal top-4 gains are $[3, 3, 1, 1]$.

$$
IDCG@4 = \frac{3}{\log_2(2)} + \frac{3}{\log_2(3)} + \frac{1}{\log_2(4)} + \frac{1}{\log_2(5)}
$$

Edge case:

- If there are no eval positives, then $IDCG@4 = 0$; in that case we define $NDCG@4 = 0$.

Interpretation:

- Rewards both relevance and rank position.
- Gives stronger credit to buys than views.

Example:

- Predicted list has gains $[1, 3, 0, 1]$ at ranks 1..4.

$$
DCG@4 = \frac{1}{\log_2(2)} + \frac{3}{\log_2(3)} + \frac{0}{\log_2(4)} + \frac{1}{\log_2(5)}
$$

If $IDCG@4 = 4.5$, then:

$$
NDCG@4 = \frac{DCG@4}{4.5}
$$

### 4.4 `ild@4` (Intra-List Diversity)

Pairwise item similarity is computed as:

$$
sim(i,j)=0.7\cdot Jaccard(title_i,title_j) + 0.3\cdot 1[category_i=category_j]
$$

Where **Jaccard** measures overlap between two sets. If we treat each title as the set of its (normalized) tokens/words, then:

$$
Jaccard(A,B)=\frac{|A \cap B|}{|A \cup B|}
$$

It ranges from **0** (no shared tokens) to **1** (identical token sets). The indicator term $1[category_i=category_j]$ is **1** when categories match and **0** otherwise.

Then diversity is:

$$
ILD@4 = mean_{i<j}(1 - sim(i,j))
$$

Interpretation:

- Higher means more diverse carousel content.
- Prevents near-duplicate recommendation lists.

### 4.5 `future_relevant_count`

Definition:

- Number of unique relevant eval items:

$$
|R_{eval}|
$$

Purpose:

- Context metric for user-level metric stability.

## 5) Aggregation Method

Metrics are reported:

1. **Per-user** (fine-grained diagnostics)
2. **Macro average** (simple model-comparison summary)

Macro average = arithmetic mean across users for each numeric metric.

For any metric $m$:

$$
\text{Macro}(m) = \frac{1}{|U|}\sum_{u \in U} m_u
$$

Implemented in $src/eval.py$ ($aggregate_metrics$).

## 6) Why These Metrics Were Chosen

- `slot1_hit@1` aligns with strict first-slot precision objective.
- `hit@4` + `recall@4` capture discovery usefulness and coverage.
- `ndcg@4` adds ranking sensitivity and stronger reward for buys.
- `ild@4` ensures diversity, critical for carousel UX.

Together they evaluate: **accuracy, ranking quality, and variety**.

## 7) Leakage and Validity Checks

To keep evaluation valid:

- only train-window events are used for feature construction,
- predictions are generated at cutoff time,
- eval interactions are used only for scoring metrics,
- time split is fixed and reproducible.

## 8) Limitations and Interpretation Notes

- Small number of users means high variance in macro metrics.
- Offline relevance uses observed events, not true latent preference.
- `hit@4` can look optimistic for highly active users.
- Diversity metric depends on title/category metadata quality.


## 9) Optional Extensions

If needed, you can extend this evaluation with:

- category-calibrated recall,
- novelty metric (inverse item popularity),
- catalog coverage and personalization spread,
- rolling time windows (multiple cutoffs) for robustness.
