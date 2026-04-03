# MeLi Challenge Recommender (Slots 1-5)

This repository contains a reproducible Python pipeline to build a personalized 5-item carousel per user:

- **Slot 1:** repurchase propensity using a hierarchical cycle model (user-item -> user-category -> global-category -> global fallback).
- **Slots 2-5:** discovery recommendations using retrieval + weighted scoring + MMR diversification.
- **Offline evaluation:** temporal split with metrics for slot 1 and slots 2-5.

## One-Page Modeling Summary

We use an asymmetric two-part recommender because slot goals are different:

- **Slot 1 (repurchase precision):** hierarchical repurchase propensity with fallback chain  
  `user-item -> user-category -> global-category -> global prior`.
- **Slots 2-5 (discovery relevance + variety):** candidate retrieval, weighted scoring, and MMR reranking.

Why this is the final choice for this dataset:

- Works with sparse data and very low cross-user overlap.
- Uses only available signals (`buy`/`view` events + catalog metadata).
- Produces deterministic, explainable scores and is easy to evaluate offline.

Detailed rationale and option-by-option review:

- `modeling_design.md` (final modeling review and decision)
- `agent.md` (modeling rationale notes)
- `metrics_and_evals.md` (evaluation framework and metrics)

## Project Structure

- `run.py` - CLI entrypoint.
- `configs/default.yaml` - default configuration.
- `src/io_utils.py` - data loading and catalog feature preparation.
- `src/slot1.py` - slot-1 modeling logic.
- `src/discovery.py` - slots 2-5 retrieval/scoring/reranking.
- `src/eval.py` - split and metrics.
- `src/pipeline.py` - end-to-end orchestration.
- `tests/` - unit and integration tests.
- `artifacts/` - generated outputs.

## Requirements

Python 3.9+.

Install dependencies:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Run the Pipeline

```bash
. .venv/bin/activate
python run.py --config configs/default.yaml
```

Outputs:

- `artifacts/recommendations.json`
- `artifacts/metrics.json`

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
  }
}
```

## Default Modeling Choices

- **Temporal split:** train `< 2025-02-01`, evaluate `2025-02-01` to `2025-03-01`.
- **Slot 1 threshold:** min `days_since_last_buy >= 3`, select if `p >= 0.55`, else fallback due+freq.
- **Slots 2-5 score:**
  - `S = 0.40B + 0.25C + 0.15P + 0.15Q + 0.05F`
- **Diversification:** MMR `lambda=0.75`, max 2 items per category, near-duplicate title filter.

## Notes

- Event types used: `buy` and `view`.
- Catalog format expected: NDJSON (`MLA_150K_2025.json`).
- User activity format expected: JSON array (`user*_activity.json`).
