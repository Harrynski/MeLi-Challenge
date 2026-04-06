# Local Embedding Evidence Pack (Interview Notes)

This file summarizes real semantic-similarity behavior from the current local embedding pipeline:

- Provider: `tfidf_svd`
- Artifact: `artifacts/item_embeddings.npy` + `artifacts/item_embedding_index.json`
- Dimension: `128`
- Source text: title + category/condition/listing/shipping/seller/status/tags

The goal is to defend why this bag-of-words style baseline is useful, while also showing where it fails and why an API embedding provider could be the next step.

## 1) Strong Behavior (Good Matches)

These are nearest-neighbor (`topk`) examples with high cosine similarity and clear semantic relevance.

| Seed Item | Top Neighbor | Cosine | Notes |
|---|---|---:|---|
| Royal Canin Indoor X1.5kg | Alimento Royal Canin Indoor 7+ X 1,5kg | 0.9679 | Same brand + product family |
| Lata Yerba Mate Playadito Tradicional 500g X 1 | Same title variants (different sellers) | 1.0000 | Exact lexical duplicates grouped perfectly |
| Natura Aceite De Girasol 3 L | Aceite De Girasol Lira X 1,5 Lt | 0.9968 | Very close pantry/oil alternatives |
| Te Verde, Negro, Hibiscus X 500gr | Te Verde, Negro, Hibiscus X 1kg Blend | 0.9992 | Same blend, size variation |
| Arroz Basmati San Giorgio 500gr | Arroz Basmati / Arroz de Paella variants | 0.9958 | Strong category-level neighborhood |
| Zootec Arena Aglutinante Lavanda X15kg | Zootec Arena Aglutinante X15kg | 0.9998 | Same product line, high precision |

### Why this defends the baseline

- Very fast and cheap to compute.
- Reproducible and deterministic.
- High quality when titles are informative and consistent.
- Good enough to improve candidate recall in many catalog areas.

## 2) Weak Behavior (Failure Cases)

These are high-similarity neighbors that are semantically wrong. This is exactly the evidence we can use to justify trying API embeddings later.

| Seed Item | Wrong Top Neighbor | Cosine | Issue Pattern |
|---|---|---:|---|
| Tarjeta Steam Wallet 5 USD | Bully/Pitbull muscle supplement | 0.9994 | Shared generic tokens, no semantic grounding |
| Tarjeta Playstation 10 USD | Salamandra a lena | 0.9990 | Gift-card text overlaps with unrelated short titles |
| Cereal Granix Fibra Total | Inflador compresor 3 en 1 | 0.9958 | Token-shape collision (`x`, numbers, short descriptors) |
| Cafe Molido Morenita 250g | Hamaca Balancin Montessori | 0.9946 | Noisy lexical projection after SVD |
| Papel Higienico 2 capas 6 rollos | Alfombras de papel lavadero autos | 0.9792 | Overweighting of shared word `papel` |
| Leche Descremada Larga Vida X 1 L X 12 | Non-food technical items in top neighbors | ~0.92 | Packaging-heavy phrasing drives spurious similarity |

### Root causes of bad behavior

- Lexical dominance: words like `pack`, `x`, numbers, and units can dominate meaning.
- Weak disambiguation for short titles.
- Sparse titles with little brand/context.
- SVD compression can mix unrelated subspaces.

## 3) User-Profile Retrieval Behavior

We also tested user-vector retrieval from train-only history.

### Good profile example

`user3` top semantic recommendations are coherent office-paper items:

- Resma Chamex A4 80gr (0.9430)
- Resma Chamex A4 75gr (0.9398)
- Resma Boreal A4 80gr (0.9354)

### Mixed profile example

`user1` includes one relevant coffee-like neighbor, but also unrelated items in top slots:

- Cafe Torrado Extra Forte 500g (0.8176) [good]
- 1 Bolsa 500grs Flores Perla 4 Petalos 2cm. 430 Flores (0.8182) [noisy]
- Bulbo Presion De Aceite Isuzu Trooper, Pick Up (0.8145) [noisy]
- Pocky Galletita Stick Palitos Importados De Corea Del Sur (0.8130) [noisy]

Interpretation: user-level vectors work well for concentrated interests, but degrade when history is broad and title quality is inconsistent.

## 4) Interview Talking Points

### Why keep bag-of-words embeddings as baseline

- Simple, auditable, deterministic baseline.
- Strong on obvious lexical neighborhoods.
- Useful for quick iteration and ablation.

### Why evaluate API embeddings next

- Better semantic disambiguation for noisy/short titles.
- More robust representation beyond token overlap.
- Potentially better user-profile retrieval consistency.

### Practical recommendation

1. Keep `tfidf_svd` as baseline and regression guardrail.
2. Run the same retrieval evaluation with API embeddings.
3. Compare `candidate_recall`, relevant-in-candidates, and best relevant rank.
4. Adopt API provider only if quality gain justifies cost/latency.

## 5) Current API Experiment Findings

We now have a working Gemini AI Studio path in the repo using the OpenAI-compatible embeddings endpoint, plus resumable batch checkpointing so partial progress survives quota interruptions.

### What worked

- The provider integration itself is valid.
- A small deterministic smoke test completed with:
  - provider: `gemini-embedding-001`
  - scoped items embedded: `1000`
  - API batch count: `10`
- This confirmed that external embedding artifacts can be built, cached, and reused locally.

### What failed

- The first small-scope Gemini run was too aggressively capped and produced:
  - `hit@4 = 0.0`
  - `recall@4 = 0.0`
  - `ndcg@4 = 0.0`
  - `candidate_recall = 0.0`
- Interpretation: the problem was not "Gemini semantically understands nothing"; the problem was that the `1000`-item cap excluded too much of the discovery universe.

### Practical lesson

- `tfidf_svd` remains the only complete, stable quality baseline so far.
- Gemini free tier is usable for smoke tests and resumable builds.
- A fair Gemini-vs-TF-IDF comparison still requires a larger scoped item budget that preserves candidate recall.
