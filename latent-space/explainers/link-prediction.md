# Link Prediction — Predicting Missing Graph Edges

Link prediction asks: given a graph with some edges, which missing edges are most likely to exist? In a knowledge graph, that means: which concept relationships are we missing?

---

## The setup

The standard approach splits the known edges into train and test sets. We hold out 20% of edges — the model never sees them during training. After training, we ask it to rank all possible missing edges by likelihood. A good model puts the held-out edges near the top of that ranking.

---

## Encoder-decoder architecture

Link prediction with GCNs uses a two-part model:

**Encoder (GCN)** — the same message-passing network from node embeddings. Each node learns a vector `z` that summarises its neighbourhood.

**Decoder (inner product)** — to predict whether an edge should exist between nodes `u` and `v`, compute the dot product of their embeddings: `ŷ_uv = σ(z_u · z_v)`. High dot product means the model predicts an edge; low means no edge.

The model is trained by maximising the probability of observed edges and minimising it for sampled non-edges (negative sampling).

---

## Why this works for knowledge graphs

In a well-structured knowledge graph, related concepts have overlapping neighbourhoods. If `transformers` and `attention` are both connected to `llm`, `sequence-modelling`, and `embeddings`, their embeddings will be similar — and the decoder will predict an edge between them even if one wasn't in the training set.

This makes link prediction a natural tool for surfacing missing prerequisites: relationships that exist conceptually but weren't explicitly written in the frontmatter.

---

## What we did with the corpus graph

We held out 20% of `requires` and `relates` edges from our 52-node corpus as a test set. After training, the top predicted missing edges were inspected manually. Several made genuine semantic sense — concepts that are logically related but whose connection wasn't yet written. This surfaced one real gap: `link-prediction` as a concept was missing from the corpus entirely.

---

## Evaluation

Standard metrics for link prediction:

- **AUC-ROC** — area under the receiver operating characteristic curve. Random = 0.5, perfect = 1.0.
- **Average precision** — precision at different recall thresholds, averaged. Penalises models that rank real edges low.
- **Hits@K** — fraction of held-out edges that appear in the top K predictions.

For a small graph like ours (~100 edges), AUC above 0.85 on the test split indicates the embeddings have captured meaningful structure.
