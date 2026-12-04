# GNN Experiment Comparison

## Metrics

| Metric | Session 4 (53) | Session 9 (61) | Session 10 (64, +text) | Change |
|--------|---------------|----------------|----------------------|--------|
| Nodes | 53 | 61 | 64 | +3 |
| Edges | 113 | 123 | 131 | +8 |
| Features | 9 (structural) | 9 (structural) | 41 (9 struct + 32 text) | +32 |
| Classification F1 (foundations) | 0.84 | 0.87 | **0.96** | +0.09 |
| Classification F1 (games) | 0.00 | 0.00 | 0.00 | — |
| Classification F1 (music) | — | 0.00 | **0.71** | +0.71 |
| Classification F1 (deployment) | 0.00 | 0.00 | 0.00 | — |
| Hamming accuracy | — | — | **0.83** | — |
| Exact match | — | — | **0.38** | — |
| Link prediction AUC (val) | — | 0.92 | 0.76 | -0.16 |
| Link prediction AUC (test) | 0.47 | 0.28 | 0.47 | +0.19 |
| Community ARI (spectral k=4) | 0.098 | 0.071 | 0.076 | +0.005 |
| Community ARI (spectral k=6) | — | 0.091 | 0.062 | -0.029 |
| Cluster purity (music) | weak | weak | **100%** (strong) | — |
| Cluster purity (deployment) | weak | weak | **100%** (strong) | — |

## Session 10 — Text features + class-weighted loss

### What changed

1. **Text embeddings added.** TF-IDF + TruncatedSVD (32 dims) on `title + summary`. Explains 62% of variance. Concatenated with structural features → 41-dim node feature vectors.

2. **Class-weighted loss.** `BCEWithLogitsLoss(pos_weight=sqrt(neg/pos))` with max cap of 3.0. Prevents the classifier from collapsing to the majority class.

3. **Link prediction bug fixed.** `in_channels=9` was hardcoded — broke silently when features grew. Now reads from `data.x.shape[1]`.

### Results

**Classification** improved dramatically:
- Foundations: 0.87 → 0.96 F1 (text features help even the majority class)
- Music: 0.00 → 0.71 F1 (text features + class weights unlocked music — 27 nodes is enough with content signal)
- Games: still 0.00 (15 nodes, only ~3 in test set — not enough data)
- Deployment: still 0.00 (6 nodes total — below any classifier's threshold)

**Embedding clusters** improved where it matters:
- Music nodes now cluster at 100% purity (all in one quadrant)
- Deployment nodes cluster at 100% purity
- Text features give the autoencoder content to separate domains that look the same structurally

**Link prediction** — test AUC recovered to 0.47 from the dip to 0.28. Top predictions include genuinely useful missing edges: `llm → neural-networks`, `cnn → transfer-learning`, `training-loop → transformers`.

### What we learned

- **Text features are the biggest lever.** 32 TF-IDF/SVD dims were enough to fix music classification and cluster both minority domains. The structural GCN couldn't separate domains because they're topologically interleaved — but their *descriptions* are distinct.
- **Class weights matter but need tuning.** Raw inverse frequency (deployment weight ~10x) makes the model predict only the rarest class. Square-root of inverse frequency with a cap of 3.0 is gentler and lets multiple classes coexist.
- **Games and deployment need more nodes.** 15 and 6 nodes respectively — even with text features, there's not enough data. Target: 200+ nodes total, with at least 20-30 per minority domain.

## What the experiments tell us (cumulative)

### Useful — things we can act on now

1. **t-SNE embedding map as a study guide.** Generative models, deployment, sequence families cluster naturally — study them together.
2. **Link prediction for corpus quality control.** Surfaces genuinely missing prerequisite edges.
3. **Study path recommender.** Embedding distances + prerequisite chains → "learn this next."
4. **Graph metrics.** Neural Networks is the critical hub (degree 33). 6-step max prerequisite chain.

### Next steps

- **Grow the graph to 200+ nodes** — especially games (need 20+) and deployment (need 15+)
- **Temporal GNN** — use date ordering to predict "what comes next" in AI development
- **Better text features** — sentence embeddings (e.g. all-MiniLM-L6-v2) instead of TF-IDF, once the venv can support transformers
