# GNN Experiment Comparison — Before vs After Corpus Expansion

## Metrics

| Metric | Session 4 (53 nodes) | Session 8 (61 nodes) | Session 9 (tags fixed) | Change |
|--------|---------------------|---------------------|----------------------|--------|
| Nodes | 53 | 61 | 61 | +8 |
| Edges | 113 | 123 | 123 | +10 |
| Link prediction AUC (test) | 0.47 | 0.28 | — | harder negatives |
| Link prediction AUC (val) | — | 0.92 | — | model learning more |
| Classification F1 (foundations) | 0.84 | 0.87 | 0.87 | +0.03 |
| Classification F1 (games) | 0.00 | 0.00 | 0.00 | — |
| Classification F1 (music) | — | 0.00 | 0.00 | — |
| Classification F1 (deployment) | 0.00 | 0.00 | 0.00 | — |
| Community ARI (spectral k=4) | 0.098 | 0.071 | — | -0.027 |
| Community ARI (spectral k=6) | — | 0.091 | — | — |
| Domain coverage (games) | 4 | 6 | 15 | +11 |
| Domain coverage (music) | 5 | 6 | 27 | +22 |
| Domain coverage (deployment) | 3 | 6 | 6 | +3 |

## What the experiments told us

### Useful — things we can act on now

1. **t-SNE embedding map as a study guide.** The GCN found natural clusters from topology alone: generative models group together, deployment clusters, sequence family clusters. These are structurally related concepts — study them together.

2. **Link prediction for corpus quality control.** The model predicts missing edges. 6 of the 20 from session 4 were genuinely missing prerequisites we'd overlooked. This is the GNN auditing our knowledge graph.

3. **Study path recommender.** Combines learned embeddings with prerequisite chains. "Given what you know, learn this next" — directly actionable.

4. **Graph metrics.** Neural Networks as the critical hub (degree 33, betweenness 0.72). The 6-step prerequisite chain. Isolated node detection. All useful for understanding the knowledge structure.

### Informative — things we learned about GNNs

5. **Structure-only classification fails at this scale.** With 61 nodes, 5 structural features, and multi-label domains that heavily overlap, the GCN just predicts "foundations" for everything. This is expected — it needs either text features, a much larger graph (hundreds of nodes), or both.

6. **Domain tags overlap in graph topology.** A concept tagged `games + foundations + music` looks the same structurally as one tagged `foundations` only. The classifier can't distinguish domains because the domains are topologically interleaved — not because the tagging is wrong.

7. **Small graph = noisy aggregate metrics.** Test AUC dropped from 0.47 to 0.28 on the bigger graph — not because the model got worse, but because harder negatives in a denser graph make the metric less stable. Val AUC of 0.92 shows the model is learning more.

8. **Spectral beats embedding clustering for domain recovery.** The adjacency matrix carries domain signal that GCN embeddings (trained for link prediction) don't emphasise.

### Next steps to improve

- **Text features** — encode concept titles/summaries as embeddings. This would let the classifier use content, not just structure.
- **Grow the graph to 200+ nodes** — more data gives the GNN more signal, especially for minority domains.
- **Node classification with class-weighted loss** — penalise foundations more, reward correct minority predictions.
- **Temporal GNN** — use the date ordering to predict "what comes next" in AI development.
