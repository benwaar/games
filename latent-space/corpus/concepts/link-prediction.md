---
id: link-prediction
title: Link Prediction
date: 2024-01
tags: [technique, graphs, foundations]
requires: [gnn, neural-networks]
status: gap
summary: Predicting which edges are missing from a graph — a core task in knowledge graph completion and graph learning.
---

# Link Prediction

Link prediction asks whether an edge should exist between two nodes that are currently unconnected. In a knowledge graph, it surfaces missing relationships. In a social network, it predicts who might follow whom. In a corpus of concepts, it finds prerequisites that weren't written down.

## Key ideas

- **Encoder-decoder architecture**: a GCN encoder maps each node to an embedding vector; a decoder (usually an inner product or MLP) scores candidate node pairs and predicts edge probability
- **Training with negative sampling**: the model is trained on known edges (positives) and randomly sampled non-edges (negatives); it learns to score positives higher than negatives
- **Edge splitting**: the standard setup holds out 10–20% of known edges as a test set — the model trains without seeing them and must rank them above random node pairs
- **Structural features**: even without node content, graph structure alone carries signal — common neighbours, Jaccard similarity of neighbourhoods, Adamic-Adar index are classic baselines
- **GCN-based link prediction**: by learning embeddings that place similar neighbourhoods close together, GCN encoders can generalise beyond structural overlap to find semantically similar nodes

## Why it matters for knowledge graphs

A manually authored knowledge graph has gaps — relationships that exist conceptually but weren't written. Link prediction is a principled way to surface them: train on the existing edges, then inspect the top-scoring predicted edges for real but missing connections.

This is what we did in Latent Space: after training on `requires` and `relates` edges in the corpus, we inspected the top predictions and found several that made genuine semantic sense.

## Evaluation metrics

- **AUC-ROC**: area under the ROC curve — 0.5 is random, 1.0 is perfect
- **Average precision**: precision at multiple recall levels, averaged — better than AUC for sparse graphs
- **Hits@K**: fraction of test edges appearing in the top K predictions
