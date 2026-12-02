---
id: gnn
title: Graph Neural Networks
date: 2024-06
tags: [architecture, graphs, foundations]
requires: [neural-networks, embeddings]
relates: [transformers]
status: gap
summary: Neural networks that operate on graph-structured data — nodes, edges, and their features.
---

# Graph Neural Networks

GNNs extend neural networks to graph-structured data. Instead of a grid (images) or sequence (text), the input is a graph with arbitrary connectivity.

## Key ideas

- **Message passing**: nodes send messages to neighbours, then aggregate them to update their own state
- **Graph convolution**: analogous to image convolution but over variable-sized neighbourhoods
- **Permutation invariance**: output doesn't depend on node ordering
- **Pooling**: aggregate node-level representations into a graph-level one
- **Key variants**: GCN, GraphSAGE, GAT (graph attention), GIN

## Why it matters

Real-world data is often graphs — social networks, molecules, knowledge bases, code ASTs. GNNs are the natural architecture for these.

## Knowledge gaps to fill

- How does message passing actually work step by step?
- When do GNNs outperform simpler approaches (just flatten the adjacency matrix)?
- What are the limitations (over-squashing, over-smoothing)?
