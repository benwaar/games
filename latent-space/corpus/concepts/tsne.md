---
id: tsne
title: t-SNE
date: 2008-01
tags: [technique, foundations, music]
requires: [embeddings]
status: gap
summary: Dimensionality reduction for visualisation — maps high-dimensional embeddings to 2D while preserving local neighbourhood structure.
---

# t-SNE

t-SNE (van der Maaten & Hinton, 2008) answers the question: given a set of high-dimensional vectors (embeddings, activations, latent codes), what do they actually look like? It maps them to 2D or 3D in a way that keeps similar points close together — revealing clusters, outliers, and structure that raw coordinates hide.

## Key ideas

- **Pairwise similarities in high-D** — for each pair of points, compute a similarity based on a Gaussian centred on each point; normalise to get a probability distribution over neighbours
- **Student-t in low-D** — use a heavier-tailed t-distribution for the low-dimensional similarities; this prevents crowding (the tendency to collapse all medium-distance points to the centre)
- **Minimise KL divergence** — optimise the 2D positions to minimise the KL divergence between the high-D and low-D similarity distributions; gradient descent with momentum
- **Perplexity parameter** — controls the effective neighbourhood size (typically 5–50); low perplexity preserves very local structure, high perplexity reveals more global patterns
- **Limitations** — distances between clusters are not meaningful; different runs with different random seeds can look different; global structure is not preserved — only local
- **Used throughout** — GNN experiment node embeddings, prism latent space visualisation, cluster inspection after graph community detection

## Why it matters

t-SNE is the standard "show me what my embeddings look like" tool. It has largely replaced PCA for visualisation because it reveals nonlinear structure. UMAP is now faster and better for large datasets, but t-SNE remains the reference.
