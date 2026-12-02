---
id: embeddings
title: Embeddings
date: 2024-01
tags: [fundamentals, representation, foundations, games, music]
requires: [neural-networks]
status: solid
summary: Turning things (words, images, concepts) into vectors that capture meaning.
---

# Embeddings

An embedding is a learned vector representation of something — a word, an image, a user, a product. The key insight: similar things end up close together in the vector space.

## Key ideas

- **Dimensionality reduction**: compress high-dimensional data into dense vectors
- **Semantic similarity**: cosine distance between vectors reflects meaning
- **Transfer learning**: pre-trained embeddings (Word2Vec, BERT) carry knowledge to new tasks
- **Embedding space**: the geometric space where vectors live — this IS the latent space

## Why it matters

Embeddings are how neural networks understand non-numeric data. Every LLM starts by embedding tokens. Every recommendation system embeds users and items.
