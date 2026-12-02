---
id: transformers
title: Transformers
date: 2024-01
tags: [architecture, nlp, attention, foundations]
requires: [neural-networks, embeddings, attention]
status: learning
summary: The architecture behind LLMs — processes sequences in parallel using attention.
---

# Transformers

The transformer architecture (Vaswani et al., 2017) replaced recurrent networks by processing entire sequences in parallel using self-attention.

## Key ideas

- **Self-attention**: every token attends to every other token — captures long-range dependencies
- **Multi-head attention**: multiple attention patterns in parallel, each learning different relationships
- **Positional encoding**: since there's no recurrence, position info is added to embeddings
- **Encoder-decoder**: original design; modern LLMs often use decoder-only
- **Scaling laws**: performance improves predictably with more data, compute, and parameters

## Why it matters

GPT, Claude, BERT, T5 — all transformers. Understanding this architecture is key to understanding modern AI.
