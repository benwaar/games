---
id: attention
title: Attention Mechanism
date: 2024-01
tags: [fundamentals, architecture, foundations]
requires: [neural-networks, embeddings]
status: learning
summary: How models learn to focus on the relevant parts of their input.
---

# Attention Mechanism

Attention lets a model dynamically weight which parts of the input matter most for each part of the output. Instead of compressing everything into a fixed-size vector, it looks back at the full input.

## Key ideas

- **Query, Key, Value**: the three projections — Q asks "what am I looking for?", K says "what do I contain?", V says "here's my content"
- **Scaled dot-product**: attention score = softmax(QK^T / sqrt(d_k)) * V
- **Self-attention**: input attends to itself — every position sees every other position
- **Cross-attention**: one sequence attends to another (e.g. decoder attending to encoder)

## Why it matters

Attention is the core mechanism that makes transformers work. It's also showing up in vision (ViT), graphs (GAT), and multimodal models.
