---
id: mixture-of-experts
title: Mixture of Experts Goes Mainstream
date: 2024-01
tags: [architecture, scaling, foundations]
relates: [transformers, llm]
summary: MoE architectures (Mixtral, etc.) show you can scale models without scaling compute linearly.
---

# Mixture of Experts Goes Mainstream (2024)

Mixtral 8x7B and other MoE models demonstrate that routing tokens to specialised sub-networks ("experts") gives near-large-model quality at a fraction of the inference cost.

## Impact

- Decouples model capacity from compute cost
- Each token only activates a subset of parameters
- Opens door to much larger models on consumer hardware
