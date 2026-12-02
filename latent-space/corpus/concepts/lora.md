---
id: lora
title: LoRA (Low-Rank Adaptation)
date: 2021-06
tags: [technique, training, foundations, music]
requires: [llm, transfer-learning]
status: gap
summary: Fine-tuning large models by injecting trainable low-rank matrices, without touching the original weights.
---

# LoRA (Low-Rank Adaptation)

LoRA fine-tunes a pretrained model by injecting small trainable matrices alongside the frozen original weights. Instead of updating billions of parameters, you train a tiny fraction — typically less than 1% — and get domain-specific behaviour at a fraction of the cost.

## Key ideas

- **Frozen base weights**: the original model weights W are locked — no gradients flow through them during fine-tuning
- **Low-rank decomposition**: each adapted layer gains two small matrices A and B where the update ΔW = BA; if W is d×d, A is d×r and B is r×d where r ≪ d
- **Rank r**: the key hyperparameter — lower rank = fewer parameters but less expressive adaptation; typical values are 4–64
- **Merge at inference**: A and B can be multiplied into the original weights before deployment, so inference cost is identical to the base model
- **Parameter efficiency**: adapting a 7B model might train only 4–8M parameters instead of 7 billion

## Why it matters

LoRA made fine-tuning accessible. Before it, adapting a large language model required massive GPU memory and weeks of training. With LoRA, a single consumer GPU can fine-tune a 7B model overnight. In the chant project, LoRA adapts a base model for a specific musical style without retraining from scratch. The technique also enables easy switching between adaptations — different LoRA weights can be hot-swapped on the same base model, which is how many multi-task serving systems work.
