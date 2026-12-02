---
id: llm
title: Large Language Models
date: 2024-01
tags: [architecture, nlp, generative, foundations]
requires: [transformers, attention, embeddings]
relates: [self-supervised-learning, transfer-learning]
status: learning
summary: Transformer models trained on massive text corpora that can generate, reason, and use tools.
---

# Large Language Models

LLMs are transformer-based models trained to predict the next token in a sequence. At scale, they develop emergent capabilities — reasoning, in-context learning, instruction following.

## Key ideas

- **Pre-training**: learn language structure from massive unlabelled text
- **Fine-tuning / RLHF**: align with human preferences after pre-training
- **In-context learning**: learn from examples in the prompt without weight updates
- **Chain of thought**: reasoning improves when the model "thinks out loud"
- **Tool use**: models can call functions, search the web, write code
- **Scaling**: bigger models + more data = qualitatively new capabilities

## Why it matters

This is the technology behind Claude, GPT, and the current AI wave. Understanding how they work (and don't work) is essential context.
