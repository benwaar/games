---
id: scaling-laws
title: Scaling Laws
date: 2020-01
tags: [research, training, foundations]
requires: [llm, neural-networks]
status: gap
summary: Loss scales predictably as a power law with model size, data, and compute.
---

# Scaling Laws

Scaling laws describe how model performance improves as you increase scale. The finding: loss follows a smooth power-law relationship with the number of parameters, the amount of training data, and the compute budget — largely independent of architecture details.

## Key ideas

- **Kaplan et al (2020)**: OpenAI paper establishing power-law scaling for language models; found parameters mattered more than data for a fixed compute budget
- **Chinchilla (2022)**: DeepMind revised the finding — for a given compute budget, the optimal strategy is to scale data and model together; GPT-3 was significantly undertrained relative to its size
- **Chinchilla-optimal**: roughly 20 tokens of training data per parameter for compute-optimal training
- **Loss as the metric**: scaling laws track cross-entropy loss on held-out text — a continuous, smooth signal compared to benchmark scores
- **Emergent abilities**: capabilities that appear suddenly at certain scales rather than improving gradually — controversial, may be artefacts of discontinuous evaluation metrics
- **Compute budget**: measured in FLOPs; a single number that determines the trade-off between model size and training tokens

## Why it matters

Scaling laws turned LLM development into an engineering problem: given a compute budget, there's a calculable optimal allocation between parameters and tokens. This drove the transition from "train the biggest model" to "train the right-sized model on enough data."

They also imply that progress is predictable — if loss scales smoothly with compute, you can forecast model quality before training. This shapes research priorities and investment decisions across the entire field.
