---
id: loss-functions
title: Loss Functions
date: 1986-01
tags: [training, foundations, games, music]
requires: [neural-networks]
status: gap
summary: The mathematical objective a model minimises during training — the measure of how wrong its predictions are.
---

# Loss Functions

A loss function turns the gap between a model's prediction and the correct answer into a single scalar number. Training is just minimising that number via gradient descent. The choice of loss determines what the model optimises for — and picking the wrong one produces a model that's technically converging but doing the wrong thing.

## Key ideas

- **Mean squared error (MSE)**: squares the prediction error — penalises large mistakes heavily; standard for regression tasks and value prediction in RL
- **Cross-entropy**: measures divergence between predicted probability distribution and the true label; standard for classification; pushes the model to be confident and correct
- **Binary cross-entropy**: cross-entropy for two-class problems — used when the output is a single sigmoid probability
- **Contrastive loss**: pulls similar examples together and pushes dissimilar ones apart in embedding space; used in metric learning and self-supervised pretraining
- **KL divergence**: measures how much one distribution differs from another — used in distillation (student vs teacher), VAEs, and RLHF
- **Gradient signal quality**: a good loss provides dense, informative gradients — sparse rewards in RL and class imbalance in classification both create gradient starvation problems

## Why it matters

The loss is the entire learning signal. In RL (lipu), the temporal difference error is effectively a loss measuring how wrong the value estimate was. In audio classification (signal-hunt), cross-entropy drives chord prediction. In distillation, KL divergence between teacher and student distributions is the core objective. Understanding loss functions is understanding why models learn what they learn — and why they sometimes learn the wrong thing.
