---
id: training-loop
title: Training Loop
date: 2024-01
tags: [fundamentals, technique, foundations, games, music]
requires: [neural-networks, loss-functions]
status: gap
summary: The core cycle of forward pass, loss computation, backprop, and weight update that trains every neural network.
---

# Training Loop

The training loop is the heartbeat of supervised learning. Each iteration, the model sees a batch of data, makes predictions, computes how wrong it was, and nudges its weights to do better next time.

## Key ideas

- **Forward pass**: input flows through the network layers to produce a prediction
- **Loss computation**: a loss function scores how far the prediction is from the ground truth
- **Backward pass (backprop)**: gradients flow backwards through the network — each weight learns how much it contributed to the error
- **Optimiser step**: weights are updated using the gradient (e.g. `w -= lr * grad`); common optimisers are SGD, Adam
- **Epoch**: one full pass over the training dataset; a run typically uses many epochs
- **Batch size**: number of samples per update; smaller batches give noisier but more frequent updates
- **Learning rate**: the step size — too high and weights overshoot, too low and training stalls

## Why it matters

Every neural network, from a tiny game AI to a large language model, is trained by this loop. Understanding it means you can diagnose training failures — loss not decreasing, loss exploding, overfitting — and tune them. Tools like PyTorch make the loop explicit (`zero_grad → forward → loss.backward → step`), which keeps it visible and teachable. Projects in this corpus that build a training loop: akesi (game AI classifier), signal-hunt (chord detector), lipu (RL policy).
