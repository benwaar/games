---
id: batch-processing
title: Batch Processing
date: 2024-01
tags: [fundamentals, technique, foundations, games, music]
requires: [training-loop, neural-networks]
status: gap
summary: Processing data in fixed-size chunks — why batching exists and how it shapes training speed and memory use.
---

# Batch Processing

Rather than updating model weights after every single sample, training processes data in batches. This turns out to be both a hardware necessity and a regularisation trick.

## Key ideas

- **Mini-batch gradient descent**: compute the loss over N samples, average the gradients, update weights once — a compromise between full-batch (stable but slow) and stochastic (noisy but fast)
- **GPU parallelism**: GPUs are built for matrix operations; a batch of 32 or 64 samples runs almost as fast as a single sample, so batch size is essentially free throughput
- **Batch size effect**: larger batches give smoother gradients and faster wall-clock time, but can lead to sharper minima and worse generalisation; common practice is 32–256
- **DataLoader**: in PyTorch, a `DataLoader` wraps a `Dataset` and handles batching, shuffling, and prefetching automatically
- **Offline vs online**: batch processing assumes all data is available upfront; online learning updates on each new sample as it arrives — useful for streaming or deployed models that keep learning
- **Folder-to-batch pipelines**: audio projects often preprocess a folder of recordings into a fixed-format tensor batch (normalised, padded/trimmed, labelled) before any training begins

## Why it matters

Batch size is one of the first hyperparameters you tune. Getting it wrong — too small and training is noisy and slow, too large and you run out of GPU memory. Signal Hunt's data pipeline processes a folder of piano recordings into a training batch; understanding batching is what makes that step legible.
