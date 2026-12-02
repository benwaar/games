---
id: neural-networks
title: Neural Networks
date: 2024-01
tags: [fundamentals, architecture, foundations, games, music]
requires: []
status: solid
summary: The building block — layers of connected nodes that learn patterns from data.
---

# Neural Networks

A neural network is a function approximator built from layers of interconnected nodes (neurons). Each connection has a weight that gets adjusted during training.

## Key ideas

- **Forward pass**: input flows through layers, each applying weights + activation function
- **Backpropagation**: errors flow backward to update weights
- **Activation functions**: ReLU, sigmoid, tanh — introduce non-linearity
- **Loss function**: measures how wrong the network is
- **Gradient descent**: iteratively reduces the loss

## Why it matters

Everything else builds on this. Transformers, CNNs, GNNs — all neural networks with different connectivity patterns and inductive biases.
