---
id: backpropagation
title: "Backpropagation"
date: 1986-09
tags: [paper, training, neural-networks, foundations]
relates: [neural-networks, loss-functions]
summary: Rumelhart, Hinton, and Williams show how to train multi-layer networks by propagating error gradients backwards.
---

# Backpropagation (1986)

Rumelhart, Hinton, and Williams published "Learning representations by back-propagating errors" in Nature. The core idea: compute the gradient of a loss function with respect to every weight in the network by working backwards from the output, layer by layer, using the chain rule of calculus.

Before this, training networks with more than one hidden layer was not practical. Backpropagation made it systematic and computationally tractable.

## Impact

- Gave the field a general-purpose method for training deep networks
- Enabled learned representations rather than hand-crafted features
- Underpins almost every neural network trained today
- Sparked the first wave of serious interest in multi-layer perceptrons
