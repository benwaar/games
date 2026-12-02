---
id: alexnet
title: "AlexNet"
date: 2012-09
tags: [paper, architecture, cnn, imagenet, foundations]
relates: [cnn, neural-networks, transfer-learning]
summary: Krizhevsky, Sutskever, and Hinton win ImageNet by a wide margin, proving that deep CNNs trained on GPUs work at scale.
---

# AlexNet (2012)

Alex Krizhevsky, Ilya Sutskever, and Geoffrey Hinton entered the 2012 ImageNet Large Scale Visual Recognition Challenge with a deep convolutional network trained on two GPUs. Their top-5 error rate was 15.3% — almost 11 points better than the second-place entry. The gap was large enough that the computer vision community took immediate notice.

Key ingredients: ReLU activations (faster to train than tanh), dropout regularisation, data augmentation, and GPU-parallelised training.

## Impact

- Triggered the widespread adoption of deep CNNs in computer vision
- Proved GPU training viable for large-scale models — accelerated hardware investment
- Sparked commercial and academic interest in deep learning broadly
- Transfer learning from ImageNet-pretrained networks became standard practice
