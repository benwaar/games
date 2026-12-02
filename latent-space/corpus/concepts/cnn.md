---
id: cnn
title: Convolutional Neural Networks
date: 2012-01
tags: [architecture, vision, foundations, music]
requires: [neural-networks]
relates: [transformers]
status: gap
summary: Neural networks that exploit spatial structure via learnable filters.
---

# Convolutional Neural Networks

A CNN replaces fully-connected layers with convolutional ones — small learnable filters that slide across the input, detecting the same feature at every position. This makes them dramatically more efficient for image and signal data.

## Key ideas

- **Convolution**: a small filter (kernel) is dot-producted against each local region of the input, producing a feature map
- **Shared weights**: the same filter is applied everywhere — far fewer parameters than a dense layer
- **Pooling**: spatial downsampling (max or average) reduces resolution and builds translation invariance
- **Feature maps**: each filter learns one feature; stacking filters captures richer patterns
- **Depth**: early layers learn edges and textures; deeper layers learn shapes and objects
- **Receptive field**: how much of the original input a neuron "sees" — grows with depth

Classic architecture: input → conv + ReLU → pool → (repeat) → flatten → fully-connected → output.

AlexNet (2012) is usually cited as the moment CNNs went mainstream — winning ImageNet by a wide margin and kicking off the deep learning boom.

## Why it matters

CNNs are still the backbone of most computer vision systems — object detection (YOLO, Faster R-CNN), image segmentation, medical imaging. Beyond vision they're used in audio (1D convolutions over spectrograms), text, and sensor data.

Vision Transformers (ViT) now rival CNNs on large datasets, but CNNs remain faster to train, easier to interpret, and dominant when data is limited. Understanding convolution is prerequisite knowledge for most applied ML work.
