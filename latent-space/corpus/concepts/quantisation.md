---
id: quantisation
title: Quantisation
date: 2016-01
tags: [deployment, technique, games]
requires: [neural-networks]
relates: [distillation]
status: gap
summary: Reducing model weight precision from float32 to int8 or lower, shrinking size and speeding up inference at the cost of some accuracy.
---

# Quantisation

Quantisation replaces the high-precision floating-point numbers in a neural network with lower-precision integers. A float32 weight takes 4 bytes; an int8 weight takes 1. The model gets 4× smaller and matrix multiplications get faster — integer arithmetic is cheaper than floating-point on most hardware.

## Key ideas

- **Post-training quantisation (PTQ)**: quantise a trained model directly, using a calibration dataset to pick the best scaling factors — no retraining needed
- **Quantisation-aware training (QAT)**: simulate quantisation during training so the model learns to be robust to the precision loss; produces better accuracy than PTQ
- **int8 / int4**: common targets — int8 is well-supported on CPUs and NPUs; int4 is more aggressive, used for extreme compression (LLM serving)
- **Activation quantisation**: not just weights but the intermediate tensors too; harder because activation ranges vary per input
- **Calibration**: a small representative dataset is passed through the model to measure activation ranges and set quantisation thresholds
- **Accuracy trade-off**: lower precision = smaller models but slightly worse predictions; the gap depends on model size and task sensitivity

## Why it matters

Quantisation is essential for getting models onto constrained hardware. In lipu, the DQN policy is quantised to int8 to fit on a Z80 with limited RAM. In browser inference, quantised models load and run faster on CPU with no GPU. For large language model serving, int4 quantisation is often the only way to run a 70B model on a single GPU. It's the most direct lever between model capability and deployment cost.
