---
id: distillation
title: Model Distillation
date: 2015-03
tags: [technique, training, deployment, games]
requires: [neural-networks]
relates: [quantisation, transfer-learning]
status: gap
summary: Training a small student model to mimic a large teacher model, compressing knowledge without matching size.
---

# Model Distillation

Distillation lets you take a large, accurate model and transfer what it learned into a much smaller one. The student doesn't just copy the teacher's hard labels — it learns from the teacher's full output distribution, which carries richer signal.

## Key ideas

- **Teacher-student training**: a large pretrained teacher produces soft probability outputs; the student trains on those rather than one-hot labels
- **Soft targets**: a teacher's output over all classes (e.g. 0.7 cat, 0.2 dog, 0.1 rabbit) encodes relationships between concepts — more useful than a single correct label
- **Temperature scaling**: raising the softmax temperature T flattens the distribution, making soft targets even more informative for the student to learn from
- **Knowledge transfer**: the student inherits not just accuracy but the teacher's generalisation — it learns what the teacher found similar or dissimilar
- **Compression goal**: the student is typically 10–100× smaller, targeting edge or real-time deployment

## Why it matters

Distillation is how large research models become deployable. In lipu, a full DQN policy is distilled into a TinyNN that fits on a Z80. In akesi, Python-trained models compress to C-compatible weights. The technique bridges the gap between "train big, deploy small" — which is the standard pattern for resource-constrained environments like games hardware, browsers, and embedded systems. It also improves student generalisation compared to training the small model from scratch, because soft targets are a better teacher than raw data labels.
