---
id: data-augmentation
title: Data Augmentation
date: 2012-01
tags: [technique, training, foundations, games, music]
requires: [neural-networks]
relates: [cnn, training-loop]
status: gap
summary: Artificially expanding a training dataset by applying label-preserving transforms to existing examples.
---

# Data Augmentation

Data augmentation multiplies your training set by creating modified versions of existing examples. The transforms change the input but not the label — a flipped photo of a cat is still a cat. This forces the model to learn invariances rather than memorising specific inputs.

## Key ideas

- **Image transforms**: horizontal flips, random crops, colour jitter, rotation, cutout — standard for vision models; each preserves the semantic label
- **Audio transforms**: time stretching, pitch shifting, adding background noise, random gain — used to make audio classifiers robust to recording conditions
- **Mixup**: blend two examples and interpolate their labels — the model must handle ambiguous in-between cases, which improves calibration
- **Domain-specific augmentation**: the best augmentations match the invariances of the real world — a chord classifier should be pitch-shift invariant; a speaker ID model should not
- **Online vs offline**: augmentation can happen at load time (offline, stored) or during training (online, different transform each epoch)
- **Regularisation effect**: augmentation reduces overfitting — the model never sees the same input twice, so it can't just memorise

## Why it matters

Small datasets are a constant constraint in research projects and games. In signal-hunt, audio clips are pitch-shifted and time-stretched to multiply the training set before chord detection training. In lipu and akesi, replay buffers are augmented with mirrored game states. Augmentation is often the cheapest win available — before collecting more data, try transforming what you have. It's a first-line defence against overfitting.
