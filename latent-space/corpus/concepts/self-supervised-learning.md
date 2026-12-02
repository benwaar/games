---
id: self-supervised-learning
title: Self-Supervised Learning
date: 2018-01
tags: [technique, training, foundations, music]
requires: [neural-networks]
relates: [transformers]
status: gap
summary: Generating supervision signal from the data itself, without human labels.
---

# Self-Supervised Learning

Labelling data is expensive. Self-supervised learning sidesteps this by constructing a training signal from the structure of the data itself — hide part of the input and predict it, or construct pairs of related and unrelated examples.

## Key ideas

- **Pretext task**: the artificial task used to create supervision signal — not the end goal, but a proxy that forces useful representations
- **Masked language modelling (MLM)**: randomly mask tokens in a sentence; train the model to predict them — this is how BERT is trained
- **Next token prediction**: predict the next word given all previous ones — this is how GPT is trained (also called causal language modelling)
- **Contrastive learning**: train so that two augmented views of the same image are close in embedding space and other images are far — SimCLR, MoCo
- **DINO / MAE**: masked autoencoders applied to image patches — the vision equivalent of MLM
- **Bootstrapped representations**: methods like BYOL avoid negatives entirely and still learn strong features

The distinction from supervised learning: the labels come from the data structure, not from humans. The distinction from unsupervised learning: there's still an explicit training objective, not just density estimation.

## Why it matters

Self-supervised learning is what makes foundation models possible. GPT-4, Gemini, Claude — all pretrained self-supervisedly on vast text corpora before any human feedback. It's also behind strong vision encoders (CLIP, DINO) and multimodal models. The scale of unlabelled data available on the internet is essentially unlimited, which is why this paradigm now dominates.
