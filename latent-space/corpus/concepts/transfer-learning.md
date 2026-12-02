---
id: transfer-learning
title: Transfer Learning
date: 2018-01
tags: [technique, training, foundations, games, music]
requires: [neural-networks]
relates: [transformers]
status: gap
summary: Reusing a model trained on one task as the starting point for another.
---

# Transfer Learning

Training a large model from scratch is expensive and requires massive data. Transfer learning shortcuts this: take a model already trained on a large general task, then adapt it to your specific task. The pretrained weights encode useful representations — you don't start from random noise.

## Key ideas

- **Pretraining**: train on a large dataset (ImageNet, Wikipedia, Common Crawl) for a general objective
- **Fine-tuning**: continue training the pretrained model on task-specific data, typically with a lower learning rate
- **Frozen layers**: sometimes only the final layers are updated — the backbone is frozen; keeps the pretrained features intact
- **Feature extraction**: use the pretrained model purely as a fixed encoder; only train a small head on top
- **Domain adaptation**: the gap between source domain (pretraining data) and target domain (your data) affects how much fine-tuning is needed
- **Few-shot transfer**: with a strong pretrained model, even a handful of labelled examples can be enough

## Why it matters

Transfer learning is the reason modern NLP works. BERT (2018) and GPT (2018) demonstrated that a transformer pretrained on raw text — with no task-specific labels — could be fine-tuned to beat task-specific models on nearly every NLP benchmark.

It's also why image models are practical: fine-tuning a pretrained ResNet outperforms training from scratch on most vision tasks, even with limited data. Almost all applied ML today uses transfer learning in some form.
