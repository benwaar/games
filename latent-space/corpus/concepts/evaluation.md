---
id: evaluation
title: Model Evaluation
date: 2024-01
tags: [fundamentals, technique, foundations, games, music, systems]
requires: [neural-networks, loss-functions]
status: gap
summary: How to measure whether a model actually learned something useful — metrics, splits, and common traps.
---

# Model Evaluation

Training loss going down is not the same as the model working. Evaluation is the discipline of measuring performance on data the model has never seen, using metrics that reflect the real task.

## Key ideas

- **Train / val / test split**: training data is for learning, validation for tuning hyperparameters, test for the final honest score — the test set must never influence any decisions during training
- **Accuracy**: fraction of correct predictions — simple but misleading on imbalanced datasets
- **Precision & recall**: precision is "of what I predicted positive, how many were?"; recall is "of all actual positives, how many did I catch?"
- **F1 score**: harmonic mean of precision and recall — a single number that balances both
- **Multi-label evaluation**: when each sample can have multiple correct labels (e.g. a chord with multiple notes), precision/recall are averaged across labels
- **Confusion matrix**: a table showing true positives, false positives, true negatives, false negatives — reveals which classes are being confused
- **Overfitting**: high train accuracy, low val accuracy — the model memorised rather than generalised

## Why it matters

The metric you optimise shapes what you get. A spam filter optimised purely for accuracy on an imbalanced dataset could label everything "not spam" and score 99%. Choosing the right evaluation metric and holding out a clean test set are non-negotiable steps in any honest ML project. Signal Hunt uses multi-label F1 to track chord detection quality; akesi uses accuracy and confusion matrices for game move classification.
