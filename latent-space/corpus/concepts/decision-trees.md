---
id: decision-trees
title: Decision Trees & Ensemble Methods
date: 1986-01
tags: [classic-ml, supervised, games]
requires: []
relates: [feature-engineering]
status: gap
summary: Tree-structured models that split data on feature thresholds, stacked into powerful ensembles.
---

# Decision Trees & Ensemble Methods

A decision tree learns a series of if-then rules by recursively splitting the training data. At each node it picks the feature and threshold that best separates the classes (or reduces variance for regression). The result is a human-readable flowchart.

## Key ideas

- **Information gain / Gini impurity**: metrics used to choose the best split at each node
- **Pruning**: removing branches that don't generalise — prevents overfitting
- **Depth vs bias-variance**: shallow trees underfit; deep trees overfit — pruning or max-depth controls this
- **Random forests**: train many deep trees on random subsets of data and features; average their predictions — high variance of single trees cancels out
- **Gradient boosting**: train trees sequentially, each correcting the errors of the previous one; XGBoost, LightGBM, and CatBoost are fast implementations
- **Feature importance**: trees naturally rank which features drove the most splits — useful for interpretability

Decision trees predate deep learning by decades; CART was formalised in 1984. Ensemble methods (Random Forest, 2001; XGBoost, 2016) are still state-of-the-art on tabular data.

## Why it matters

On structured/tabular data — think spreadsheets, databases, financial records — gradient boosted trees routinely beat neural networks. They're fast to train, work well with small data, handle mixed types natively, and are interpretable.

Directly relevant to the akesi project, which works with classic ML on tabular datasets.
