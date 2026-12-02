---
id: feature-engineering
title: Feature Engineering
date: 2024-01
tags: [fundamentals, technique, foundations, games]
requires: [neural-networks, decision-trees]
status: gap
summary: Choosing and transforming what the model sees — the craft of turning raw data into useful inputs.
---

# Feature Engineering

A model can only learn from what you give it. Feature engineering is deciding how to represent raw data as numeric inputs that expose the patterns you want the model to learn.

## Key ideas

- **Raw vs derived features**: raw pixels or board states are valid inputs, but derived features (e.g. piece count difference, threat map) can make learning faster and more data-efficient
- **Normalisation**: scaling inputs to a common range (0–1 or zero-mean) prevents large-valued features from dominating gradient updates
- **One-hot encoding**: categorical variables (e.g. piece type) become binary vectors so the model doesn't treat "bishop=3" as numerically greater than "pawn=1"
- **Positional encoding**: for board games, the grid position of each piece is a spatial feature; encoding it explicitly helps models that don't have built-in spatial awareness
- **Feature selection**: more features is not always better — irrelevant or redundant features add noise and slow training
- **Domain knowledge**: the best features often come from understanding the problem; in game AI, knowing which board states matter most is a design decision as much as a data one

## Why it matters

Classic ML models (decision trees, SVMs) are especially sensitive to feature quality — they can't discover representations the way deep networks can. Even for neural networks, well-designed inputs can cut training time dramatically. Akesi's game AI relies on hand-crafted board features to give the classifier enough signal to learn from limited game data.
