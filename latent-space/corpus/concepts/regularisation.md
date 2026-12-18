---
id: regularisation
title: Regularisation
date: 1970-01
tags: [training, foundations, music]
requires: [loss-functions]
status: gap
summary: Extra loss terms that constrain a model — smoothness vs fit is the classic trade-off.
---

# Regularisation

A loss measures fit. Regularisation adds terms that say what a good answer also looks like — smooth, simple, or within bounds. The weight on each term sets the trade-off.

## Key ideas

- **Smoothness** — penalise big jumps between nearby inputs; too low gives noisy, static-like output; too high gives a washed-out, nearly unchanged result
- **Weight decay (L2)** — penalise large weights to reduce overfitting
- **Fit vs constraint** — regularisation can fight the effect you want; tuning the weight is the real work
- **Margins and usage terms** — a margin stops flat blobs snapping to a palette; a usage term stops one palette colour taking over
- **Used in refract** — the loss mixes palette, smoothness and contrast terms; the smoothness weight decides between bold banding and a faithful photo

## Why it matters

Almost every real model is trained with some constraint besides raw fit. The same idea applies to curve and surface interpolation and to score calibration, where an unconstrained fit chases noise.

## Explainers

- [Loss terms](https://github.com/benwaar/art/blob/main/refract/explainers/loss-terms.md)
