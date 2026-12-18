---
id: luts
title: Tone Curves and LUTs
date: 1980-01
tags: [foundations, image, music]
requires: []
status: gap
summary: Remapping pixel values with a curve or a lookup table — the fast, fixed baseline a learned tone network has to beat.
---

# Tone Curves and LUTs

A tone curve remaps pixel values: brightness in, new brightness out. A LUT (lookup table) stores that curve as a list of numbers, so applying it is a table lookup — very fast and fully deterministic.

## Key ideas

- **Curve shapes** — a straight line changes nothing; an S-shape adds contrast; a wave makes bright and dark swap, giving banding and solarisation
- **1D LUT** — one list per channel (R, G, B); 256 entries covers 8-bit
- **3D LUT** — maps a whole colour (R, G, B) to a new colour; this is what `.cube` files hold
- **A learned LUT** — make the table entries trainable and fit them by gradient descent; the same lookup speed, but the shape comes from data
- **Used in refract** — the hand-made curve/LUT is the baseline; a small MLP then learns the same mapping and goes beyond it

## Why it matters

LUTs are how colour grading ships in practice: cheap, predictable, and easy to export. They are also the simplest example of a learned function approximator — a good first step before neural networks.

## Explainers

- [Tone curves and LUTs](https://github.com/benwaar/art/blob/main/refract/explainers/tone-curves-and-luts.md)
- [Tone network](https://github.com/benwaar/art/blob/main/refract/explainers/tone-network.md)
