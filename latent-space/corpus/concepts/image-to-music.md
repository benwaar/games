---
id: image-to-music
title: Image to Music
date: 2020-01
tags: [music, audio, generative]
requires: []
status: gap
summary: Reading an image like a score — a path through the picture becomes a deterministic stream of pitch and gate values.
---

# Image to Music

Read an image like a score. Take a line through it (row, column or path), read a value at each step (luminance, hue, edge strength) and map each value to a musical parameter. The same image always gives the same music.

## Key ideas

- **Path** — a row, column or curve through the image sets the order in time
- **Features** — luminance, hue and edge strength are the readable values
- **Mapping** — each feature drives a parameter such as pitch, gate or velocity
- **Determinism** — no sampling, so output is repeatable and testable
- **Image style matters** — soft broad fields give calm, readable music; busy renders give a dense stream
- **Used in refract** — the warped image feeds a control stream for a chip-style synth

## Why it matters

A simple, explainable cross-modal bridge: no learned audio model needed. It sits next to latent-space approaches like prism as the hand-built alternative.

## Explainers

- [Image to music](https://github.com/benwaar/art/blob/main/refract/explainers/image-to-music.md)
