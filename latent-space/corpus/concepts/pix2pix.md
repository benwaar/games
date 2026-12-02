---
id: pix2pix
title: Pix2pix (Paired Image Translation)
date: 2016-11
tags: [generative, architecture, music]
requires: [gan]
status: gap
summary: Conditional GAN for learning image-to-image mappings from paired training data — the workhorse of supervised image translation.
---

# Pix2pix (Paired Image Translation)

Pix2pix (Isola et al., 2016) formalises image translation as a supervised learning problem using a conditional GAN. Given pairs of corresponding images (e.g. sketch→photo, map→satellite), it learns to produce one from the other. The key insight is treating the whole output image as the thing to fool the discriminator with, rather than a class label.

## Key ideas

- **Conditional GAN** — both generator and discriminator receive the input image as conditioning; the discriminator judges whether output+input is a real pair, not just whether the output looks real
- **U-Net generator** — encoder-decoder with skip connections between mirrored layers; skip connections preserve fine detail that gets compressed in the bottleneck
- **PatchGAN discriminator** — instead of classifying the whole image, it classifies overlapping patches (e.g. 70×70); this enforces local sharpness and is faster than a full-image discriminator
- **L1 loss + adversarial loss** — L1 pushes the output to match the target globally (reducing blur in a pixel-averaged sense); the adversarial loss adds high-frequency sharpness that L1 alone can't provide
- **Used in bloom** — applied to spectrogram domains: translate between different chip audio timbres treated as image channels

## Why it matters

Pix2pix established the conditional GAN recipe that underpins most image synthesis tasks. PatchGAN is now a standard discriminator design. The combination of pixel-level reconstruction loss with adversarial loss is still the default starting point for supervised image translation.
