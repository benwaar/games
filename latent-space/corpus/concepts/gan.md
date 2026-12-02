---
id: gan
title: Generative Adversarial Networks
date: 2014-06
tags: [generative, architecture, foundations, music]
requires: [neural-networks]
status: gap
summary: Two networks trained against each other — a generator that fakes, a discriminator that judges.
---

# Generative Adversarial Networks

A GAN pits two networks against each other. The **generator** creates fake samples from random noise. The **discriminator** tries to tell real from fake. Each improves by beating the other — the generator learns to produce increasingly convincing outputs.

## Key ideas

- **Adversarial training**: generator and discriminator play a minimax game — the generator minimises the discriminator's ability to distinguish real from fake
- **Latent vector**: the random noise input to the generator — different vectors produce different outputs; nearby vectors produce similar ones
- **Mode collapse**: a common failure — the generator finds a few outputs that fool the discriminator and stops diversifying
- **Training instability**: GANs are notoriously hard to train; the two networks can diverge or cycle
- **Progressive growing**: a technique (ProGAN) that starts at low resolution and gradually increases — stabilises training for high-res image generation
- **Conditional GANs**: add a class label as input to both networks, letting you say "generate a cat" rather than getting random outputs

Goodfellow et al introduced GANs in 2014. By 2019, StyleGAN could generate photorealistic human faces indistinguishable from real photos.

## Why it matters

GANs dominated image generation through ~2021 — style transfer, super-resolution, face generation, data augmentation. They're less central now that diffusion models produce higher quality outputs with more stable training, but the adversarial idea recurs in other contexts (adversarial examples, GAN-based data augmentation, game-theoretic ML).
