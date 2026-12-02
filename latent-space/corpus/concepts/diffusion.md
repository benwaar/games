---
id: diffusion
title: Diffusion Models
date: 2020-06
tags: [generative, architecture, foundations, music]
requires: [neural-networks]
status: gap
summary: Image generation by learning to reverse a process that gradually adds noise.
---

# Diffusion Models

A diffusion model learns to generate images by reversing a destruction process. Training is simple: take a real image, add Gaussian noise step by step until it's pure noise. Then train a network to predict and remove one step of noise at a time. At generation time, start from random noise and denoise repeatedly.

## Key ideas

- **Forward process**: fixed Markov chain that adds noise over T steps — no learning, just schedule
- **Reverse process**: learned denoising network (usually a U-Net) that predicts the noise at each step
- **DDPM**: Denoising Diffusion Probabilistic Models (Ho et al, 2020) — the paper that made diffusion practical
- **Classifier-free guidance**: condition the model on a text prompt and amplify that conditioning at inference — controls the trade-off between sample quality and prompt adherence
- **Latent diffusion**: run the diffusion process in a compressed latent space rather than pixel space — much faster; this is how Stable Diffusion works
- **Sampling speed**: vanilla DDPM needs ~1000 steps; DDIM and other solvers cut this to 20–50

## Why it matters

Diffusion models are now the dominant architecture for image generation — Stable Diffusion, DALL-E 3, Midjourney, Imagen. They've also extended to video, audio, 3D, and protein structure prediction (AlphaFold 3 uses a diffusion head).

The key insight — learning to denoise is equivalent to learning the data distribution — is elegant and general. Understanding diffusion is increasingly necessary for anyone working in generative AI.
