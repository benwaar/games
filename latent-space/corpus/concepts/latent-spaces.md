---
id: latent-spaces
title: Latent Spaces
date: 2013-01
tags: [foundations, generative, music]
requires: [neural-networks, embeddings]
status: gap
summary: The compressed, continuous representations learned inside neural networks — the geometry of a latent space determines what a generative model can express.
---

# Latent Spaces

A latent space is the internal coordinate system an autoencoder or generative model uses to represent data. Instead of storing raw pixels or samples, the model learns a lower-dimensional manifold where nearby points correspond to perceptually or semantically similar inputs. The word "latent" means hidden — these coordinates are not observable directly.

## Key ideas

- **Compression** — an encoder maps high-dimensional inputs (images, audio) to short vectors (latent codes); the decoder inverts this, reconstructing the input from the code
- **Smooth interpolation** — in a well-trained model, linearly interpolating between two latent codes produces a smooth transition between outputs; this is the "walk through latent space" effect
- **Disentanglement** — ideally each latent dimension controls one interpretable factor (pitch, timbre, brightness); in practice this requires explicit encouragement (VAE, β-VAE)
- **Manifold hypothesis** — real data lives on a low-dimensional manifold in high-dimensional space; a good encoder finds it
- **The prism project** — directly visualises the latent spaces of audio models; the latent-space explorer this corpus powers is itself a metaphor for navigating a knowledge latent space

## Why it matters

Latent space geometry determines what a model can generate and how. If the space is smooth and structured, you can sample, interpolate, and edit. If it's fragmented, generation is unreliable. Understanding latent spaces is essential for working with VAEs, GANs, diffusion models, and anything labelled "representation learning".
