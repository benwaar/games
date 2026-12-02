---
id: vae
title: Variational Autoencoders
date: 2013-12
tags: [generative, architecture, foundations, music]
requires: [neural-networks, latent-spaces]
status: gap
summary: Autoencoders that encode inputs as distributions rather than points — enabling principled sampling and smooth interpolation through KL regularisation.
---

# Variational Autoencoders

A standard autoencoder maps each input to a fixed latent point. A VAE (Kingma & Welling, 2013) instead maps it to a distribution — usually a Gaussian — and samples from that distribution to produce the latent code. This seemingly small change forces the latent space to be continuous and smooth, making it suitable for generation.

## Key ideas

- **Encoder outputs μ and σ** — not a single vector but the mean and standard deviation of a Gaussian; the actual latent code is sampled from N(μ, σ²)
- **Reparameterisation trick** — to backpropagate through the sampling step, write z = μ + σ·ε where ε ~ N(0,1); gradients flow through μ and σ, not through the random draw
- **KL divergence loss** — penalises the posterior q(z|x) for deviating from the prior N(0,1); this regularises the latent space and prevents the encoder from collapsing to point estimates
- **Reconstruction loss** — typically MSE or binary cross-entropy; ensures the decoder can recover the input from the sampled code
- **Total loss** — reconstruction + β·KL; β>1 (β-VAE) encourages more disentangled representations at the cost of reconstruction fidelity
- **Used in prism** — VAE is the core architecture for learning smooth, interpolatable latent spaces of audio

## Why it matters

VAEs are the principled foundation of representation learning for generation. They make explicit what a good latent space should look like (smooth, continuous, prior-shaped) and provide a tractable lower bound (ELBO) to optimise.
