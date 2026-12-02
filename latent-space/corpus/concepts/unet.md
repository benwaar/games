---
id: unet
title: U-Net Architecture
date: 2015-05
tags: [architecture, foundations, music]
requires: [cnn]
status: gap
summary: Encoder-decoder CNN with skip connections — originally for biomedical segmentation, now a core building block in image synthesis and diffusion models.
---

# U-Net Architecture

U-Net (Ronneberger et al., 2015) was designed for semantic segmentation of biomedical images where labelled data is scarce. Its key contribution is the skip connections that copy feature maps from the encoder directly to the corresponding decoder layer, giving the decoder access to both high-level semantics and low-level spatial detail.

## Key ideas

- **Encoder (contracting path)** — repeated convolution + max pooling; spatial resolution halves at each stage, channel depth doubles; extracts increasingly abstract features
- **Decoder (expanding path)** — transposed convolutions upsample back to full resolution; channel depth halves at each stage
- **Skip connections** — feature maps from each encoder stage are concatenated to the matching decoder stage; this allows the decoder to recover fine spatial detail lost during downsampling
- **Bottleneck** — the lowest-resolution layer connects encoder and decoder; it holds the most compressed, abstract representation
- **Downstream uses** — the pix2pix generator is a U-Net; stable diffusion's denoiser is a U-Net with attention; it's the default architecture when you need to produce full-resolution output from a compressed representation

## Why it matters

U-Net solved the resolution problem in segmentation and generalised far beyond it. Any task that needs to transform an image while preserving spatial structure (segmentation, denoising, inpainting, super-resolution) tends to reach for U-Net as the starting point.
