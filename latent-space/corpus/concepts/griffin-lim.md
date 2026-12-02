---
id: griffin-lim
title: Griffin-Lim Algorithm
date: 2013-01
tags: [audio, technique, music]
requires: [mel-spectrograms]
status: gap
summary: Iterative phase reconstruction from magnitude spectrograms — the original way to turn a generated spectrogram back into audio.
---

# Griffin-Lim Algorithm

A spectrogram shows how much energy is at each frequency over time, but it discards phase information. To invert a spectrogram back to audio you need phase. Griffin-Lim (1984, revisited 2013) estimates it iteratively by exploiting the consistency constraint: a valid STFT must be self-consistent when you invert and re-transform.

## Key ideas

- **Phase is lost in magnitude spectrograms** — the Short-Time Fourier Transform (STFT) produces complex values; taking `abs()` for a mel-spectrogram throws away the angle
- **Iterative STFT inversion** — start with a random phase guess, invert to audio, re-apply STFT, keep the target magnitude, update phase; repeat ~32–128 iterations
- **Convergence** — each iteration reduces the inconsistency between the magnitude target and the inferred phase; it doesn't always converge to perceptually good audio but it's fast and requires no learned model
- **Limitations** — metallic artefacts are common, especially on tonal content; neural vocoders (WaveNet, HiFi-GAN) supersede it for high quality but Griffin-Lim remains useful for prototyping
- **Used in bloom** — after a GAN generates a mel-spectrogram, Griffin-Lim converts it to a waveform for playback and perceptual evaluation during training

## Why it matters

Griffin-Lim was the standard audio inversion step before neural vocoders. It's cheap, parameter-free, and good enough to hear whether a generative model is producing plausible structure. Understanding it clarifies why neural vocoders matter — they solve the same phase problem but with learned priors.
