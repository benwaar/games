---
id: mel-spectrograms
title: Mel-Spectrograms
date: 2012-01
tags: [audio, preprocessing, music]
requires: [neural-networks]
relates: [cnn]
status: gap
summary: A time-frequency image of audio, scaled to match human hearing, that CNNs can process like a picture.
---

# Mel-Spectrograms

A mel-spectrogram converts raw audio into a 2D image: time on one axis, frequency on the other, brightness for energy. The frequency axis uses the mel scale, which compresses high frequencies to match how human hearing actually works.

## Key ideas

- **Short-time Fourier transform (STFT)**: audio is split into overlapping windows; FFT turns each window into a frequency snapshot
- **Mel scale**: frequencies are mapped to a perceptual scale — equal spacing on the mel scale sounds equally spaced to human ears, so low-frequency detail is preserved
- **Log amplitude**: energy is log-compressed, mirroring how loudness is perceived — doubles in energy feel like equal steps
- **CNN-ready tensor**: the resulting [time × mel-bins] matrix is treated as a single-channel image, feeding directly into standard convolutional architectures
- **Hop length / window size**: these control time-frequency trade-off — smaller windows give better time resolution; larger give better frequency resolution

## Why it matters

Mel-spectrograms are the standard preprocessing step for audio ML tasks: speech recognition, music classification, chord detection. In signal-hunt, raw audio from songs is converted to mel-spectrograms before passing to the classifier. This lets the model reuse CNN architectures developed for images. Without a good front-end representation like this, raw waveforms are hard for models to learn from directly — the information is there but not in a shape that generalises well.
