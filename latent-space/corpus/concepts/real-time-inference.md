---
id: real-time-inference
title: Real-Time Inference
date: 2024-01
tags: [deployment, technique, music]
requires: [neural-networks, browser-inference]
status: gap
summary: Running a trained model live, with latency constraints — in a browser, on a device, or in a game loop.
---

# Real-Time Inference

Real-time inference means the model must respond fast enough to feel instant — typically under 20–50 ms. This rules out many server round-trips and puts pressure on model size, format, and runtime.

## Key ideas

- **Latency budget**: audio and games often need responses within a single frame or audio buffer (10–20 ms); every step in the pipeline eats into that budget
- **Model size vs speed**: smaller models with fewer parameters run faster; techniques like quantisation and distillation shrink models without destroying accuracy
- **On-device execution**: running inference locally (browser, phone, embedded) avoids network latency and works offline — but means the hardware is unknown
- **ONNX / TFLite / WASM**: common export formats for running models outside Python — convert once, run anywhere
- **Warm-up cost**: the first inference is often slow (JIT compilation, memory allocation); real-time systems run a dummy input before the live loop starts
- **Streaming vs batch**: real-time often processes one sample at a time (or a small rolling window) rather than a full batch

## Why it matters

The end goal of many ML projects is a live, interactive experience — a chord detector that responds as you play, a game AI that reacts in real time. That gap between "model trained" and "model running live" is the deployment problem. Signal Hunt's browser inference pipeline and akesi's C export are both real-time inference challenges tackled at opposite ends of the stack.
