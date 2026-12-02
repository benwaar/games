---
id: browser-inference
title: Browser Inference
date: 2020-01
tags: [deployment, technique]
requires: [neural-networks]
status: gap
summary: Running trained ML models directly in the browser using WASM, ONNX.js, or WebGL — no server required.
---

# Browser Inference

Browser inference means the model runs on the user's device inside the browser tab. No data leaves the client, no server round-trip is needed, and the experience works offline. The challenge is squeezing model execution into a constrained, sandboxed environment.

## Key ideas

- **WASM (WebAssembly)**: compiled binary format that runs near-native speed in the browser — ONNX Runtime Web and TensorFlow.js both offer WASM backends
- **WebGL / WebGPU**: offload matrix multiplications to the GPU via the graphics pipeline; WebGPU is the newer, more ML-friendly successor with compute shaders
- **ONNX format**: models are exported to ONNX (Open Neural Network Exchange) — a portable interchange format that runtimes like ONNX.js can load
- **Model size budget**: browser models typically cap at 1–50 MB; quantisation and distillation are essential to hit this
- **Cold start**: the first inference after page load is slow (model load + JIT compile); subsequent calls are fast

## Why it matters

Browser inference closes the loop between training and play. In signal-hunt, chord detection runs entirely client-side — users upload audio and get predictions without sending audio to a server, which matters for latency and privacy. In lipu, the trained policy runs in-browser for the demo, making it instantly shareable with no backend infrastructure. As WebGPU matures, browser inference is becoming fast enough for real-time use cases that previously required native apps or cloud APIs.
