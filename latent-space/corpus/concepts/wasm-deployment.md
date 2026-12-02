---
id: wasm-deployment
title: WASM Deployment
date: 2024-01
tags: [deployment, technique]
requires: [neural-networks, browser-inference]
status: gap
summary: Compiling ML models to WebAssembly so they run in any browser or edge runtime without a server.
---

# WASM Deployment

WebAssembly (WASM) is a binary instruction format that runs at near-native speed in any modern browser. Compiling a trained model to WASM removes the server entirely — the model ships with the page and runs locally.

## Key ideas

- **Compile once, run anywhere**: WASM targets a virtual machine that every browser ships; the same binary runs in Chrome, Firefox, Safari, and Node
- **ONNX Runtime Web**: the most common path — export from PyTorch to ONNX, then run via `onnxruntime-web` which uses WASM (or WebGL) as the backend
- **TensorFlow.js**: an alternative that bundles TF models with a WASM or WebGL backend; heavier but higher-level
- **Size and load time**: WASM binaries can be large (1–10 MB for a small model); lazy-loading and streaming compilation help
- **Threading**: WASM threads require `SharedArrayBuffer`, which needs cross-origin isolation headers (`COOP` / `COEP`) — a common deployment gotcha
- **Emscripten**: lower-level path — compile C/C++ model code (e.g. akesi's C export) directly to WASM, giving full control at the cost of complexity
- **Privacy**: on-device inference means user audio or game data never leaves the browser

## Why it matters

WASM is what makes browser-based ML practical. Lipu and akesi both target WASM as a deployment path — lipu runs RL policy inference in the browser, akesi exports a game AI model from Python to C then to WASM. Understanding WASM deployment is the bridge between "model trained" and "feature shipped".
