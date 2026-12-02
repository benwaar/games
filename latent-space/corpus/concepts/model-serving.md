---
id: model-serving
title: Model Serving
date: 2024-01
tags: [deployment, technique]
requires: [neural-networks, real-time-inference]
status: gap
summary: Hosting a trained model so other systems can call it — APIs, runtimes, and the trade-offs between them.
---

# Model Serving

A trained model is a file. Model serving is the infrastructure that wraps it in an interface — usually an HTTP API — so the rest of a system can call it without knowing anything about Python or PyTorch.

## Key ideas

- **Inference server**: a process that loads the model, exposes an endpoint, and handles request/response (e.g. TorchServe, Triton Inference Server, BentoML)
- **REST vs gRPC**: REST is easy to debug and language-agnostic; gRPC is faster and supports streaming — common choice for high-throughput production deployments
- **Batching at the server**: a serving layer can collect individual requests and batch them before hitting the model, improving GPU utilisation
- **Model registry**: a versioned store for trained model artifacts (e.g. MLflow, Hugging Face Hub) — servers pull from the registry rather than embedding models in code
- **Autoscaling**: serving demand is often bursty; Kubernetes-based deployments can spin up more replicas under load and scale down when idle
- **Cold start**: loading a model into memory takes time; warm pools keep instances ready but cost money idle
- **Serverless inference**: platforms like AWS Lambda or Cloudflare Workers run inference on demand — no always-on server, but cold starts and size limits apply

## Why it matters

Most ML products separate training (Python, GPU, offline) from serving (API, CPU/GPU, always-on). Understanding the serving layer is what connects a data scientist's model to a production feature. For small projects, WASM or on-device inference sidesteps serving entirely — which is why akesi and lipu favour that path.
