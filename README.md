# Games AI Lab

Hands-on machine learning and game AI projects — understanding algorithms by building them.

## Projects

| Project | What | Stack | Status |
|---------|------|-------|--------|
| [Lipu](lipu/) | Card game AI — TD learning → deep RL → distillation | Python, PyTorch, Flutter, WASM, Z80 | ✅ |
| [Akesi](akesi/) | Arena shooter — ML-driven enemy AI, 7-phase learn-by-building | C, Python, scikit-learn, WASM, Z80 | ✅ |
| [Latent Space](latent-space/) | AI knowledge graph → GNN study | TypeScript, D3.js, PyTorch Geometric | ✅ |

---

## Explore the Aerythen Universe

Akesi and Lipu are being developed further as games in the [Aerythen](https://aerythen.com) universe — a Command Line Punk world created by [David Benoy](https://aerythen.com).

* 🎮 **Play the game demos:** [Aerythen Interactive Demos](https://aerythen.com/demo)
* 🎵 **Listen to the Soundtrack:** [Aerythen Soundtrack on Youtube](https://www.youtube.com/playlist?list=PLe2TLIwlkcHA)
* 📖 **Read the novel:** [Utala — An Aerythen Novel](https://mybook.to/utala)

---

## Lipu

Card game AI for a competitive 2-player tactical duel. Reinforcement learning from random baselines through TD learning to deep RL and model distillation.

`TD learning` · `deep RL` · `model distillation` · `TinyNN` · `WASM` · `INT8 quantisation`

**TinyNN v2 wins 54% against the hand-crafted heuristic** — the first learned agent to consistently beat the baseline — and deploys to three targets: Flutter (mobile), WASM (browser, 6.5 µs/inference), and Z80 assembly (ZX Spectrum, INT8 quantised, 100% argmax agreement with float32).

[One Brain, Three Runtimes](lipu/docs/DISTILLATION_TARGETS.md) · [Project folder](./lipu/)

---

## Akesi

Arena shooter in C with ML-driven enemy AI. Compiles to native (gcc), WASM (Emscripten), and Z80 (ZX Spectrum 48K).

`decision trees` · `regression` · `k-means` · `gradient boosting` · `fixed-point ML` · `RAG` · `structured output` · `multi-provider LLM`

Four enemy types, each driven by a different ML model trained in Python and distilled to fixed-point C. 7 phases, 67 exercises. Includes a RAG-powered tutor REPL with structured output via `instructor` + `pydantic`, multi-provider support (Ollama local / API gateway), and a builder that generates code with compile-check-retry.

[Project folder](./akesi/)

---

## Latent Space

An AI quiz game based on a knowledge graph that grows into a Graph Neural Network study. **[Try it live →](https://benwaar.github.io/games/latent-space/)**

`D3.js` · `TypeScript` · `knowledge graph` · `GNN` · `PyTorch Geometric` · `spaced repetition`

[![Latent Space — knowledge graph](latent-space/screenshot.png)](https://benwaar.github.io/games/latent-space/)

64-node corpus of AI/ML concepts and milestones, visualised as an interactive force-directed graph. Five views — Tree, Timeline, Quiz, Explore (text adventure with quiz gates), and Challenge (60s timed). Spaced repetition tracks what you know and when to review.

The corpus is also the dataset for GNN experiments: node embeddings, link prediction (found 6 missing edges), community detection, and a study-path recommender.

[Project folder](./latent-space/) · [GNN comparison report](./latent-space/gnn/COMPARISON.md)

---

## License

Source code is licensed under the MIT License.

Aerythen, the associated artwork, the game names, rulebook text, and branding are © 2026 David Benoy. All rights reserved.
