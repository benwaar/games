# Games AI Lab

Hands-on machine learning and game AI projects.

## Development Ethos

These projects are about:
- understanding algorithms by building them
- seeing how different approaches *think*
- learning by stripping problems down to their **nuts and bolts**

Everything is inspectable and hackable.

---

## Projects

| # | Project | What it builds | Depends on | Status |
|---|---------|---------------|------------|--------|
| 1 | [Lipu](lipu/) | Card game AI: TD learning → deep RL → distillation (Flutter, WASM, Z80) | — | ✅ |
| 2 | [Akesi](akesi/) | Arena shooter with ML-driven enemy AI (C → native, WASM, Z80) | — | 🔧 |
| 3 | [Latent Space](latent-space/) | Knowledge graph → GNN study: corpus, quiz game, graph neural networks | — | 🔧 |

---

## Lipu 

A competitive 2-player tactical duel playable with any standard 52-card deck.

Reinforcement Learning, with Temporal Difference Learning as the core method.

`TD learning` · `deep RL` · `model distillation` · `TinyNN` · `WASM` · `INT8 quantisation`

AI research studying skill expression, risk management, and learning algorithms — from random baselines through hand-built TD learning to deep reinforcement learning and model distillation. **TinyNN v2 wins 54% against the hand-crafted heuristic** — the first learned agent to consistently beat the baseline — and deploys to three targets: Flutter (mobile), WASM (browser, 6.5 µs/inference), and Z80 assembly (ZX Spectrum, INT8 quantised, 100% argmax agreement with float32).

[One Brain, Three Runtimes](lipu/docs/DISTILLATION_TARGETS.md) · [KAOS 9 Rules (PDF)](utala-kaos-9-rules.pdf) · [Project folder](./lipu/)

> *The original [utala-kaos-9-rules.md](utala-kaos-9-rules.md) and [PDF](utala-kaos-9-rules.pdf) in the repo root are the inspiration documents that started this project.*

---

## Akesi

Arena shooter in C with ML-driven enemy AI. Compiles to three targets: native (gcc), WASM (Emscripten), and Z80 (ZX Spectrum 48K via z88dk).

`decision trees` · `k-means` · `gradient boosting` · `fixed-point ML` · `C` · `WASM` · `Z80`

A learn-by-building project: 7 phases, 67 exercises, each introducing ~5–15 lines of new code. Train AI in Python (scikit-learn), distill to fixed-point C for all three targets. Includes a RAG-powered tutor REPL for guided learning.

[Project folder](./akesi/)

---

## Latent Space

A knowledge graph that grows into a Graph Neural Network study.

`D3.js` · `TypeScript` · `knowledge graph` · `GNN` · `PyTorch Geometric` · `spaced repetition`

Hand-built corpus of AI/ML concepts and milestones, visualised as an interactive force-directed graph. The quiz game tests understanding via active recall. The real aim: once the graph is rich enough, train GNNs on it — link prediction, node classification, learned embeddings, study-path recommendation. The graph is the dataset; building it is the first study.

[Project folder](./latent-space/)

---

# Explore the Aerythen Universe

Akesi and Lipu games are being developed further from learning exercises in the [Aerythen](https://aerythen.com) universe — a Command Line Punk world created by [David Benoy](https://aerythen.com).

The overarching project bridges art, music, writing, AI and a developing series of games.

* 🎮 **Play the demo:** [Aerythen Interactive Demo](https://aerythen.com/demo)
* 🎵 **Listen to the Soundtrack:** [Aerythen Soundtrack](https://song.link/jtmzgwknhjt8g)
* 📖 **Read the novel:** [Lipu — An Aerythen Novel](https://mybook.to/utala)

---

## License

Source code is licensed under the MIT License.

Aerythen, the associated artwork, the game names, rulebook text, and branding are © 2026 David Benoy. All rights reserved.
