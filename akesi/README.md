# Akesi

Arena shooter with ML-driven enemy AI. Written in C — compiles to **native** (gcc), **WASM** (Emscripten), and **Z80** (ZX Spectrum 48K via z88dk).

`decision trees` · `regression` · `k-means` · `gradient boosting` · `fixed-point ML` · `RAG` · `structured output` · `multi-provider LLM`

## What we learned

### Classic ML — train in Python, deploy in C

- **Decision trees** → if/else chains. Gini splitting, max-depth pruning, exported as C constants.
- **Linear regression** → fixed-point multiply-accumulate. Weights trained in scikit-learn, converted to 8.8 integers.
- **K-means clustering** → centroid lookup tables. Trained offline, stored as fixed-point arrays the game walks at runtime.
- **Gradient boosting** → health-bracket state machine. Ensemble of shallow trees distilled to a single decision function.
- **Feature engineering** — game state (distances, angles, health) encoded as fixed-point inputs. Same features across all four enemy types.
- **No floats in game code** — 8.8 fixed-point arithmetic throughout. The Z80 has no FPU; software floats cost hundreds of cycles per op.
- **Three targets from one codebase** — platform abstraction (`platform.h`) lets the same C core compile to gcc, Emscripten, and z88dk.

### Local LLM tooling — RAG, structured output, multi-provider

- **RAG corpus search** — knowledge markdown split on `---`, embedded with `nomic-embed-text` via Ollama, cosine similarity search over flat numpy arrays. No vector database needed at 31 chunks.
- **Structured output** — `pydantic` models define response shapes (`TutorResponse`, `BuilderResponse`). `instructor` wraps the LLM client to constrain output to valid JSON matching the schema.
- **Regex fallback** — when structured output fails (common with local models), raw text is parsed with regex extractors. Every response model has a matching fallback.
- **Multi-provider** — Ollama (local, qwen3:8b), Claude (API gateway), GLM (OpenAI-compatible gateway). Switching is one command (`/switch claude-gw`). All calling code is provider-agnostic.
- **Builder with compile gates** — LLM generates C code one exercise step at a time (~5-15 lines), writes files, runs `make`. On compile failure, feeds errors back and retries up to 2x.
- **Tutor REPL** — interactive study shell with RAG-grounded answers, conversation history, phase-aware retrieval, challenge generation.

## Game

Jetpac-style arena: player at bottom, enemies spawn above. Gravity pulls you down, thrust pushes up. One bullet at a time.

| Wave | Enemy | ML Model | C Pattern |
|------|-------|----------|-----------|
| 1–3 | Grunt | Decision tree | if/else chain |
| 4–5 | Bomber | Linear regression | fixed-point MAC |
| 6–7 | Scout | K-means clustering | centroid table walk |
| 8 | Dragon | Boosted ensemble | health-bracket state machine |

## Study design

The project follows a **reference-first, backward-design** pattern:

1. The complete game is built as a reference implementation in `reference/`
2. Features are stripped phase by phase to create 7 compilable snapshots (`src_1/` through `src_7/`)
3. Exercises are designed from the diffs between adjacent phases
4. Each exercise step is **5–15 lines of new code** — small enough for a local LLM to generate and a learner to understand

Exercises follow **Simple → Learn → Build** per phase. 67 exercises across 7 phases, with explainers and a concept map tracking what's new at each step. See `reference/phase*_exercises.md`.

## Structure

```
reference/               — complete game (the "answer key")
  src/                   — full game source (= src_7)
  src_1/ .. src_7/       — compilable phase snapshots
  train/                 — Python ML training scripts
  tests/                 — C unit tests + smoke test
  scripts/               — build, test, smoke, play scripts

scripts/                 — learner play scripts + tutor/builder
tutor/                   — RAG study tutor (local LLM + knowledge corpus)
explainers/              — learning docs per phase + toolchain
knowledge/               — ML reference corpus (~31 chunks)
tests/                   — Python tests for tutor
```

## Quick start

```bash
bash setup.sh                            # check/install deps, build z88dk
bash reference/scripts/play-native.sh    # play the reference game
bash reference/scripts/smoke.sh          # headless smoke test
bash reference/scripts/smoke.sh --watch  # watch it play itself
make test                                # 128 tests (24 C + 104 Python)
make study                               # start the ML tutor (needs Ollama)
```

## Status

Complete. Reference implementation (phases 1–7), 67 exercises, RAG tutor, builder with compile gates, 128 tests passing. See [LOG.md](LOG.md) for session history.
