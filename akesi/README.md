# Akesi

Arena shooter with ML-driven enemy AI. Written in C — compiles to **native** (gcc), **WASM** (Emscripten), and **Z80** (ZX Spectrum 48K via z88dk).

## Aims

### For the LEARNER

1. **Learn classic ML** — decision trees, regression, clustering, boosting. Train in Python, distil to C.
2. **Run on three platforms** — same C core compiles to native, WASM, and Z80 (`.tap` → real Spectrum).
3. **Fixed-point everything** — no floats in game code. 8.8 fixed-point arithmetic throughout.
   
### For the Repo Developer

4. **Learn local LLM tooling** — RAG tutor over the knowledge corpus, structured output via `instructor` + `pydantic`, multi-provider (Ollama local / gateway).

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
make test                                # 48 tests (24 C + 24 Python)
make study                               # start the ML tutor (needs Ollama)
```

## Status

Reference implementation complete (phases 1–7). Study plan written. See [LOG.md](LOG.md) for session history.
