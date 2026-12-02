# CLAUDE.md — Akesi

Arena shooter in C. Two compilation targets: WASM (browser) and Z80 (ZX Spectrum 48K via z88dk). ML-driven enemy AI trained in Python, distilled to fixed-point C. RAG tutor with structured LLM output for guided learning.

## Build

```bash
bash setup.sh          # verify toolchain, build z88dk, install Python deps, pull Ollama models, build vector index
make native            # gcc build for local testing
make wasm              # emscripten → .wasm
make spectrum          # z88dk → .tap
make test              # C tests + Python tests (24 tests)
make clean
```

## Run (learner's code)

```bash
bash scripts/play-native.sh    # build + run in terminal
bash scripts/play-wasm.sh      # build + serve at localhost:8080
bash scripts/play-spectrum.sh  # build + open .tap in Fuse
```

## Run (reference implementation)

```bash
bash reference/scripts/build.sh          # build all 3 targets
bash reference/scripts/test.sh           # C unit tests (24 tests)
bash reference/scripts/smoke.sh          # headless smoke test
bash reference/scripts/smoke.sh --watch  # smoke test with terminal rendering
bash reference/scripts/play-native.sh    # play reference game in terminal
```

## Study mode

```bash
bash scripts/tutor.sh          # ML tutor REPL (Ollama local, edit script for gateway)
bash scripts/builder.sh        # code generator — builds next phase step
make study             # tutor REPL via Makefile
make build-next        # builder via Makefile
make build-next DRY=1  # dry-run: show prompt stats, don't call LLM
```

### Tutor commands
- `/phase` — show current phase guidance
- `/switch <provider>` — switch LLM (ollama, claude-gw, glm-gw)
- `/debug` — toggle prompt stats display
- `/history`, `/clear` — conversation history
- `challenge me` — get a challenge question

### Prompt debugging
- `--dry-run` — show prompt stats + preview, don't call LLM
- `--dump-prompt` — write full prompt to `tutor/data/last_prompt.txt`
- `/debug` in REPL — toggle inline stats after each response

## Conventions

- **No floating point** in game code (`reference/src/`). Fixed-point only (8.8 or 16.16).
- **Platform code is separate.** `platform_*.c` files implement `platform.h`. Shared game logic never includes platform headers directly.
- **Train in Python, export to C.** `reference/train/` scripts output constants/thresholds. `reference/src/ai_*.c` files use those constants. No Python at runtime.
- **Tests for every module.** `reference/tests/` — C tests for game logic. `tests/` — Python tests for tutor.
- **Explainers with every milestone.** `explainers/` — ML concepts, C patterns, platform differences. See PRINCIPLES.md for the teaching test.
- **Structured LLM output.** Tutor uses `instructor` + `pydantic` for typed responses. Models in `tutor/models.py`.

## Study design

- **Reference first, exercises backward.** Build the complete game, strip features to create phase snapshots, design exercises from the diffs. Never guess forward.
- **Max 15 lines per step.** Each exercise introduces ~5–15 lines of new code. Local LLM (qwen3:8b) generates one step at a time.
- **Simple → Learn → Build.** Three tiers per phase. 67 exercises across 7 phases.
- **Phase snapshots are the answer key.** `reference/src_1/` through `reference/src_7/` — compilable milestones the learner builds toward.
- **Concept map tracks new ideas.** `CONCEPT-MAP.md` lists C/ML/math concepts introduced per phase.

## Project structure

```
reference/               — complete game (the "answer key")
  src/                   — full game source (= src_7)
  src_1/ .. src_7/       — compilable phase snapshots
  train/                 — training scripts (complete)
  train_4/ .. train_7/   — per-phase training script snapshots
  tests/
    test_game.c          — C unit tests (24 tests)
    smoke_test.c         — scripted playthrough (headless or --watch)
    platform_stub.c      — no-op platform for test builds
  scripts/               — build, test, smoke, play scripts
  phase1_exercises.md .. phase7_exercises.md — 67 exercises
  Makefile               — builds the reference game

tutor/
  provider.py            — multi-provider LLM (Ollama, Claude gateway, GLM gateway)
  models.py              — Pydantic response models (TutorResponse, BuilderResponse, etc.)
  corpus.py              — chunk + embed + cosine search over knowledge corpus
  repl.py            — study REPL with RAG + structured output
  builder.py         — code generator with compile-check + retry
  builder_prompts.py — per-phase build instructions
  prompts.py         — tutor system prompt + phase descriptions
  shell.py           — readline helpers
  debug.py           — prompt stats + dump
  gates.py           — compile gate, float check, platform isolation check

explainers/          — learning docs, updated with each phase
knowledge/           — ML reference corpus (classic_ml.md, ~31 chunks)
tests/               — Python tests for tutor
docs/                — progress, decisions
```

## Dependencies

- gcc or clang (native builds)
- Emscripten (`emcc`) — WASM target
- z88dk (`zcc`) — Z80/Spectrum target, built from source into `_tools/z88dk/` by `setup.sh`
- gmp (`brew install gmp`) — required by z88dk build
- Fuse (`brew install --cask fredm-fuse`) — ZX Spectrum emulator for testing `.tap` files
- Python 3.10+ with scikit-learn, numpy, pydantic, instructor, httpx, ollama — training + tutor
- Ollama (`brew install ollama`) — local LLM for tutor (optional, can use gateway)
- make

## Providers

Edit `PROVIDER` in `scripts/tutor.sh` / `scripts/builder.sh` to switch:
- `ollama` — local, needs Ollama + qwen3:8b
- `claude-gw` — Claude via API gateway, needs `GATEWAY_UK_KEY` in `.env`
- `glm-gw` — GLM via API gateway, needs `GATEWAY_UK_KEY` in `.env`

## Study mode

This is a `/study` project. Run `/study` at session start — it defines the loop:

```
NEXT.md (active sprint) → do the work → LOG.md (history) → PLAN.md (strip done) → NEXT.md (next scope)
```

The learner works through `reference/phase*_exercises.md`, building toward each phase snapshot. The builder LLM generates one step at a time (max 15 lines).

Key files:
- **NEXT.md** — what this session does
- **PLAN.md** — what's left (forward-looking only, done items move to log)
- **LOG.md** — what previous sessions did (newest first, highlights only)
- **PRINCIPLES.md** — non-negotiables

## Stand-alone

This project is designed to be copied out to its own repo. No dependencies on the parent cauldron repo — the knowledge corpus and all source is self-contained.
