# Log

## Project complete (2026-12-04)

7 phases, 67 exercises, 4 ML-driven enemy types, 3 build targets (native/WASM/Z80). RAG tutor and code builder both working end-to-end.

### Known rough edges (not blocking)

- Exercise 2.3 design: `game_update` calls `player_update` before step 2.4 creates the stub — linker error
- Builder prompt ~11K tokens, close to Ollama's 4K output budget — truncation on step 2.1
- Tutor `/phase` content quality with Ollama is off-topic for early phases

---

## Session: 2026-11-27 — Experience polish

### What we did

Ran both builder and tutor paths end-to-end, found and fixed 5 friction points, captured terminal screenshots.

### Process

1. **Learner Makefile** — `compile_check()` was building `reference/src/` not `src/`. Added `Makefile.learner` targeting the learner's code. Dropped `-Werror` for early phases where stubs are common.

2. **Next-step hint** — `_next_step_hint()` always said "Phase done". Now reads `find_current_step()` after ticking. Also fixed ordering: hint is computed after `tick_exercise`, not before.

3. **Tutor resilience** — `/phase` crashed with Ollama (structured output fails on small models). Switched all REPL calls to `call_provider_resilient`. Added `PhaseGuidance` and `ChallengeResponse` regex fallback extractors.

4. **Step-scoped builder prompt** — added `get_step_body()` to extract exercise checklist. Builder prompt now includes the specific step's tasks, not just the title. Stronger "ONLY this step" constraint.

5. **Fixed 12 test failures** from `call_provider` → `call_provider_resilient` rename. Swapped unregistered-model test from `ChallengeResponse` to `CompileResult`.

6. **Captured screenshots** — 3 terminal output captures in `docs/screenshots/`: builder steps 2.1 and 2.2, tutor REPL session with `/phase` and a fixed-point question.

### Remaining friction (noted, not fixed)

- Exercise 2.3 design issue: `game_update` calls `player_update` but step 2.4 creates the stub. Linker fails. Exercise design needs review.
- Builder prompt is ~11K tokens — close to Ollama's 4K output budget. File truncation observed on step 2.1.
- Tutor `/phase` content quality with Ollama is off-topic (mentions ML AI when phase 2 is game loop). Prompt or model quality issue.

## Session: 2026-11-26d — Pydantic explainer

### What we did

Wrote `explainers/pydantic.md` — captures what we learned about structured LLM output across steps 2-4.

### Process

1. **What pydantic does** — data validation library that defines response shapes as typed classes. 5 response models documented with field-to-consumer mapping table.

2. **How instructor works** — patches LLM clients (OpenAI, Anthropic, Ollama-via-OpenAI) to force JSON output matching the pydantic schema, with automatic retry on validation failure.

3. **Multi-provider behaviour** — documented the per-provider quirks: Ollama structured fails (token limit, raw is great), Claude/GLM structured works (raw empty due to thinking tokens). Table summarising sweet spots.

4. **Graceful degradation** — documented the `call_provider_resilient()` two-tier strategy: structured first, regex fallback second. Both paths return the same pydantic type.

5. **Fixed-point parallel** — drew the parallel between pydantic validating LLM output and gate checks validating C code: same pattern of define-shape → check-automatically → fail-fast → never-trust-input.

6. **Completes step 5 and the AI plan.** All 5 steps done.

## Session: 2026-11-26c — Tutor REPL exercise context

### What we did

Wired exercise/phase awareness into the tutor REPL — it now knows the current step, weights RAG toward phase concepts, and includes phase diffs in context.

### Process

1. **Exercise awareness** — REPL calls `find_current_step()` at startup, displays step in welcome banner, stores in state dict. `_phase_context()` now includes current step + phase concepts.

2. **Exercise-specific `/phase`** — `_generate_phase_guidance()` builds step-scoped prompt when a step is active, asks LLM to focus on the specific step rather than the whole phase.

3. **Concept-weighted RAG** — `_augment_query()` appends phase concept names to the search query so vector search is biased toward phase-relevant chunks.

4. **Phase diffs in prompt** — `_diff_block()` formats the consecutive diff (truncated to 2K chars) as a "What changed in this phase" section. Included in both `generate()` and `/phase` prompts.

5. **Made `read_phase_diff` public** — shared between builder.py and repl.py. No duplication.

6. **Tests** — 104 tests passing (20 new for REPL exercise context, RAG augmentation, diff formatting).

## Session: 2026-11-26b — Builder loop wiring

### What we did

Wired the builder to be exercise-aware — it now finds the current step, generates scoped code, compares against reference, and ticks exercises on success.

### Process

1. **Exercise-aware builder** — `build_step()` calls `find_current_step()` to get the current exercise, includes step title in RAG query, adds "generate ONLY this step" instruction. Returns early if all steps done.

2. **Phase context in prompt** — prompt now includes: learner's `src/`, reference snapshot `reference/src_{N}/`, consecutive phase diff, phase concepts from CONCEPT-MAP.md. Prompt heading renamed to "Learner's current source" for clarity.

3. **Checkpoint comparison** — `compare_checkpoint(phase)` diffs learner's `src/` against `reference/src_{N}/`. Reports matching, differing, missing, extra files. Called after successful compile.

4. **Exercise ticking** — `tick_exercise(phase, step)` marks `- [x]` in the exercise file within the target step's section only. Auto-ticks from `step_info` when no explicit step passed.

5. **CLI wiring** — `--exercise` flag in `__main__.py` auto-detects phase from current step. `make build-next` now uses `--exercise` by default.

6. **Tests** — 84 tests passing (12 new for checkpoint/tick, 10 new for exercise-aware prompts).

## Session: 2026-11-26 — Shared infrastructure + multi-provider resilience

### What we did

Built the shared infrastructure for the builder/tutor loop and made the provider system resilient across all three backends.

### Process

1. **Phase diffs** — `reference/scripts/gen-diffs.sh` generates 11 diff files (6 consecutive, 5 cumulative) between phase snapshots. Relative paths, reusable.

2. **Progress module** — `tutor/progress.py` with 4 functions: `find_current_step`, `get_phase_progress`, `get_phase_concepts`, `get_concepts_up_to`. 18 tests. Parses exercise checkboxes and CONCEPT-MAP.md tables.

3. **Provider resilience** — `tutor/fallback.py` with regex extractors for `BuilderResponse` and `TutorResponse`. `call_provider_resilient()` tries structured output via instructor, falls back to raw text + regex on failure. 21 tests.

4. **Live provider testing** against all three backends:
   - Ollama qwen3:8b: raw output excellent (4 tagged code blocks), structured fails (token limit), fallback handles it
   - Claude Sonnet 5: structured works, raw empty (thinking block consumes budget)
   - GLM 5.3 Flash: structured works, raw empty (reasoning consumes budget)

5. **Fixed Claude response parsing** — Sonnet 5 returns `thinking` blocks before `text` blocks. Updated `_call_claude_raw()` to find first `type: "text"` entry.

6. **Moved config to .env** — gateway URLs and model names no longer hardcoded. Added `.env.example` with placeholder URLs.

7. **Prompt size budget** — measured per-component: prompts grow from ~4.5K tokens (phase 2) to ~9.2K (phase 7). Set per-provider `PROVIDER_MAX_TOKENS` (ollama: 4096, gateways: 16384 for thinking overhead).

8. **Test suite** — 63 Python tests all passing.

---

## Session: 2026-11-25 — Reference build + backward design

### What we did

Built the complete game as a reference implementation, then worked backward to create discrete learning steps. Follows the beepers project pattern: build the answer key first, then design exercises from the diffs.

### Process

1. **Separated three plans** — AI-PLAN.md (how we work with AI tools), BUILD-PLAN.md (what gets built), study plan (learner exercises, designed last).

2. **Built all phases in one pass** using 5 parallel sonnet agents:
   - Phase 2: game loop, player physics, rendering, input, platform layers
   - Phase 3: bullet, collision, enemy spawning, score/lives
   - Phase 4: decision tree grunt AI + training script
   - Phase 5: linear regression bomber AI + training script
   - Phase 6: k-means scout AI + training script
   - Phase 7: boosted ensemble dragon AI + training script

3. **Code review** found 5 bugs: dragon one-hit kill, lives uint8_t underflow, shared scout patrol index, ceiling gravity accumulation, bomber feature mismatch. All fixed.

4. **Added tests** — 24 C unit tests (player, bullet, collision, spawn, AI behaviour) + platform stub + smoke test (headless or `--watch` mode). 48 total tests with existing Python tests.

5. **Restructured** — moved game code into `reference/` (the answer key), scripts into `scripts/` and `reference/scripts/`.

6. **Stripped backward** to create 7 compilable phase snapshots (`src_1/` through `src_7/`). Each compiles on all 3 targets. Used 3 parallel agents for ML phases, did structural phases by hand.

7. **Wrote study plan** using 6 parallel agents — one per phase transition. Each produced an exercise file (Simple → Learn → Build) and an explainer. Then refined phases 2 and 3 to keep each step under 15 lines of code for local LLM generation.

8. **Updated docs** — added study design principles, updated README/CLAUDE.md, designed `/learn` skill (8-step exercise runner modelled on beepers).

---

## Earlier sessions — Tutor + builder infrastructure

### What we did

Built the RAG tutor and code generator that will drive the study experience. Local LLM talks to a knowledge corpus, generates structured responses, and outputs compilable C.

### Process

1. **Tutor REPL** — multi-provider LLM caller (Ollama local, Claude gateway, GLM gateway), RAG over `knowledge/classic_ml.md` (~31 chunks), structured output via `instructor` + `pydantic`.

2. **Builder** — reads current `src/`, retrieves relevant knowledge via RAG, generates C code with path-tagged fences, extracts and writes files, compile-checks with `make native`, retries up to 2x on failure feeding errors back.

3. **Prompt debugging** — `--dry-run` (stats only), `--dump-prompt` (write full prompt to file), `/debug` toggle in REPL.

4. **Quality gates** — no-floats scanner for generated C, platform isolation checker (no `platform_*.h` in shared code), compile gate wrapper.

5. **Knowledge corpus** — `knowledge/classic_ml.md` (1733 lines, 31 chunks covering decision trees, regression, clustering, boosting, fixed-point, Z80 inference). Embedded with `nomic-embed-text`, cosine search.

6. **Phase 1 — toolchain** — `setup.sh`, `Makefile` (native/wasm/spectrum/test targets), `platform.h` abstraction, hello world on all 3 targets.

7. **Tests** — 24 Python tests covering corpus chunking, provider config, pydantic models, prompt assembly, gates.