# Principles

## Voice and audience

Written for someone who knows C but is new to ML. Explain ML concepts from scratch. No need to map C patterns to other languages.

## Non-negotiables

1. **One codebase, two targets.** The game logic compiles to both WASM and Z80 from the same C source. Platform-specific code (screen, input, sound) lives in separate files behind a clean interface.
2. **Train in Python, distil to C.** ML models are trained with scikit-learn (or numpy), then the learned parameters (weights, thresholds, centroids) are exported as C constants. The C code implements inference only — no training at runtime.
3. **Fixed-point everywhere.** No floating point in the C game code. Z80 has no FPU, WASM float is slow on small targets. Use 8.8 or 16.16 fixed-point. The Python trainers output quantised values.
4. **Understand before optimise.** Get it working in plain C first. Optimise for Z80/WASM constraints only after it runs correctly on both targets.
5. **Document as you build.** Every milestone updates explainers alongside code. The teaching test: could someone read the explainer cold and understand what was built?
6. **Reproducible from clone.** `bash setup.sh && make test` works on a fresh machine. Every dependency is in a file.

## Study design

7. **Reference first, exercises backward.** Build the complete working code, then strip features phase by phase to create compilable snapshots. Design exercises from the diffs between phases — not by guessing forward.
8. **Max 15 lines per step.** Each exercise step introduces ~5–15 lines of new code. Small enough for a local LLM (qwen3:8b) to generate in one shot, and for the learner to understand in one sitting.
9. **Simple → Learn → Build.** Each phase follows three tiers: Simple (bare minimum, make it work), Learn (understand why, vary parameters), Build (complete module, compare against reference).
10. **Phase snapshots are the answer key.** `reference/src_1/` through `reference/src_7/` are compilable milestones. The learner can peek ahead or compare their work at any point.

## What good looks like

- A decision tree in C is 15 lines of if/else. Not a framework.
- Fixed-point multiply is one function, documented with the math.
- The Spectrum version and WASM version play the same game with the same AI.
- Each explainer has "In practice" examples showing how the ML concept maps to game behaviour.
- Each exercise step is one concept, one compilable change.

## What to avoid

- Over-engineering: no abstraction layers, no plugin systems, no config files. This is a learning project.
- Floating point in game code. Ever.
- Platform-specific logic leaking into the shared core.
- Docs that describe what the code does instead of why it works that way.
- Exercise steps that require more than 15 lines of new code — split them.
