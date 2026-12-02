---
name: study
description: "Study mode — plan, build, test, document, commit. Session loop with NEXT.md → LOG.md cycle."
---

# /study — Session Loop

Study mode for akesi. Every session follows the same cycle. The key rule: **NEXT.md is the active sprint, LOG.md is the history. Plans stay forward-looking.**

## Starting a session

1. **Read PRINCIPLES.md.** Voice, audience, non-negotiables.
2. **Read NEXT.md.** That's what this session does.
3. **Scope check.** If NEXT.md has more than fits in the session, say so. Agree a target.
4. **Read PLAN.md.** Know what's coming after this session.

## The loop (per step)

```
Review → Implement → Test → Commit → Tick
```

1. **Review** — Before writing code: does this step need a new dependency? Can it be tested? What concepts does it introduce?
2. **Implement** — One step only. Max 15 lines of new code per exercise step.
3. **Test** — `make test` passes. `make smoke` passes. Gate checks (no floats, platform isolation).
4. **Commit** — Code + tests in one commit. Conventional commits format.
5. **Tick** — Mark `[x]` in NEXT.md (or the exercise file if running exercises).

## Ending a session

1. **Tick completed items** in NEXT.md.
2. **Move done work to LOG.md** — add a new entry at the top. Highlights only, numbered steps. The code is the detail.
3. **Strip done items from PLAN.md** — plans stay forward-looking.
4. **Update NEXT.md** — replace completed items with the next session's scope (pulled from PLAN.md).
5. **Update memory** if anything changed about the project shape.
6. **Commit docs** as a separate commit.

## Gate checks (every phase boundary)

1. `make native` / `make wasm` / `make spectrum` — all compile
2. No floats in game code
3. No `platform_*.h` in shared code
4. `make test` passes

## When to push back

- More than fits in the session → propose a target
- A step needs a tool that isn't scripted → script it first
- Plan is missing or stale → update before coding

## Relationship to other files

| File | Role |
|------|------|
| NEXT.md | Active sprint — what this session does |
| PLAN.md | Forward-looking — what's left after this session |
| LOG.md | History — what previous sessions did (newest first) |
| PRINCIPLES.md | Non-negotiables — voice, audience, rules |
| CONCEPT-MAP.md | What concepts each phase introduces |
| `reference/phase*_exercises.md` | Exercise steps for the learner |
