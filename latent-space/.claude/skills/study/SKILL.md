---
name: study
description: "Study mode — corpus, build, test, document, commit. Session loop with NEXT.md → LOG.md cycle."
---

# /study — Session Loop

Study mode for latent-space. Every session follows the same cycle. The key rule: **NEXT.md is the active sprint, LOG.md is the history. Plans stay forward-looking.**

## Starting a session

1. **Read NEXT.md.** That's what this session does.
2. **Read PLAN.md.** Know what's coming after this session.
3. **Scope check.** If NEXT.md has more than fits in the session, say so. Agree a target.
4. **Identify parallel work.** Sections in NEXT.md that don't depend on each other run as parallel sonnet agents.

## Agents

Spawn sonnet agents for independent work. This is the default — don't do work yourself that an agent could do in parallel.

- Always pass `model: "sonnet"`
- Directive prompts only ("read this file, write this entry") — no context dumps
- Tell each agent to tick `[x]` in NEXT.md when done
- Group independent tasks (e.g. "write 5 corpus entries" + "update quiz structure" = parallel)
- Chain dependent tasks (e.g. "build corpus" then "run gap analysis")
- Each agent: implement → test → commit → tick

### Examples of parallel work

- Writing multiple corpus entries (one agent per batch)
- Adding domain tags + writing explainers (independent files)
- Quiz structure changes + corpus growth (different directories)

### Must be sequential

- Anything that reads `graph.json` must wait for `npm run build`
- Gap analysis must run after corpus changes are committed
- Deploy must run after build

## The loop (per step)

```
Implement → Test → Commit → Tick
```

1. **Implement** — one step only. TypeScript, functional style.
2. **Test** — `npm run build` succeeds. Graph renders correctly. Gap analysis runs clean.
3. **Commit** — code + corpus entries in one commit. Conventional commits format.
4. **Tick** — mark `[x]` in NEXT.md.

## Corpus work

When adding or updating corpus entries:
- `npm run build` — verify graph.json is valid, node/edge counts are correct
- `npm run gaps` — check the gap report improved (fewer gaps, fewer orphans)
- New concepts must have correct `requires`/`relates` edges to existing entries
- Domain tags (`games`, `music`, `foundations`, `deployment`) on every entry

## Ending a session

1. **Tick completed items** in NEXT.md.
2. **Move done work to LOG.md** — add a new entry at the top. Highlights only, numbered steps.
3. **Strip done items from PLAN.md** — plans stay forward-looking.
4. **Update NEXT.md** — replace completed items with the next session's scope (from PLAN.md).
5. **Run `npm run gaps`** — record the gap analysis summary in LOG.md.
6. **Commit docs** as a separate commit.

## Gate checks

1. `npm run build` — produces valid `graph.json`
2. `npm run gaps` — runs without errors
3. No broken edges (all `requires`/`relates` targets exist as node IDs)

## When to push back

- More than fits in the session → propose a target
- Corpus entry needs sources we don't have → run `npm run search` first
- LLM condensing unavailable (no gateway key) → write entries manually

## Relationship to other files

| File | Role |
|------|------|
| NEXT.md | Active sprint — what this session does |
| PLAN.md | Forward-looking — what's left after this session |
| LOG.md | History — what previous sessions did (newest first) |
| CLAUDE.md | Project conventions, content sources, pipeline docs |
| `corpus/` | The knowledge base — concepts and timeline entries |
| `scripts/` | Pipeline scripts — search, condense, gaps, update |
| `explainers/` | Reusable concept explainers grounded in this project |
