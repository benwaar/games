# CLAUDE.md — Games AI Lab

## Projects

| Project | What | Status |
|---------|------|--------|
| [lipu](lipu/) | Card game AI — RL, distillation, Flutter/WASM/Z80 | ✅ |
| [akesi](akesi/) | Arena shooter — decision trees, boosting, C/WASM/Z80 | ✅ |
| [latent-space](latent-space/) | AI knowledge explorer — corpus, graph, quiz | ✅ |

## Folder conventions

```
<project>/
  explainers/   — reusable concept explanations (map to latent-space corpus entries)
  docs/         — project-specific walkthroughs, phase guides, reference cards
  src/          — source code
explainers/     — shared ML foundations (used across all projects)
```

**Explainers vs docs:** explainers teach a technique through project code — they're reusable and each should map to a corpus concept in latent-space. Docs are project-specific narratives (phase walkthroughs, architecture decisions, reference cards) that only make sense in context.

## Latent-space corpus

The knowledge corpus in `latent-space/corpus/` tracks AI/ML concepts and timeline milestones. It cross-references explainers from this repo and the [music repo](../music/).

- `npm run gaps` (in latent-space/) — shows which concepts have explainers and which don't
- When adding an explainer, check if a matching corpus concept exists; create one if not
- When adding a corpus concept, check if an explainer already covers it somewhere
- Domain tags (`games`, `music`, `foundations`, `deployment`) enable filtered views

## Sibling repos

- [music](../music/) — audio/music ML projects (signal-hunt, chant, beepers, drift). Same explainer/docs convention. Explainers feed into latent-space gap analysis.
