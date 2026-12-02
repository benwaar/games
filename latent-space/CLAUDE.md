# Latent Space — CLAUDE.md

## Project

Interactive AI/ML knowledge explorer — concept graph, timeline, quiz game. Personal learning tool, deployed as a static site via GitHub Pages. The corpus of markdown files is the source of truth; everything else is generated.

## Stack

- TypeScript (build script via tsx)
- D3.js v7 (force graph, CDN)
- Static HTML/CSS/JS (no framework, no bundler)
- Node 20+, npm

## Conventions

- Corpus files use YAML frontmatter (id, title, date, tags, requires/relates, status, summary)
- Mastery levels (0-3): `gap` (0, untouched), `learning` (1, started studying), `applied` (2, used in a project), `solid` (3, documented + quizzed + confident)
- Mastery is inferred from evidence: corpus body, explainers, quizzes — not just the `status` field in frontmatter
- Build: `npm run build` — generates `dist/graph.json` + copies static files
- Deploy: `npm run deploy` — builds then copies `dist/` to music repo for GitHub Pages
- No server-side code — everything runs in the browser
- Quiz progress stored in `localStorage`

## Content sources

Latent Space consumes explainers from across two repos. It doesn't own explainers — it links to them.

```
games repo (this repo)
  explainers/              — shared ML foundations (python, pytorch, train/val/test, RL)
  lipu/explainers/         — RL-specific (agent progression, distillation, state encoding)
  akesi/explainers/        — classic ML (decision trees, k-means, boosting, regression)

music repo (sibling)
  signal-hunt/explainers/  — audio ML (mel-spectrograms, chord detection, browser inference)
  chant/explainers/        — synthesis
  beepers/explainers/      — chip audio
  drift/docs/explainers/   — diffusion
```

When adding a corpus concept, check whether an explainer already exists in one of these locations. Link to it rather than duplicating content. New explainers go in the project they belong to, not in the corpus.

## Structure

```
corpus/
  concepts/     — timeless AI/ML concepts (one .md per concept)
  timeline/     — dated developments and milestones
sources/        — curated source lists per topic (JSON, git-tracked)
scripts/
  search.ts           — topic discovery via DuckDuckGo
  fetch-and-condense.ts — fetch sources, condense via LLM
  gap-analysis.ts     — compare corpus vs explainers across repos
  update.ts           — refresh stale entries
  lib/                — shared modules (corpus, sources, fetch, explainers, llm)
src/
  build.ts      — reads corpus frontmatter, generates graph.json
  index.html    — single-page app (tree, timeline, quiz views)
  styles.css    — dark theme, responsive
dist/           — build output (gitignored except graph.json)
deploy.sh       — copies dist/ to music repo docs/latent-space/
```

## Corpus pipeline

```
search → curate → fetch → condense → build → gap analysis
```

| Command | What it does |
|---------|-------------|
| `npm run search -- "topic"` | Search DuckDuckGo, pick sources, save to `sources/<slug>.json` |
| `npm run condense -- <slug>` | Fetch sources, condense via Claude gateway, write corpus entry |
| `npm run build` | Regenerate `dist/graph.json` from corpus |
| `npm run gaps` | Compare corpus vs explainers, report coverage and staleness |
| `npm run update -- <slug>` | Re-search and re-condense an existing entry |
| `npm run update -- --stale 90` | List entries older than N days |

Requires: `ddgr` (search), `pandoc` (HTML→markdown), Claude gateway (condensing — set `GATEWAY_UK_KEY` and `CLAUDE_GW_URL` in `.env`).

## Session workflow

- Check NEXT.md for current tasks
- Tick `[x]` as steps are completed
- After session: update PLAN.md, write next NEXT.md

## Multi-agent pattern

This project uses parallel sonnet agents for independent tasks. When spawning agents:
- Always pass `model: "sonnet"`
- Point agents at NEXT.md so they can tick checkboxes
- Group independent work (e.g. "fix build" and "add quiz questions" can run in parallel)
- Sequential work (e.g. "fix graph" then "deploy") must be chained
