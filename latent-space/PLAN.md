# Latent Space — Roadmap

## Phase 1: Foundation ✅

- [x] Corpus structure — `concepts/` and `timeline/` with YAML frontmatter
- [x] Build script — reads frontmatter, generates `graph.json`
- [x] Interactive tree — D3 force graph with zoom, drag, click-to-detail
- [x] Timeline view — chronological feed of all nodes
- [x] Quiz engine — multiple-choice per concept, localStorage progress
- [x] Deploy script — copies `dist/` to music repo
- [x] Node status colouring (green=solid, amber=learning, red=gap, purple=timeline)

## Phase 2: Corpus Pipeline + Expansion ✅

- [x] Corpus pipeline — search, fetch, condense, gap analysis scripts
- [x] Domain tags (games, music, foundations, deployment)
- [x] Gap analysis — reusable vs project-specific orphan classification
- [x] Explainer/docs reorganisation across games and music repos
- [x] CLAUDE.md files for both repos documenting conventions
- [x] Latent-space explainers (knowledge graphs, corpus design, spaced repetition)

## Phase 3: Quiz + Corpus Growth ✅

- [x] Externalised quiz to `corpus/quiz/` — difficulty tiers, status tracking
- [x] Concept mastery — 3-correct threshold, progress bar, detail panel
- [x] Domain coverage expanded across games, music, deployment

## Phase 4: Graph Intelligence ✅

- [x] Graph metrics — degree, clustering, betweenness centrality (`npm run metrics`)
- [x] Prerequisite chain analysis — longest path, study order
- [x] Community detection — spectral + embedding clustering
- [x] Export for PyTorch Geometric (`npm run export`)

## Phase 5: GNN Experiments ✅

- [x] Node embedding — GCN autoencoder, 16-dim, t-SNE visualisation
- [x] Link prediction — predicted missing edges, 6 confirmed and added to corpus
- [x] Node classification — foundations F1=0.87, minority domains need scale
- [x] Study path recommender — embedding + prerequisite dual strategy
- [x] Comparison report — before/after corpus expansion (`gnn/COMPARISON.md`)

## Phase 6: Game Mechanics ✅

- [x] Exploration mode — text-adventure navigation with quiz gates
- [x] Spaced repetition — expanding intervals, review filter, due-for-review highlights
- [x] Challenge mode — 60s timed quiz with streak scoring

## Phase 7: Polish + Deploy ✅

- [x] Responsive layout + keyboard navigation
- [x] Search/filter across concepts
- [x] "What's new" view — date-range filtering, recent additions
- [x] Progress export — downloadable markdown report
- [x] Unified GitHub Pages workflow (JupyterLite + Latent Space)

## Future

- [ ] Grow corpus to 200+ nodes — improves GNN minority domain classification
- [ ] Text features for classification — encode titles/summaries as embeddings
- [ ] Temporal GNN — predict "what comes next" from date ordering
