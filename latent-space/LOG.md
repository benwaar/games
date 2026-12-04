# Session Log

## Project complete (2026-12-04)

7 phases complete. 64 nodes (46 concepts, 18 timeline), 131 edges, 5 views, GNN study done, deployed to GitHub Pages.

### Future ideas

- Grow corpus to 200+ nodes — improves GNN minority domain classification
- Text features for classification — encode titles/summaries as embeddings
- Temporal GNN — predict "what comes next" from date ordering

---

## Session 10 — UI polish, GNN text features, evidence-based mastery (2026-12-04)

Branch: `feature/no-ticket-latent-space-improvements`

### Highlights

1. **Shared right panel** — detail box moved from overlay to persistent right pane, reused across tree, timeline, and explore views. Timeline entries now clickable. Explore quiz gate renders in the shared panel.
2. **Mobile responsive** — panel overlays full-screen on small viewports, auto-dismisses on view switches.
3. **GNN text features** — TF-IDF + TruncatedSVD (32 dims) on title+summary. Classification F1: foundations 0.87→0.96, music 0.00→0.71. Class-weighted loss (sqrt inverse frequency, capped 3.0) prevents majority-class collapse.
4. **Evidence-based solid status** — solid (green) is now automatic: requires explainers from 2+ distinct projects. Removed all manual `status:` overrides from corpus frontmatter. Detail panel shows reason text ("Applied in music/bloom, music/prism, tpp").
5. **Status merge fix** — quiz progress can only promote nodes, never demote (takes max of quiz vs corpus status).

### Stats

- 64 nodes (46 concepts, 18 timeline), 131 edges
- 5 solid (green): agents, cnn, evaluation, mel-spectrograms, training-loop
- 22 applied, 19 learning, 18 timeline
- GNN: 41-dim features (9 structural + 32 text), music cluster purity 100%

## Session 9 — Final Tidy + Deploy Setup (2026-12-02)

Branch: `feature/no-ticket-latent-space`

### Highlights

1. Fixed duplicate `gan` ID — timeline entry renamed to `gan-paper`.
2. Expanded domain tags across 16 concept files based on actual project usage. Games: 6→15, music: 6→27, deployment: 6 (unchanged).
3. Re-ran classifier — minority domains still F1=0.00 at 61 nodes. Expected: domains overlap topologically, need text features or 200+ nodes.
4. Updated GNN comparison report with findings: what's useful now (t-SNE study guide, link prediction QA, recommender) vs what needs scale (classification).
5. Unified GitHub Pages workflow — `deploy-pages.yml` builds JupyterLite + Latent Space into single `_site/`. Latent Space at `/latent-space/`.

### Final stats

- 61 nodes (43 concepts, 18 timeline), 123 edges
- 132 quiz questions across 43 concepts (54 beginner, 59 intermediate, 19 advanced)
- 56 explainers across all repos
- Domain coverage: foundations 31, music 27, games 15, deployment 6
- 5 views: Tree, Timeline, Quiz, Explore, Challenge
- Features: search, keyboard nav, responsive, spaced repetition, mastery, progress export
- GNN: embeddings, link prediction, classification, community detection, recommender
- Deploy: GitHub Pages via unified workflow (pending merge to main)

## Session 8 — Full Repo Integration + Re-analysis (2026-12-02)

Branch: `feature/no-ticket-latent-space`

### Highlights

1. Music repo updated with bloom + prism snapshots — gap analysis now sees 56 explainers (was 29).
2. 8 new corpus concepts from bloom/prism orphans: Griffin-Lim, pix2pix, U-Net, latent spaces, VAE, GRU, t-SNE, CycleGAN.
3. Improved orphan classifier — corpus-concept-aware matching instead of aggressive title patterns.
4. Graph: 61 nodes (43 concepts, 18 timeline), 123 edges, 132 quiz questions.
5. GNN re-run results:
   - Generative concepts now cluster together (GAN/CycleGAN/pix2pix/VAE) — new structure emerged
   - Music 100% in one t-SNE quadrant, deployment 100% in another
   - Foundations F1 improved 0.84 → 0.87; minority still F1=0.00 (need more non-foundations nodes)
   - Val AUC peaked 0.92 (model learning more); test AUC dropped to 0.28 (harder negatives)
   - Spectral k=6 now best community detector (ARI=0.091), isolates sequence + GAN clusters
6. Comparison report at `gnn/COMPARISON.md`.
7. Duplicate `gan` ID flagged (concept + timeline share it) — fix next session.

### Stats at session end

- 61 nodes, 123 edges, 132 quiz questions, 56 explainers across all repos
- Domain coverage: foundations 26, games 6, music 6, deployment 6

## Session 7 — Polish (2026-12-02)

Branch: `feature/no-ticket-latent-space`

### Highlights

1. Responsive layout — media queries for 320px (mobile), 768px (tablet), 1024px+ (desktop). Nav scrolls horizontally on mobile.
2. Keyboard navigation — keys 1-5 switch views, Escape returns to Tree. Hint bar at bottom.
3. Concept search — filters across all views: dims graph nodes, hides timeline entries, filters quiz pool, hides explore connections.
4. Timeline "What's new" — date-range filter (30d/90d/1y/custom) + recent highlights section with NEW badges.
5. Progress export — downloadable markdown report with solid/learning/gap breakdown, quiz stats, suggested next concepts, due-for-review list.
6. XP system dropped from plan — unnecessary complexity.

### Stats at session end

- 53 nodes, 113 edges, 116 quiz questions
- 5 views + Export + Search + Keyboard nav
- Responsive down to 320px
- Phase 7 (polish) nearly complete — deploy is the remaining item

## Session 6 — Game Polish + Spaced Repetition (2026-12-02)

Branch: `feature/no-ticket-latent-space`

### Highlights

1. Spaced repetition — timestamps, expanding intervals (1→3→7→14→30→60 days), "Review" filter in quiz, amber clock highlights in explore for due concepts.
2. Challenge mode — 60s timed quiz, streak counter, auto-advance, high score in localStorage. 5th nav button.
3. Concept mastery — 3-correct threshold for `solid`, progress bar in explore cards, mastery line in graph detail panel.
4. Corpus maintenance — link-prediction quiz (3 questions), 6 GNN-predicted edges added (out of 20 reviewed).
5. Graph: 53 nodes, 113 edges (up from 107). Quiz: 116 questions across 35 concepts.
6. Five views working: Tree, Timeline, Quiz, Explore, Challenge.

### Stats at session end

- 53 nodes, 113 edges, 116 quiz questions
- 5 interactive views
- Spaced repetition with expanding intervals
- Challenge mode with streak scoring

## Session 5 — GNN Round 2 + Game Mechanics (2026-12-02)

Branch: `feature/no-ticket-latent-space`

### Highlights

1. Node classification — GCN predicts domain tags from structure alone. Foundations F1=0.84 (majority class), minority domains too sparse for topology. Expected on 52 nodes.
2. Study path recommender (`npm run recommend`) — dual strategy: embedding nearest neighbour + prerequisite unlocking. Both agree on key recommendations.
3. Community detection — spectral clustering (ARI=0.098) slightly beats embedding k-means. Foundations dominance means minority domains are topologically interleaved.
4. Explore mode — text-adventure graph navigation with quiz gates. Start at Neural Networks, answer questions to unlock connections, track visited concepts. Tested in browser — works.

### Stats at session end

- 53 nodes, 107 edges
- 113 quiz questions across 34 concepts
- GNN artefacts: embeddings, link predictions, classification results, community plots
- 4 views: Tree, Timeline, Quiz, Explore

## Session 4 — GNN Experiments (2026-12-02)

Branch: `feature/no-ticket-latent-space`

### Highlights

1. PyG environment set up — torch, torch-geometric, data loader verified (52 nodes, 9 features each).
2. GCN node embeddings (2-layer, 16-dim) — trained autoencoder, saved `embeddings.pt` and t-SNE plot.
3. t-SNE reveals structure: deployment nodes cluster 100%, games 67%, RNN/sequence family groups, LLM timeline lines up.
4. Link prediction — GCN encoder + inner product decoder. AUC 0.47 (expected for tiny graph), but top predictions are conceptually coherent (LLM→neural-networks, seq2seq connections).
5. Top 20 predicted missing edges saved to `predicted_edges.json`.
6. Connected all 9 isolated nodes — added `requires`/`relates` edges to frontmatter.
7. Fixed `build.ts` bug — `relates` on concept files was silently ignored, only worked for timeline entries. Fix alone added 8 extra edges.
8. GNN explainers: node-embedding.md, link-prediction.md. New corpus concept: link-prediction.
9. 53 nodes (35 concepts, 18 timeline), 107 edges, 0 isolated nodes.

### Stats at session end

- 53 nodes, 107 edges, density 0.039, 1 connected component
- Neural Networks: degree 33, betweenness 0.72 — still the critical hub
- 113 quiz questions across 34 concepts
- GNN artefacts: embeddings.pt (52x16), embeddings_tsne.png, predicted_edges.json

## Session 3 — Graph Intelligence (2026-12-02)

Branch: `feature/no-ticket-latent-space`

### Highlights

1. Graph metrics script (`npm run metrics`) — degree, clustering coefficient, betweenness centrality, prerequisite chain analysis, suggested study order.
2. Neural Networks is the critical hub — 30 concepts depend on it, betweenness 0.72.
3. Longest prerequisite chain (6 steps): Neural Networks → Embeddings → Attention → Transformers → LLMs → AI Agents.
4. 9 isolated nodes identified (degree 1) — need more edges.
5. PyTorch Geometric export (`npm run export`) — edges.csv, nodes.csv, node_map.json. Ready for GNN experiments.
6. Quiz coverage complete — 113 questions across all 34 concepts (45 beginner, 50 intermediate, 18 advanced).
7. 8 more corpus concepts from orphan promotions + domain gap fills.

### Stats at session end

- 52 nodes (34 concepts, 18 timeline), 94 edges
- 113 quiz questions across 34 concepts
- PyG export: edges.csv (94 rows), nodes.csv (52 rows), node_map.json
- Graph density: 0.035, avg clustering: 0.42, 1 connected component

## Session 2 — Quiz Refactor + Corpus Growth (2026-12-02)

Branch: `feature/no-ticket-latent-space`

### Highlights

1. Externalised quiz to `corpus/quiz/` — 22 JSON files, 77 questions (29 beginner, 30 intermediate, 18 advanced).
2. Build script now bundles `dist/quiz.json` alongside `graph.json`.
3. Quiz loads from JSON, difficulty filter buttons, difficulty badge per question.
4. Status tracking — quiz performance drives `gap` → `learning` → `solid` via localStorage.
5. 8 new corpus concepts: training-loop, evaluation, real-time-inference, feature-engineering, batch-processing, wasm-deployment, model-serving, game-trees.
6. Corpus: 52 nodes (34 concepts, 18 timeline), 94 edges.
7. Tested locally — graph renders all 52 nodes, quiz works with difficulty filtering.
8. Study skill added for latent-space with parallel agent pattern.
9. Deploy moved to final phase — not ready for public yet.

### Gap analysis at session end

- 52 entries (34 concepts, 18 timeline), 94 edges
- 77 quiz questions across 22 concepts
- Domain coverage improved: games and deployment filled out

## Session 1 — Corpus Pipeline + Knowledge Organisation (2026-12-02)

Branch: `feature/no-ticket-latent-space`

### Highlights

1. Renamed utala → lipu, flattened `utala/kaos9/` → `lipu/`. Original rules docs kept in repo root as inspiration.
2. Added akesi project to games repo. Updated root README with all three projects.
3. Cleaned up root `.gitignore` — removed stale entries for projects that don't exist here.
4. Built corpus pipeline — four TypeScript scripts (`search`, `condense`, `gap-analysis`, `update`) with shared lib modules for sources, fetch, corpus parsing, explainer scanning, and LLM condensing via Claude gateway.
5. Expanded corpus from 11 → 44 entries (26 concepts, 18 timeline), 80 edges. Timeline covers 1986–2025: backpropagation through GPT-4.
6. Added domain tags (`games`, `music`, `foundations`, `deployment`) to all entries.
7. Created 8 corpus concepts from reusable orphan explainers (distillation, mel-spectrograms, LoRA, browser inference, sequence modelling, data augmentation, quantisation, loss functions).
8. Reorganised explainers vs docs across games and music repos — project-specific walkthroughs moved to `docs/`, reusable concept explanations stay in `explainers/`.
9. Wrote 3 akesi explainers (fixed-point arithmetic, feature engineering for game AI, model export Python→C).
10. Wrote 3 latent-space explainers (knowledge graphs, corpus design, spaced repetition).
11. Created root `CLAUDE.md` for both games and music repos documenting folder conventions and corpus workflow.
12. Reframed latent-space as a GNN study project — the corpus graph is the dataset for studying graph neural networks.
13. Same explainer/docs moves applied to sibling repos (chant, beepers).

### Gap analysis at session end

- 44 entries (26 concepts, 18 timeline), 80 edges
- 29 explainers across all repos
- 2/26 concepts solid, 19 without explainers, 21 reusable orphans, 1 project-specific
- Domain coverage: foundations 20, music 5, games 4, deployment 3
