# Latent Space

A knowledge graph that grows into a Graph Neural Network study. Built as an interactive static site — explore AI/ML concepts, test understanding with quizzes, and eventually train GNNs on the graph itself.

## The idea

The corpus is a hand-built knowledge graph of AI/ML concepts and milestones. Each concept has prerequisites (`requires`) and associations (`relates`), forming a directed graph. This serves three purposes:

1. **Learn the landscape** — the interactive graph shows how concepts connect, what depends on what, and where the gaps are
2. **Test understanding** — the quiz view uses active recall to check and reinforce knowledge
3. **Build toward GNNs** — the corpus graph is the dataset for studying graph neural networks: link prediction, node classification, learned embeddings, study-path recommendation

The graph visualisation (D3 force layout) is the first step — something tangible to show and use. The real study is what comes next: training GNNs on the graph to predict missing edges, cluster concepts, and recommend what to learn next.

## Three layers

| Layer | What | Purpose |
|-------|------|---------|
| **Corpus** | Markdown files with YAML frontmatter | The knowledge base — concepts, timeline, sources |
| **Game** | Interactive graph, timeline, quiz | Explore and test understanding |
| **Study** | GNN experiments on the corpus graph | Learn graph neural networks hands-on |

## Current state

- **44 entries** (26 concepts, 18 timeline), **80 edges**
- Domain tags: `games`, `music`, `foundations`, `deployment`
- Corpus pipeline: search → curate → fetch → condense → gap analysis
- Gap analysis cross-references explainers across games and music repos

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

### Adding knowledge manually

1. Add a markdown file to `corpus/concepts/` or `corpus/timeline/`
2. Set the frontmatter (id, title, date, tags, requires/relates, status, summary)
3. Write the body
4. `npm run build` → rebuilds `graph.json`
5. `npm run deploy` → pushes to GitHub Pages

## Stack

- TypeScript (build scripts via tsx)
- D3.js v7 (force graph, loaded via CDN)
- Static HTML/CSS/JS (no framework, no bundler)
- GitHub Pages (via music repo `docs/latent-space/`)
- Future: PyTorch Geometric for GNN experiments

## Sibling projects

| Project | Relationship |
|---------|-------------|
| [lipu](../lipu/) | RL, distillation — explainers feed gap analysis |
| [akesi](../akesi/) | Decision trees, boosting, classic ML — explainers feed gap analysis |
| [shared explainers](../explainers/) | Python, PyTorch, training fundamentals |
| music (GitHub Pages host) | signal-hunt/chant/beepers explainers |
