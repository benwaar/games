# Knowledge Graphs — From Corpus to Interactive Map

Latent Space turns a directory of markdown files into a force-directed graph. Each file is a node. The `requires` and `relates` fields in the frontmatter are edges. D3.js does the layout.

---

## How it works

The build step reads every `.md` file in `corpus/concepts/` and `corpus/timeline/`, extracts YAML frontmatter, and writes `graph.json` — a flat list of nodes and edges. The browser loads this JSON and D3's force simulation positions everything.

**Nodes** carry metadata: id, title, status, tags, type (concept or timeline). The UI colours them by status — green for solid, amber for learning, red for gap, purple for timeline milestones.

**Edges** come from two frontmatter fields:
- `requires` — prerequisite links (concept A requires concept B). Directed: the arrow points from prerequisite to dependent.
- `relates` — associative links (timeline event relates to a concept). Undirected: they're connections, not dependencies.

---

## Force-directed layout

D3's force simulation treats nodes as charged particles and edges as springs. Nodes repel each other (charge force), edges pull connected nodes together (link force), and gravity pulls everything toward the centre. The simulation runs until it converges.

This means the layout is emergent — densely connected clusters group naturally, isolated nodes drift to the edges. You don't design the layout; the graph reveals its own structure.

---

## Why not a database

The corpus is markdown files, not rows in SQLite or a graph database. This is deliberate:

- **Git-friendly** — diffs are readable, merges work, history is meaningful
- **Editable** — open a file, change it, rebuild. No query language needed.
- **Portable** — the corpus works without any runtime. Copy the folder.
- **Static deploy** — `graph.json` is a build artefact. No server, no API.

The trade-off: no runtime queries. You can't ask "show me all concepts tagged 'games' that require 'neural-networks'" without building first. For a personal knowledge tool that rebuilds in under a second, this is fine.
