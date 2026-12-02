# Corpus Design — Structured Knowledge in Markdown

Latent Space's corpus is a directory of markdown files with YAML frontmatter. Each file is one concept or one timeline event. The frontmatter is the schema; the body is the explanation.

---

## Why frontmatter

YAML frontmatter gives you structured metadata without leaving markdown. Every corpus entry has:

```yaml
---
id: attention
title: Attention Mechanism
date: 2024-01
tags: [fundamentals, architecture, foundations]
requires: [neural-networks, embeddings]
status: learning
summary: How models learn to focus on relevant input.
---
```

The build script reads this programmatically. The body after the frontmatter is free-form markdown — the human-readable explanation. This separation means the graph can be generated from metadata alone, without parsing prose.

---

## The pipeline

Growing the corpus follows a repeatable process:

1. **Search** — `npm run search -- "topic"` queries DuckDuckGo, presents results
2. **Curate** — pick which sources to keep, saved as `sources/<slug>.json`
3. **Fetch** — download each source, convert HTML to markdown via pandoc
4. **Condense** — LLM reads all sources, writes a single corpus entry with correct frontmatter and cross-references to existing concepts
5. **Build** — `npm run build` regenerates `graph.json`
6. **Gap analysis** — `npm run gaps` compares corpus against explainers across repos

Each step is a separate script. You can run any step independently — condense a topic from manually gathered sources, or add an entry by hand without the pipeline.

---

## Corpus vs explainers

These serve different purposes:

| | Corpus entry | Explainer |
|---|---|---|
| **Scope** | Standalone knowledge article | Technique taught through project code |
| **Lives in** | `latent-space/corpus/` | `<project>/explainers/` |
| **Example** | "What are decision trees" | "How akesi trains a decision tree in Python and exports to C" |
| **Source** | Multiple web references | Hands-on project experience |

The gap between them is the study backlog: a corpus concept without a matching explainer is something you understand in theory but haven't built yet.

---

## Why not a wiki or Notion

- **Version controlled** — git history shows how understanding evolves
- **Pipeline-ready** — scripts can read, validate, and transform the corpus
- **No vendor lock-in** — it's files in a folder
- **Offline-first** — works without internet, deploys as a static site
