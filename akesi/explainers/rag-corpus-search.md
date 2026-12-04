# RAG Corpus Search — Teaching an LLM What You Know

The akesi tutor doesn't send your question straight to the LLM. It first searches a knowledge corpus for relevant chunks, then injects them into the prompt so the model answers grounded in your material, not its general training data.

This is retrieval-augmented generation (RAG) — the simplest useful version of it.

---

## The corpus

All the ML knowledge lives in one markdown file: `knowledge/classic_ml.md`. Sections are separated by `\n---\n`. Each section is one chunk — a self-contained explanation of a concept like decision trees, gradient boosting, or k-means.

There's no database. The corpus is a flat file you can read and edit.

---

## Building the index

`corpus.py` turns the markdown file into a searchable vector index in two steps:

1. **Split** — the file is cut on `\n---\n` delimiters into chunks. Each chunk gets an index number.
2. **Embed** — each chunk is passed to `nomic-embed-text` running on Ollama. The model returns a 768-dimensional vector that captures the semantic meaning. Each vector is L2-normalised so cosine similarity reduces to a dot product.

The output is two files in `tutor/data/`:
- `vectors.npy` — numpy array of shape `(n_chunks, 768)`
- `metadata.json` — the original text and index for each chunk

This runs once at setup (`--build` flag) and auto-runs if the index doesn't exist.

---

## Searching

When you ask a question, `search()` does:

1. Embed the query string using the same `nomic-embed-text` model
2. Compute dot products against all stored vectors (cosine similarity, since everything is normalised)
3. Return the top-K chunks ranked by similarity score

The default is `top_k=3` for the tutor REPL and `top_k=5` for the builder, which needs more context.

```python
query_vec = embed_text(query)
similarities = vectors @ query_vec      # matrix multiply = all cosine scores
ranked = np.argsort(similarities)[::-1] # highest first
return ranked[:top_k]
```

That's the entire search — four lines of numpy. No vector database, no approximate nearest neighbours. With ~31 chunks, brute-force dot products are instant.

---

## Why this works for a small corpus

RAG systems at scale need vector databases (Pinecone, Chroma, pgvector) to handle millions of documents. At 31 chunks, the brute-force approach is simpler and just as fast:

- **Index build** takes seconds (31 Ollama embedding calls)
- **Search** is a single matrix multiply — microseconds
- **Storage** is two flat files you can inspect with any text editor

The tradeoff: this doesn't scale past a few hundred chunks. For akesi's knowledge corpus, that's fine.

---

## How the tutor uses retrieved chunks

Retrieved chunks are injected into the prompt between the system prompt and the user's question:

```
{system_prompt}

## Knowledge chunks

### Decision Trees (score: 0.847)
{chunk text}

### Gini Impurity (score: 0.723)
{chunk text}

## Question

{user's question}
```

The LLM sees the relevant knowledge right before the question. It answers using that context rather than hallucinating from training data. If the corpus doesn't cover the topic, the retrieval scores will be low and the chunks less relevant — but the model still gets them, so it has *something* to work with.

---

## Query augmentation

The REPL augments queries with phase concept names before searching. If you're on a phase that covers "gradient boosting" and "ensemble methods", those terms are appended to your query string before embedding. This biases retrieval toward phase-relevant chunks even when your question doesn't mention them directly.

```python
def _augment_query(question, concepts):
    names = " ".join(c["concept"] for c in concepts)
    return f"{question} {names}"
```

---

## Key design decisions

- **Ollama for embeddings** — runs locally, no API key needed. `nomic-embed-text` is small and fast.
- **Flat files, not a database** — the index is `vectors.npy` + `metadata.json`. Easy to inspect, version, delete.
- **One corpus file** — simpler than scanning a directory. All content visible in one place.
- **L2 normalisation at embed time** — cosine similarity becomes a dot product, which numpy handles in one line.
