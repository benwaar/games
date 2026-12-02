---
id: rag
title: Retrieval-Augmented Generation
date: 2024-03
tags: [technique, nlp, search, foundations]
requires: [llm, embeddings]
status: learning
summary: Ground LLM responses in retrieved documents — reduces hallucination, adds fresh knowledge.
---

# Retrieval-Augmented Generation (RAG)

RAG combines a retriever (search over a knowledge base) with a generator (LLM). Instead of relying solely on training data, the model looks up relevant documents first.

## Key ideas

- **Embedding-based retrieval**: encode query and docs as vectors, find nearest neighbours
- **Chunk and index**: split documents into chunks, embed each, store in vector DB
- **Context window**: retrieved chunks go into the LLM prompt as context
- **Reranking**: a second model scores retrieval results for relevance
- **Hybrid search**: combine vector similarity with keyword matching (BM25)

## Why it matters

RAG is how you make LLMs useful over your own data without retraining. It's the backbone of most enterprise AI products right now.
