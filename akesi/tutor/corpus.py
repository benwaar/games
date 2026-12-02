"""Corpus loading, embedding, and search for the akesi tutor.

Loads knowledge/classic_ml.md, splits on `\\n---\\n`, embeds each chunk
via Ollama nomic-embed-text, and stores flat-file indexes under tutor/data/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import ollama

EMBED_MODEL = "nomic-embed-text"

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = str(_PROJECT_ROOT / "knowledge" / "classic_ml.md")
DEFAULT_DATA_DIR = str(_PROJECT_ROOT / "tutor" / "data")


def load_chunks(corpus_path: str) -> list[dict]:
    """Split corpus file on \\n---\\n. Returns list of {text, index}."""
    text = Path(corpus_path).read_text()
    sections = text.split("\n---\n")
    chunks = []
    for i, section in enumerate(sections):
        body = section.strip()
        if not body:
            continue
        chunks.append({"text": body, "index": i})
    return chunks


def embed_text(text: str) -> np.ndarray:
    """Embed a single string via Ollama nomic-embed-text. Returns L2-normalised float32 vector."""
    response = ollama.embed(model=EMBED_MODEL, input=[text])
    vec = np.array(response.embeddings[0], dtype=np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def build_index(corpus_path: str = DEFAULT_CORPUS, data_dir: str = DEFAULT_DATA_DIR) -> None:
    """Embed all chunks from corpus, save vectors.npy + metadata.json to data_dir."""
    chunks = load_chunks(corpus_path)
    out = Path(data_dir)
    out.mkdir(parents=True, exist_ok=True)

    vecs = np.stack([embed_text(c["text"]) for c in chunks])
    np.save(str(out / "vectors.npy"), vecs)

    metadata = [{"text": c["text"], "index": c["index"]} for c in chunks]
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))


def load_index(data_dir: str = DEFAULT_DATA_DIR) -> tuple[np.ndarray, list[dict]]:
    """Load vectors.npy + metadata.json from data_dir."""
    out = Path(data_dir)
    vectors = np.load(str(out / "vectors.npy"))
    metadata = json.loads((out / "metadata.json").read_text())
    return vectors, metadata


def search(
    query: str,
    vectors: np.ndarray,
    metadata: list[dict],
    top_k: int = 3,
) -> list[dict]:
    """Embed query, compute cosine similarity, return top-K chunks with scores.

    Returns list of dicts with keys: text, index, score.
    """
    query_vec = embed_text(query)
    similarities = vectors @ query_vec
    ranked = np.argsort(similarities)[::-1]
    return [
        {
            "text": metadata[idx]["text"],
            "index": metadata[idx]["index"],
            "score": float(similarities[idx]),
        }
        for idx in ranked[:top_k]
    ]
