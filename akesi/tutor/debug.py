"""Prompt debugging helpers for the akesi tutor and builder."""

from __future__ import annotations

import os


def prompt_stats(prompt: str, chunks: list[dict], provider_name: str) -> dict:
    """Return stats for an assembled prompt.

    Returns dict with keys: chars, est_tokens, num_chunks, provider.
    Also prints a one-line summary.
    """
    chars = len(prompt)
    est_tokens = chars // 4
    num_chunks = len(chunks)
    stats = {
        "chars": chars,
        "est_tokens": est_tokens,
        "num_chunks": num_chunks,
        "provider": provider_name,
    }
    print(f"Prompt: {chars:,} chars, ~{est_tokens:,} tokens | Chunks: {num_chunks} | Provider: {provider_name}")
    return stats
