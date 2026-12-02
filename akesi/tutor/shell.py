"""Readline-based REPL helpers for the akesi tutor."""

from __future__ import annotations

import os
import readline  # noqa: F401 — imported for side effect (enables readline in input())
from typing import Callable

BYE_WORDS = frozenset(("bye", "/bye", "quit", "exit", "q"))

_HISTORY_FILE = os.path.expanduser("~/.akesi_tutor_history")


def _load_history() -> None:
    if os.path.exists(_HISTORY_FILE):
        try:
            readline.read_history_file(_HISTORY_FILE)
        except OSError:
            pass


def _save_history() -> None:
    try:
        readline.write_history_file(_HISTORY_FILE)
    except OSError:
        pass


def check_ollama(model: str) -> tuple[bool, str]:
    """Check Ollama is running and the requested model is available.

    Returns (ok, message).
    """
    try:
        import ollama

        installed = {m.model for m in ollama.list().models if m.model}
        found = model in installed or f"{model}:latest" in installed
        if found:
            return True, f"{model} ready"
        return False, f"{model} not pulled — run: ollama pull {model}"
    except Exception as exc:
        short = str(exc)[:80]
        return False, f"Ollama unavailable ({short})"


def show_status(provider_name: str, has_vectors: bool) -> None:
    """Print provider + knowledge-index status to stdout."""
    prov_ok = bool(provider_name)
    vec_label = "loaded" if has_vectors else "not loaded"
    vec_ok = has_vectors
    print()
    print(f"  {'OK ' if prov_ok else 'ERR'}  Provider   {provider_name or '(none)'}")
    print(f"  {'OK ' if vec_ok else 'ERR'}  Vectors    {vec_label}")
    if prov_ok and vec_ok:
        print("  Ready.")
    print()


def get_input(prompt: str = ">>> ") -> str | None:
    """Read one line from stdin with readline history. None on EOF/Ctrl+C."""
    _load_history()
    try:
        line = input(prompt)
        _save_history()
        return line.strip()
    except (EOFError, KeyboardInterrupt):
        return None


def is_goodbye(text: str) -> bool:
    """Return True if text is an exit command."""
    return text.strip().lower() in BYE_WORDS


Handler = Callable[[str], bool]


def loop(handler: Handler, prompt: str = ">>> ") -> None:
    """Generic REPL loop. Calls handler(line) for each non-empty, non-exit line."""
    while True:
        line = get_input(prompt)
        if line is None or is_goodbye(line):
            print("\nBye.")
            return
        if not line:
            continue
        handler(line)
