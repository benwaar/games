#!/usr/bin/env bash
# Akesi builder — generates next C code step
# Edit PROVIDER to switch LLM backend (same as tutor.sh)

PROVIDER="ollama"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec "$ROOT/.venv/bin/python" -m tutor --build-step --provider "$PROVIDER" "$@"
