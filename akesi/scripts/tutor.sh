#!/usr/bin/env bash
# Akesi study tutor — edit PROVIDER to switch LLM backend
#
# Local (default):  ollama     — needs Ollama running + qwen3:8b pulled
# Gateway options:  claude-gw  — needs GATEWAY_UK_KEY in .env
#                   glm-gw     — needs GATEWAY_UK_KEY in .env

PROVIDER="ollama"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec "$ROOT/.venv/bin/python" -m tutor --provider "$PROVIDER"
