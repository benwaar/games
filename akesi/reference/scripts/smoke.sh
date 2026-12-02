#!/bin/bash
# smoke.sh — run smoke test (headless or --watch)
# Usage: ./smoke.sh           — headless, fast
#        ./smoke.sh --watch   — renders to terminal
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" = "--watch" ]; then
    make smoke-watch
else
    make smoke
fi
