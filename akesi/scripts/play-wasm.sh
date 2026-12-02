#!/bin/bash
# play-wasm.sh — build and serve the learner's WASM target in browser
set -euo pipefail
cd "$(dirname "$0")/.."

make wasm

PORT="${1:-8080}"
echo "serving at http://localhost:$PORT/akesi.html"
echo "Ctrl-C to stop"
python3 -m http.server "$PORT" -d reference/build
