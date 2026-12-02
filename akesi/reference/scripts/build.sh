#!/bin/bash
# build.sh — build the reference game on all 3 targets
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== native ==="
make native
echo "=== wasm ==="
make wasm
echo "=== spectrum ==="
make spectrum
echo ""
echo "all targets built"
