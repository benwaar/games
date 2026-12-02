#!/bin/bash
# play-native.sh — build and run the reference game in terminal
set -euo pipefail
cd "$(dirname "$0")/.."

make native
echo ""
./build/akesi
