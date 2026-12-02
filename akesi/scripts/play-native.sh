#!/bin/bash
# play-native.sh — build and run the learner's native target
set -euo pipefail
cd "$(dirname "$0")/.."

make native
echo ""
./reference/build/akesi
