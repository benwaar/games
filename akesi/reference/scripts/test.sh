#!/bin/bash
# test.sh — run C unit tests for the reference game
set -euo pipefail
cd "$(dirname "$0")/.."

make test
