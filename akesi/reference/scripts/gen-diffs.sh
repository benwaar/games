#!/usr/bin/env bash
# gen-diffs.sh — generate unified diffs between consecutive phase snapshots
# Output: reference/diffs/phase_N_to_N+1.diff and phase_1_to_N.diff
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REF_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DIFFS_DIR="$REF_DIR/diffs"

mkdir -p "$DIFFS_DIR"

echo "Generating phase diffs → $DIFFS_DIR"
echo ""

cd "$REF_DIR"

# ── Consecutive diffs ────────────────────────────────────────────────────────
for n in 1 2 3 4 5 6; do
  next=$((n + 1))
  src_a="src_$n"
  src_b="src_$next"
  out="$DIFFS_DIR/phase_${n}_to_${next}.diff"

  diff -ruN "$src_a" "$src_b" > "$out" || true  # diff exits 1 when files differ

  added=$(grep -c '^+[^+]' "$out" 2>/dev/null || echo 0)
  removed=$(grep -c '^-[^-]' "$out" 2>/dev/null || echo 0)
  files=$(grep -c '^diff ' "$out" 2>/dev/null || echo 0)

  printf "  phase_%d → phase_%d  %3d file(s)  +%d/-%d lines\n" \
    "$n" "$next" "$files" "$added" "$removed"
done

echo ""

# ── Cumulative diffs (phase 1 → phase N) ────────────────────────────────────
for n in 2 3 4 5 6 7; do
  src_a="src_1"
  src_b="src_$n"
  out="$DIFFS_DIR/phase_1_to_${n}.diff"

  diff -ruN "$src_a" "$src_b" > "$out" || true

  added=$(grep -c '^+[^+]' "$out" 2>/dev/null || echo 0)
  removed=$(grep -c '^-[^-]' "$out" 2>/dev/null || echo 0)
  files=$(grep -c '^diff ' "$out" 2>/dev/null || echo 0)

  printf "  phase_1 → phase_%d  %3d file(s)  +%d/-%d lines\n" \
    "$n" "$files" "$added" "$removed"
done

echo ""
echo "Done. $(ls "$DIFFS_DIR"/*.diff 2>/dev/null | wc -l | tr -d ' ') diff files in $DIFFS_DIR"
