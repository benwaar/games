#!/bin/bash
# play-spectrum.sh — build and open the learner's .tap in Fuse
set -euo pipefail
cd "$(dirname "$0")/.."

FUSE_APP="/Applications/Fuse.app"

if [ ! -d "$FUSE_APP" ]; then
  echo "Fuse not found. Install with:"
  echo "  brew install --cask fredm-fuse"
  exit 1
fi

make spectrum

TAP_ABS="$(pwd)/reference/build/akesi.tap"

pkill -x Fuse 2>/dev/null && sleep 0.5
open -a "$FUSE_APP"
sleep 2
osascript -e 'tell application "Fuse" to open POSIX file "'"$TAP_ABS"'"' >/dev/null 2>&1
echo "opened in Fuse: $TAP_ABS"
