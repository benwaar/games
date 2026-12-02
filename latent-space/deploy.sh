#!/bin/bash
# Deploy latent-space to music repo GitHub Pages

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DIST_DIR="$SCRIPT_DIR/dist"
MUSIC_DIR="$HOME/src/b/music/docs/latent-space"

echo "Building latent-space..."
cd "$SCRIPT_DIR"
npm run build

echo "Deploying to $MUSIC_DIR..."
mkdir -p "$MUSIC_DIR"
cp -r "$DIST_DIR"/* "$MUSIC_DIR/"

echo "Done. Files deployed to music/docs/latent-space/"
echo "Commit and push the music repo to publish."
