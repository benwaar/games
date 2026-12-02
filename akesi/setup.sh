#!/usr/bin/env bash
set -euo pipefail

# Akesi — dependency checker and setup script
# Run: bash setup.sh

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TOOLS_DIR="$SCRIPT_DIR/_tools"
Z88DK_DIR="$TOOLS_DIR/z88dk"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'

ok=0
warn=0
fail=0

check() {
    local name="$1" cmd="$2" install_hint="$3"
    if command -v "$cmd" &>/dev/null; then
        local ver
        ver=$("$cmd" --version 2>&1 | head -1 || echo "unknown")
        printf "${GREEN}✓${NC} %-14s %s\n" "$name" "$ver"
        ok=$((ok + 1))
    else
        printf "${RED}✗${NC} %-14s not found — %s\n" "$name" "$install_hint"
        fail=$((fail + 1))
    fi
}

check_z88dk() {
    if [ -x "$Z88DK_DIR/bin/zcc" ]; then
        local ver
        ver=$("$Z88DK_DIR/bin/zcc" 2>&1 | head -1 || echo "unknown")
        printf "${GREEN}✓${NC} %-14s %s (local: _tools/z88dk)\n" "zcc" "$ver"
        ok=$((ok + 1))
    else
        printf "${YELLOW}…${NC} %-14s not built yet — will build from source\n" "zcc"
    fi
}

echo "Akesi — checking dependencies"
echo "=============================="
echo ""

echo "Build tools:"
check "gcc"        "gcc"   "xcode-select --install (macOS) or apt install gcc"
check "make"       "make"  "xcode-select --install (macOS) or apt install make"
echo ""

echo "WASM target:"
check "emcc"       "emcc"  "brew install emscripten or https://emscripten.org/docs/getting_started"
echo ""

echo "Spectrum target (z88dk):"
check_z88dk
echo ""

echo "Python (training scripts):"
check "python3"    "python3" "brew install python or https://python.org"
check "pip3"       "pip3"    "comes with python3"
echo ""

# === z88dk: clone + build from source ===

mkdir -p "$TOOLS_DIR"

if [ ! -d "$Z88DK_DIR" ]; then
    echo ""
    echo "Cloning z88dk from source (this takes a while — large repo with submodules)..."
    git clone --recursive https://github.com/z88dk/z88dk.git "$Z88DK_DIR"
fi

if [ ! -x "$Z88DK_DIR/bin/zcc" ]; then
    # z88dk needs gmp (GNU multiprecision) — install via brew if missing
    if ! pkg-config --exists gmp 2>/dev/null; then
        if command -v brew &>/dev/null; then
            echo "Installing gmp (required by z88dk)..."
            brew install gmp
        else
            printf "${RED}✗${NC} gmp not found — install with: brew install gmp\n"
            fail=$((fail + 1))
        fi
    fi

    echo ""
    echo "Building z88dk from source (first time only, ~5-10 min)..."
    pushd "$Z88DK_DIR" > /dev/null
    chmod +x build.sh
    export PATH="$(pwd)/bin:$PATH"
    # Pass homebrew include/lib paths for gmp on macOS
    CFLAGS="-I/opt/homebrew/include" LDFLAGS="-L/opt/homebrew/lib" ./build.sh 2>&1 | tail -5
    # Build + install classic libs (ZX target at minimum)
    export ZCCCFG="$(pwd)/lib/config"
    make -C libsrc TARGETS=zx 2>&1 | tail -3
    make -C libsrc install 2>&1 | tail -3
    popd > /dev/null

    if [ -x "$Z88DK_DIR/bin/zcc" ]; then
        printf "${GREEN}✓${NC} z88dk built successfully\n"
        ok=$((ok + 1))
    else
        printf "${RED}✗${NC} z88dk build failed — check _tools/z88dk/ for errors\n"
        fail=$((fail + 1))
    fi
fi

# === Python venv + deps ===

VENV_DIR="$SCRIPT_DIR/.venv"
if [ -d "$VENV_DIR" ]; then
    printf "${GREEN}✓${NC} %-14s %s\n" "venv" "$VENV_DIR"
else
    echo "Creating Python venv..."
    python3 -m venv "$VENV_DIR"
    printf "${GREEN}✓${NC} %-14s %s (created)\n" "venv" "$VENV_DIR"
fi

if [ -f requirements.txt ]; then
    "$VENV_DIR/bin/pip" install -q -r requirements.txt
    printf "${GREEN}✓${NC} %-14s installed\n" "pip deps"
fi

# === Ollama (study-mode RAG tutor) ===

echo "Study-mode tutor (Ollama):"
if command -v ollama &>/dev/null; then
    printf "${GREEN}✓${NC} %-14s %s\n" "ollama" "$(ollama --version 2>&1 | head -1 || echo 'found')"
    echo "  Pulling nomic-embed-text (embeddings)..."
    ollama pull nomic-embed-text 2>&1 | tail -1
    echo "  Pulling qwen3:8b (local LLM)..."
    ollama pull qwen3:8b 2>&1 | tail -1
    printf "${GREEN}✓${NC} %-14s models ready\n" "ollama models"
    ok=$((ok + 1))
else
    printf "${YELLOW}…${NC} %-14s not found — install with: brew install ollama\n" "ollama"
    warn=$((warn + 1))
fi
echo ""

# === tutor/data directory ===

TUTOR_DATA="$SCRIPT_DIR/tutor/data"
if [ ! -d "$TUTOR_DATA" ]; then
    mkdir -p "$TUTOR_DATA"
    printf "${GREEN}✓${NC} %-14s created\n" "tutor/data/"
fi

# Ensure tutor/data/ is in .gitignore
GITIGNORE="$SCRIPT_DIR/.gitignore"
if ! grep -qF "tutor/data/" "$GITIGNORE" 2>/dev/null; then
    echo "tutor/data/" >> "$GITIGNORE"
    printf "${GREEN}✓${NC} %-14s added to .gitignore\n" "tutor/data/"
fi

# === Build tutor vector index ===

if command -v ollama &>/dev/null && [ -f "$SCRIPT_DIR/knowledge/classic_ml.md" ]; then
    echo "Building tutor vector index..."
    "$VENV_DIR/bin/python" -m tutor --build
    printf "${GREEN}✓${NC} %-14s built\n" "vector index"
fi

# === Summary ===

echo ""
echo "=============================="
printf "  ${GREEN}%d ok${NC}  ${YELLOW}%d optional${NC}  ${RED}%d missing${NC}\n" "$ok" "$warn" "$fail"

if [ "$fail" -gt 0 ]; then
    echo ""
    echo "Fix the missing dependencies above, then re-run: bash setup.sh"
    exit 1
fi

# === Print env hint ===

echo ""
echo "To use z88dk in this shell:"
echo "  export PATH=\"$Z88DK_DIR/bin:\$PATH\""
echo "  export ZCCCFG=\"$Z88DK_DIR/lib/config\""
echo ""
echo "Ready. Next: make native"
