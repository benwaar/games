# Toolchain — how cross-compilation works

Akesi compiles from the same C source to three different targets. Each uses a different compiler that turns C into a different instruction set.

## The three targets

### Native (gcc)

```
main.c  →  gcc  →  x86/ARM binary  →  runs in your terminal
```

gcc (or clang on macOS) compiles to your host machine's native instructions. We use this for fast local testing — no emulator needed, just `./build/akesi`.

### WASM (emscripten)

```
main.c  →  emcc  →  .wasm + .js + .html  →  runs in any browser
```

Emscripten (`emcc`) is a drop-in replacement for gcc that targets WebAssembly instead of native code. It:

1. Compiles C to LLVM IR (same as clang)
2. Converts LLVM IR to WebAssembly bytecode (`.wasm`)
3. Generates a JavaScript loader (`.js`) that sets up memory and calls `main()`
4. Optionally wraps it in an HTML shell

The browser's WASM runtime executes the bytecode at near-native speed. Our `platform_wasm.c` uses `EM_ASM()` to call JavaScript from C — this is how we write to the DOM.

**Key constraint:** emscripten requires `-std=gnu99` not `-std=c99` for `EM_ASM` macros.

### ZX Spectrum (z88dk)

```
main.c  →  zcc  →  Z80 machine code  →  .tap file  →  runs in Fuse emulator
```

z88dk is a C compiler and library suite for 8-bit Z80 processors. `zcc` is its frontend (like gcc). It:

1. Compiles C using sccz80 (z88dk's native C compiler, Small-C lineage)
2. Links against z88dk's classic C library (ROM routines, screen I/O)
3. `z88dk-appmake` wraps the binary in a `.tap` file — the Spectrum's tape format

The ZX Spectrum 48K has 48KB of RAM, a 3.5MHz Z80 CPU, and a 256×192 pixel screen (32×24 character cells). No floating point hardware — all arithmetic is integer.

**Key constraint:** no floats. Everything is fixed-point (8.8 or 16.16 format).

## Platform abstraction

All three targets compile the same `main.c` and game logic. The difference is which `platform_*.c` file gets linked:

| Function | Native | WASM | Spectrum |
|----------|--------|------|----------|
| `platform_init` | memset screen buffer | memset screen buffer | `zx_cls()` ROM call |
| `platform_putc` | write to char array | write to char array | ROM PRINT AT sequence |
| `platform_wait` | printf the buffer | `EM_ASM` to update DOM | busy-wait loop |

The `platform.h` header defines the interface. Game code includes only `platform.h` — never the platform-specific headers directly.

## Build from source

z88dk isn't in homebrew. `setup.sh` clones it from GitHub and builds it locally into `_tools/z88dk/`. The Makefile auto-detects the local build:

```makefile
Z88DK_DIR = _tools/z88dk
ZCC = $(if $(wildcard $(Z88DK_DIR)/bin/zcc),$(Z88DK_DIR)/bin/zcc,zcc)
```

This means `make spectrum` works immediately after `bash setup.sh` — no manual PATH setup needed.

## What this means for game code

Every `.c` file in `src/` (except `platform_*.c`) must:

- Use `#include "platform.h"` for all I/O
- Avoid floating point — use fixed-point integers
- Avoid dynamic allocation (`malloc`) — the Spectrum has 48KB total
- Stay within C99 (with `gnu99` extensions for WASM only in platform code)
