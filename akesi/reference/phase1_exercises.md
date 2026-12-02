# Phase 1 Exercises — Toolchain & Hello World

**Goal:** Get all three compilation targets working before writing any game logic.

Read `explainers/toolchain.md` before starting. Reference solution: `reference/src_1/`.

---

## Simple — verify tools

### 1.1 — Run setup

- [ ] Run `bash setup.sh`
- [ ] Confirm: gcc or clang available (`gcc --version`)
- [ ] Confirm: emscripten available (`emcc --version`)
- [ ] Confirm: z88dk built in `_tools/z88dk/` (`_tools/z88dk/bin/zcc` exists)
- [ ] Confirm: Python venv created (`.venv/bin/python --version`)

Gate: all four tools report a version.

---

### 1.2 — Platform abstraction header

- [ ] Create `src/platform.h` with include guard
- [ ] `#include <stdint.h>`
- [ ] Define `SCREEN_W 32` and `SCREEN_H 24`
- [ ] Declare 6 functions:
  ```c
  void platform_init(void);
  void platform_putc(uint8_t x, uint8_t y, char ch);
  void platform_clear(void);
  uint8_t platform_input(void);
  void platform_wait(void);
  void platform_shutdown(void);
  ```

Gate: file exists, nothing includes it yet.

---

### 1.3 — Native hello world

- [ ] Create `src/main.c`, include `platform.h`
- [ ] In `main`: call `platform_init()`, `platform_clear()`
- [ ] Print "AKESI" centred: `platform_putc(x + i, SCREEN_H / 2, title[i])` in a loop
- [ ] Call `platform_wait()`, `platform_shutdown()`
- [ ] Create `src/platform_native.c` — screen buffer + printf dump (see reference)
- [ ] `make native` — builds and prints AKESI to stdout

Gate: `./build/akesi` prints a 32x24 grid with AKESI centred.

---

### 1.4 — WASM hello world

- [ ] Create `src/platform_wasm.c` — same screen buffer, dump to DOM `<pre>` via `EM_ASM`
- [ ] `make wasm` — builds akesi.html
- [ ] `bash scripts/play-wasm.sh` — opens in browser, shows AKESI

Gate: AKESI visible in the browser.

---

### 1.5 — Spectrum hello world

- [ ] Create `src/platform_zx.c` — `zx_cls()`, `fputc_cons` for putc, busy-wait, HALT on shutdown
- [ ] `make spectrum` — builds akesi.tap
- [ ] Open in Fuse (or `bash scripts/play-spectrum.sh`) — shows AKESI

Gate: AKESI visible in the emulator.

---

## Learn — understand the platform split

### 1.6 — What changes between targets?

- [ ] Open all three `platform_*.c` files side by side
- [ ] List what's different: how each implements `platform_putc`, `platform_wait`, `platform_clear`
- [ ] List what's the same: `main.c` calls the same 6 functions regardless of target
- [ ] Answer: why is `platform_input` returning 0 in all three? (It's a stub — phase 2 adds real input)

---

### 1.7 — How cross-compilation works

- [ ] Read the Makefile. Find the three build targets.
- [ ] What compiler does each use? (`gcc`, `emcc`, `zcc`)
- [ ] What flag tells z88dk to target the Spectrum? (`+zx`)
- [ ] What does `-create-app` do? (Wraps the binary in a .tap container)

---

## Gate

- [ ] `make native` — builds, runs, prints AKESI
- [ ] `make wasm` — builds, serves in browser
- [ ] `make spectrum` — builds .tap
- [ ] Same `main.c` compiled by all three — no `#ifdef` needed
- [ ] `make test` passes (Python tests for tutor, no C tests yet)
