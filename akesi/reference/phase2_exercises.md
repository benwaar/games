# Phase 2 Exercises — Game Loop & Player Physics

**Goal:** Player moves on screen across all three targets (native, WASM, Spectrum).

Read `explainers/phase2-game-loop.md` before starting. Reference solution: `reference/src_2/`.

---

## Simple — make it work

### 2.1 — Fixed-point types

- [ ] Create `src/game.h` with include guard and `#include <stdint.h>`, `#include "platform.h"`
- [ ] Define `fixed_t` as `int16_t`
- [ ] Add the shift constant and conversion macros:
  ```c
  #define FP_SHIFT     8
  #define FP_ONE       (1 << FP_SHIFT)
  #define INT_TO_FP(x) ((fixed_t)((int16_t)(x) * (1 << FP_SHIFT)))
  #define FP_TO_INT(x) ((int8_t)((int16_t)(x) / (1 << FP_SHIFT)))
  ```
- [ ] Define `PLAY_H 22` and `INPUT_LEFT 0x01`, `INPUT_RIGHT 0x02`, `INPUT_UP 0x04`, `INPUT_FIRE 0x08`

Gate: file exists, `make native` compiles (even though nothing uses it yet).

---

### 2.2 — Player and Game structs

- [ ] In `game.h`, define `CH_PLAYER '@'`
- [ ] Add the Player struct: `fixed_t x, y, vx, vy`
- [ ] Add the Game struct: `Player player`, `uint16_t score`, `uint8_t lives`, `uint8_t running`
- [ ] Declare: `void game_init(Game *g);` and `void game_update(Game *g, uint8_t input);`

Gate: compiles.

---

### 2.3 — Game init and update stubs

- [ ] Create `src/game.c`, include `game.h` and `<string.h>`
- [ ] Write `game_init`: memset to 0, set `player.x = INT_TO_FP(16)`, `player.y = INT_TO_FP(18)`, `lives = 3`, `running = 1`
- [ ] Write `game_update` as a stub: empty function body (we'll wire it up once `player_update` exists)

Gate: `make native` compiles and links.

---

### 2.4 — Player stub and input stub

- [ ] Create `src/player.c`, include `game.h`
- [ ] Write `player_update` as a stub: empty function body
- [ ] Create `src/input.c`, include `game.h` and `platform.h`
- [ ] Write `input_read`: returns `platform_input()`
- [ ] Declare `void player_update(Player *p, uint8_t input);` and `uint8_t input_read(void);` in `game.h`
- [ ] Wire `game_update`: add the call `player_update(&g->player, input)` now that the definition exists

Gate: `make native` compiles and links.

---

### 2.5 — Render stub and game loop

- [ ] Create `src/render.c`, include `game.h` and `platform.h`
- [ ] Write `render_frame(Game *g)`: just calls `platform_clear()` for now
- [ ] Declare `void render_frame(Game *g);` in `game.h`
- [ ] Update `src/main.c`: replace hello-world code with:
  ```c
  Game g;
  game_init(&g);
  while (g.running) {
      uint8_t inp = input_read();
      game_update(&g, inp);
      render_frame(&g);
      platform_wait();
  }
  ```

Gate: program runs, screen clears each frame, nothing crashes. Ctrl-C to exit.

---

## Learn — understand why

### 2.6 — Add gravity

- [ ] In `player_update`, add: `p->vy += FP_ONE / 4;`
- [ ] Apply velocity: `p->x += p->vx; p->y += p->vy;`
- [ ] Run. The player falls off screen (no rendering yet, but no crash).

Questions:
- After how many frames does `vy` reach `FP_ONE`?
- What would change if gravity were `FP_ONE / 8`?

---

### 2.7 — Add thrust

- [ ] After gravity: `if (input & INPUT_UP) { p->vy = -FP_ONE; }`
- [ ] Run (you won't see it yet — that's OK).

Observe:
- Why does thrust *set* vy instead of *subtracting* from it?
- What would happen if thrust accumulated like gravity?

---

### 2.8 — Add horizontal movement

- [ ] Add:
  ```c
  if (input & INPUT_LEFT)       p->vx = -FP_ONE;
  else if (input & INPUT_RIGHT) p->vx = FP_ONE;
  else                          p->vx = 0;
  ```

Observe:
- Horizontal stops immediately. Vertical coasts. Why the difference?

---

### 2.9 — Add bounds clamping

- [ ] After applying velocity, clamp horizontal:
  ```c
  if (p->x < 0) p->x = 0;
  if (p->x > INT_TO_FP(SCREEN_W - 1)) p->x = INT_TO_FP(SCREEN_W - 1);
  ```
- [ ] Clamp vertical (zero vy on contact):
  ```c
  if (p->y < 0)                    { p->y = 0;                    p->vy = 0; }
  if (p->y >= INT_TO_FP(PLAY_H-1)) { p->y = INT_TO_FP(PLAY_H-1); p->vy = 0; }
  ```

Questions:
- Remove `p->vy = 0` on floor clamp. What happens?
- Why does the ceiling also zero vy?

---

## Build — complete module

### 2.10 — Render: draw the player

- [ ] In `render_frame`, after `platform_clear()`:
  ```c
  platform_putc((uint8_t)FP_TO_INT(g->player.x),
                (uint8_t)FP_TO_INT(g->player.y), CH_PLAYER);
  ```
- [ ] Run. You should see `@` on screen.

---

### 2.11 — Render: add HUD

- [ ] Write a `put_uint16` helper that converts a number to digits using `% 10` / `/ 10` (no sprintf — Z80 has no stdlib). See `reference/src_2/render.c` for the pattern.
- [ ] Draw on row 22: `L:<lives>  S:<score>` using `platform_putc` per character.

---

### 2.12 — Platform: native terminal input

- [ ] In `platform_native.c`:
  - `platform_init`: set terminal to raw/non-blocking (termios)
  - `platform_input`: read bytes, map WASD/arrows to INPUT_* bitmask
  - `platform_wait`: `\033[H` + print buffer + `usleep(50000)`
  - `platform_shutdown`: restore termios, show cursor

---

### 2.13 — Platform: WASM input

- [ ] In `platform_wasm.c`:
  - `platform_init`: inject JS keydown/keyup listeners, store bitmask in `window._akesiKeys`
  - `platform_input`: return `EM_ASM_INT({ return window._akesiKeys || 0; })`
  - `platform_wait`: write buffer to `<pre>`, `emscripten_sleep(50)`
  - Add `-sASYNCIFY` to Makefile WASM flags

---

### 2.14 — Platform: Spectrum input

- [ ] In `platform_zx.c`:
  - `platform_input`: `getk()`, map Q/O/P/Space to bitmask
  - `platform_wait`: replace busy loop with `__asm halt __endasm`

---

### 2.15 — Compare against reference

- [ ] `diff -r src/ reference/src_2/` — inspect differences
- [ ] Fix logic differences. Style differences are fine.
- [ ] `make test` passes

---

## Gate

- [ ] `make native` — player moves, gravity + thrust, clamped to bounds
- [ ] `make wasm` — same in browser
- [ ] `make spectrum` — builds .tap
- [ ] `make test` passes
