# Phase 2 — Game Loop, Fixed-Point Physics, Platform Abstraction

## The game loop

Every frame, in order:

```
input → update → render → wait
```

In `main.c`:
```c
while (g.running) {
    inp = input_read();
    game_update(&g, inp);
    render_frame(&g);
    platform_wait();
}
```

- **input** — read keys, return a bitmask (`INPUT_LEFT`, `INPUT_UP`, etc.)
- **update** — advance game state (player position, enemies, bullets)
- **render** — clear screen, draw everything
- **wait** — sleep to cap frame rate (~20fps = 50ms/frame)

This runs until `g.running` becomes 0 (quit, game over).

---

## Fixed-point arithmetic

### Why no floats?

The Z80 has no hardware FPU. Software float is hundreds of cycles per operation — far too slow for a game loop running at 50Hz. Fixed-point stores fractions using plain integers.

### 8.8 format

`fixed_t` is `int16_t`. The top 8 bits are the integer part, the bottom 8 are the fraction.

```
  bit 15 ... bit 8 | bit 7 ... bit 0
  ─── integer ─────┼─── fraction ───
```

`FP_ONE = 256 = 1 << 8` — this represents the value 1.0.

### The macros

```c
#define FP_SHIFT     8
#define FP_ONE       (1 << FP_SHIFT)           // 256
#define INT_TO_FP(x) ((fixed_t)((x) << FP_SHIFT))
#define FP_TO_INT(x) ((int8_t)((x) >> FP_SHIFT))
```

| Expression       | Value  | Meaning          |
|-----------------|--------|------------------|
| `INT_TO_FP(1)`  | 256    | 1.0 in fixed     |
| `INT_TO_FP(16)` | 4096   | 16.0 in fixed    |
| `FP_TO_INT(256)`| 1      | 1.0 → int 1      |
| `FP_TO_INT(384)`| 1      | 1.5 → int 1      |
| `FP_ONE / 4`    | 64     | 0.25 in fixed    |

The player starts at screen column 16, row 18:
```c
g->player.x = INT_TO_FP(16);  // 4096 stored, renders at x=16
g->player.y = INT_TO_FP(18);  // 4608 stored, renders at y=18
```

Rendering converts back:
```c
platform_putc(FP_TO_INT(g->player.x), FP_TO_INT(g->player.y), CH_PLAYER);
```

---

## Player physics

### Gravity — vy accumulates

Every frame, regardless of input:
```c
p->vy += FP_ONE / 4;   // +0.25 per frame
```

After 4 frames: `vy = FP_ONE = 1.0` → player moves 1 cell/frame downward.
After 8 frames: `vy = 2.0` → 2 cells/frame.

Gravity is an **accumulator** — it compounds over time. That's what makes it feel like gravity.

### Thrust — vy resets

```c
if (input & INPUT_UP) {
    p->vy = -FP_ONE;   // -1.0: instant upward snap
}
```

Thrust **sets** vy, it does not accumulate. If you held thrust every frame, gravity (+0.25) would pull vy back toward zero over 4 frames. You can hover by tapping thrust.

### Horizontal — set, not accumulated

```c
if (input & INPUT_LEFT)       p->vx = -FP_ONE;
else if (input & INPUT_RIGHT) p->vx = FP_ONE;
else                          p->vx = 0;
```

No accumulation — instant on, instant off. Horizontal movement is **digital** (you either go left, right, or stop). Vertical is **analogue** (thrust fights gravity). This is a deliberate design choice for feel.

### Applying velocity

```c
p->x += p->vx;
p->y += p->vy;
```

Each frame the velocity is added directly to position. At `vy = FP_ONE/4`, that's a quarter-cell per frame. After 4 frames, the player has moved 1 cell down.

### Bounds clamping

```c
if (p->y < 0)                     { p->y = 0;              p->vy = 0; }
if (p->y >= INT_TO_FP(PLAY_H-1)) { p->y = INT_TO_FP(PLAY_H-1); p->vy = 0; }
```

Why zero `vy` on both floor and ceiling? Without it:
- **Floor**: vy would keep accumulating — the player sits on the floor but vy is some large positive. The moment they move, they shoot down again.
- **Ceiling**: vy would keep going negative — walk off edge, snap back up.

Zeroing vy on impact resets the physics state correctly. Horizontal clamping does not zero vx because there is no accumulation to clear.

---

## Platform abstraction

The game loop in `main.c` calls only `input_read()`, `game_update()`, `render_frame()`, `platform_wait()`, and `platform_shutdown()`. None of those know what hardware they run on.

The same `main.c` compiles to all three targets. What differs is the `.c` file linked:

| Target   | File               | Input                     | Wait               |
|----------|--------------------|---------------------------|--------------------|
| Native   | platform_native.c  | termios non-blocking read | `usleep(50000)`    |
| WASM     | platform_wasm.c    | JS keydown/keyup bitmask  | `emscripten_sleep` |
| Spectrum | platform_zx.c      | `getk()` ROM call         | `HALT` instruction |

`platform.h` defines the contract. Each platform file fulfils it. Game code never touches platform details.

`input_read()` in `input.c` is a thin wrapper:
```c
uint8_t input_read(void) { return platform_input(); }
```

This keeps game logic decoupled from the platform call convention.
