# Phase 3 — Combat: Bullets, Collisions, Enemies, Waves

## Single-bullet pattern

The game tracks exactly one `Bullet`. No array, no count.

```c
typedef struct { fixed_t x, y; uint8_t active; } Bullet;
```

**Why one bullet?**

- ZX Spectrum has 48 KB total RAM. Every struct costs bytes that compete with the
  screen buffer (~6.75 KB), stack, and game state.
- One bullet is enough for the gameplay feel at this stage.
- It forces a clear rule: you cannot fire again until the bullet clears the screen
  or hits something. That's a game mechanic, not a limitation.

**How it works:**

```c
if (!b->active) {
    if (input & INPUT_FIRE) { b->x = p->x; b->y = p->y; b->active = 1; }
    return;
}
b->y -= FP_ONE;          /* move up 1 cell per frame */
if (b->y < 0) b->active = 0;
```

Fire sets `active = 1` at the player's position. Each frame it moves up by one
integer cell (`FP_ONE = 256` in 8.8 fixed-point). Off the top → deactivate.


## Cell-based collision

Positions are stored as fixed-point (`int16_t`, 8.8 format). Collision works on
the integer part only:

```c
bx = FP_TO_INT(g->bullet.x);   /* strips the fractional byte */
by = FP_TO_INT(g->bullet.y);

if (bx == ex && by == ey) { /* hit */ }
```

**Why integer cells, not sub-pixel?**

- Sub-pixel collision (comparing full `fixed_t` values) fails unless both entities
  happen to share the exact same fraction — almost never true when they move at
  different speeds.
- The terminal and Spectrum screen are character grids. One cell = one character.
  `FP_TO_INT` maps back to that grid.
- It's cheap: a shift + cast, then two integer comparisons.

**In practice:** a bullet at `y = 2.9` and an enemy at `y = 2.0` both resolve to
cell 2 — that's a hit. Sub-pixel misses would feel unfair at this resolution.


## Enemy spawning — slot array and find-first-dead

Enemies live in a fixed array `Enemy enemies[MAX_ENEMIES]`. Spawning scans for
the first dead slot:

```c
for (i = 0; i < MAX_ENEMIES; i++) {
    if (!g->enemies[i].alive) { slot = i; break; }
}
if (slot < 0) return;   /* array full — silently drop */
```

**Why this pattern?**

- No malloc, no linked list, no fragmentation — critical on Z80.
- Dead slots are reused. Memory footprint is fixed at compile time.
- The scan is O(MAX_ENEMIES) = O(12) — cheap.


## Wave progression

`enemy_update` calls `spawn_wave` when no enemies are alive:

```c
static void spawn_wave(Game *g) {
    uint8_t count = 3 + g->wave;              /* more each wave */
    if (count > MAX_ENEMIES) count = MAX_ENEMIES;
    for (i = 0; i < count; i++)
        enemy_spawn(g, ENEMY_GRUNT, rand_x(), INT_TO_FP(1));
    g->wave++;
}
```

Escalation is one line: `3 + g->wave`. Wave 1 → 4 enemies, wave 5 → 8, capped
at `MAX_ENEMIES = 12`.

**LCG for pseudo-random positions:**

```c
static uint32_t lcg_seed = 12345;
lcg_seed = lcg_seed * 1103515245u + 12345u;   /* classic glibc LCG */
return INT_TO_FP(1 + (lcg_next() >> 16) % 30);
```

No `<stdlib.h>`, no `rand()`. The LCG fits in a `uint32_t` and produces a
different enemy layout each wave. The `>> 16` discards the low-quality low bits.


## Lives and score — uint8_t underflow risk

`lives` is `uint8_t`. Unsigned types wrap: `0 - 1 = 255`.

**The guard:**

```c
if (g->lives > 0) g->lives--;
```

Without this, one extra hit at zero lives sets `lives = 255` and the game never
ends. The check in `game_update` (`if (g->lives == 0) g->running = 0`) would
never trigger.

**Score** is `uint16_t` — max 65535. At 10 points per grunt that's 6553 kills
before overflow. Enough for the current stage; treat it as a known limit.

**In practice:**
- Always guard unsigned decrements that could reach zero.
- If you later add `uint8_t score`, the same risk applies — 255 + 10 wraps to 9.
  Use `uint16_t` for score from the start.
