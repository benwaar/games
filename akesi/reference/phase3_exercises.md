# Phase 3 Exercises — Combat

**Goal:** Shoot enemies, score points, lose lives, wave progression.

Read `explainers/phase3-combat.md` before starting. Reference solution: `reference/src_3/`.

---

## Simple — bullet

### 3.1 — Bullet struct

- [ ] Add to `game.h`: `Bullet` struct with `fixed_t x, y; uint8_t active;`
- [ ] Add `Bullet bullet;` to the Game struct
- [ ] Declare `void bullet_update(Bullet *b, Player *p, uint8_t input);`

Gate: compiles.

---

### 3.2 — Fire and move

- [ ] Create `src/bullet.c`, include `game.h`
- [ ] If not active and `INPUT_FIRE` pressed: set `x = p->x`, `y = p->y`, `active = 1`
- [ ] If active: `b->y -= FP_ONE` (move up one cell per frame)

Gate: bullet activates on fire.

---

### 3.3 — Off-screen deactivation

- [ ] If active and `b->y < 0`: set `active = 0`
- [ ] Call `bullet_update` from `game_update`
- [ ] Run. Fire, watch bullet travel up, disappear. Can't fire again until it clears.

---

## Learn — enemies and collision

### 3.4 — Enemy struct

- [ ] Add to `game.h`: `Enemy` struct with `fixed_t x, y; uint8_t type, alive; int16_t health; uint8_t state;`
- [ ] Add `#define MAX_ENEMIES 12` and enemy type constants (`ENEMY_NONE 0`, `ENEMY_GRUNT 1`)
- [ ] Add `Enemy enemies[MAX_ENEMIES]; uint8_t num_enemies;` to Game struct
- [ ] Add entity characters: `CH_GRUNT 'G'`, `CH_BULLET '|'`

Gate: compiles.

---

### 3.5 — Enemy spawn function

- [ ] Create `src/enemy.c`, include `game.h`
- [ ] Write `enemy_spawn(Game *g, uint8_t type, fixed_t x, fixed_t y)`:
  - Loop `enemies[]`, find first slot where `alive == 0`
  - Set x, y, type, alive=1, health=1
  - If no slot found, return silently
- [ ] Declare in `game.h`

Gate: compiles. Calling `enemy_spawn` fills a slot.

---

### 3.6 — Bullet vs enemy collision

- [ ] Create `src/collision.c`, include `game.h`
- [ ] Write `collision_check(Game *g)`:
  - Loop enemies. If alive and bullet active:
  - Compare cells: `FP_TO_INT(bullet.x) == FP_TO_INT(enemy.x)` (and y)
  - On hit: `health--`; if `health <= 0` set `alive = 0`. Set `bullet.active = 0`. `score += 10`.
- [ ] Declare in `game.h`. Call from `game_update`.

---

### 3.7 — Player vs enemy collision

- [ ] In the same `collision_check` loop, after bullet check:
  - If player cell == enemy cell: `enemy.alive = 0`, `lives--`, respawn player at (16, 18)
  - `break` after player hit — one death per frame

---

### 3.8 — Lives underflow guard

- [ ] What happens if `lives` is `uint8_t` and decrements from 0? (`0 - 1 = 255`)
- [ ] Add: `if (g->lives > 0) g->lives--;`
- [ ] In `game_update`: `if (g->lives == 0) g->running = 0;`

---

## Build — complete module

### 3.9 — LCG random number generator

- [ ] In `enemy.c`, add a static LCG:
  ```c
  static uint32_t lcg_seed = 12345;
  static uint32_t lcg_next(void) {
      lcg_seed = lcg_seed * 1103515245u + 12345u;
      return lcg_seed;
  }
  static fixed_t rand_x(void) {
      return INT_TO_FP((int8_t)(1 + (lcg_next() >> 16) % 30));
  }
  ```

---

### 3.10 — Wave spawning

- [ ] Write `spawn_wave(Game *g)`:
  - `count = 3 + g->wave`, capped at `MAX_ENEMIES`
  - Loop: `enemy_spawn(g, ENEMY_GRUNT, rand_x(), INT_TO_FP(1))`
  - `g->wave++`
- [ ] Write `enemy_update(Game *g)`:
  - If no enemies alive: `g->num_enemies = 0; spawn_wave(g);`
- [ ] Declare `enemy_update` in `game.h`. Call from `game_update`.

---

### 3.11 — Render bullet and enemies

- [ ] In `render_frame`, draw bullet if active: `platform_putc(..., CH_BULLET)`
- [ ] Loop enemies: if alive, draw with character for type
- [ ] Add `enemy_char(type)` helper returning the right character

---

### 3.12 — Compare against reference

- [ ] `diff -u src/bullet.c reference/src_3/bullet.c`
- [ ] `diff -u src/collision.c reference/src_3/collision.c`
- [ ] `diff -u src/enemy.c reference/src_3/enemy.c`
- [ ] Note differences — intentional design choices or mistakes?

---

## Gate

- [ ] Bullet fires and travels up; can't fire again until it clears or hits
- [ ] Hitting an enemy increments score by 10
- [ ] Walking into an enemy decrements lives; player respawns
- [ ] Game ends at 0 lives, does not wrap to 255
- [ ] New wave spawns when all enemies cleared
- [ ] `make test` passes
