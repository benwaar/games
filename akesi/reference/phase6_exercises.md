# Phase 6 Exercises — K-Means Scout Patrol AI

Work through Simple and Learn before attempting Build. Gate at the bottom.

---

## Simple

- [ ] **6.1 — Hardcode a waypoint**
  Add `static const fixed_t WP[4][2]` in `ai_scout.c` with four positions at the
  four screen quadrants (e.g. x=6,y=4 / x=25,y=4 / x=6,y=14 / x=25,y=14).
  Make the scout move toward `WP[0]` every frame. Confirm it drifts to that corner.

- [ ] **6.2 — Cycle waypoints**
  When the scout is within 2 tiles of the current waypoint, increment the index
  and wrap: `idx = (idx + 1) % 4`.
  Confirm the scout visits all four corners in order and loops back.

---

## Learn

- [ ] **6.3 — Write `train/kmeans.py`**
  - Generate 100 (x, y) positions spread across four screen quadrants.
  - Fit `KMeans(n_clusters=4, random_state=42, n_init=10)`.
  - Print the centroids as a C `int16_t[4][2]` array in 8.8 fixed-point (multiply by 256).
  - Run it. Paste the output into your `ai_scout.c` centroid table.

- [ ] **6.4 — Manhattan vs Euclidean**
  Write a short answer (comment block or explainer note):
  - What is Manhattan distance? Write the formula.
  - Why does `|dx| + |dy|` work here instead of `sqrt(dx² + dy²)`?
  - On a Z80 at 3.5 MHz, why does sqrt matter?
  - By how much does Manhattan overestimate a 45-degree diagonal?

- [ ] **6.5 — The shared-static bug**
  Change `uint8_t target_idx = e->state` to `static uint8_t target_idx = 0` in
  `ai_scout_update`. Spawn two scouts.
  - What do you observe?
  - Why do they clump?
  - Revert the change. Document what you found.

---

## Build

- [ ] **6.6 — Write `src/ai_scout.c`**
  Implement `ai_scout_update(Enemy *e, Player *p)`:
  - Load `target_idx` from `e->state`.
  - Compute Manhattan distance to player (`abs_dp`).
  - If `abs_dp < INT_TO_FP(5)`: move toward player at `FP_ONE` per axis per frame.
  - Otherwise: move toward `CENTROIDS[target_idx]` at `FP_ONE/2` per axis per frame.
  - If Manhattan distance to centroid `< INT_TO_FP(2)`: advance and save `e->state`.
  - Use the trained centroid table from exercise 6.3.

- [ ] **6.7 — Wire up `enemy.c` and `game.h`**
  - Add `void ai_scout_update(Enemy *e, Player *p);` to `game.h`.
  - Add `case ENEMY_SCOUT: ai_scout_update(&g->enemies[i], &g->player); break;`
    to the dispatch in `enemy.c`.
  - Spawn 1-2 scouts in waves 6-7 and 2 scouts in wave 8 (replacing the bombers).

- [ ] **6.8 — Compare against reference**
  Diff your `ai_scout.c` and `enemy.c` against `reference/src_6/ai_scout.c` and
  `reference/src_6/enemy.c`.
  Note any differences and decide: intentional improvement, or did you miss something?

---

## Gate

Scouts patrol the four waypoints, diving at the player when within 5 tiles, resuming patrol when the player moves away.

- [ ] Two scouts active simultaneously patrol independently (not in lockstep).
- [ ] A scout dives when the player enters its range and returns to patrol when it moves away.
- [ ] `make test` passes.
- [ ] `make native` builds and scouts are visible in `bash play-native.sh`.
