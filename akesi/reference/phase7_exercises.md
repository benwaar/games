# Phase 7 Exercises — Boosted Dragon Boss

Read `explainers/phase7-boosting.md` before starting.

---

## Simple

- [ ] **7.1 — Hardcode three behaviours**

  In `src/ai_dragon.c`, write `ai_dragon_update` with hardcoded thresholds:
  - `health > 7` → aggressive: chase player at full speed
  - `health >= 4` → defensive: match player x, hold at row 4
  - `health < 4` → retreat: flee from player at full speed

  No training yet. No reference files. Write it from scratch.

- [ ] **7.2 — Watch behaviour change**

  Set dragon starting health to `10` in `enemy_spawn` (or add a constant in
  `game.h`). Fire bullets at the dragon. Confirm it transitions through each
  mode as health drops.

  Checkpoint: dragon chases at full health, holds position mid-game, flees
  when low.

---

## Learn

- [ ] **7.3 — Write `train/boost.py`**

  Open a blank file at `train/boost.py`. Do not look at the reference yet.

  Steps:
  1. Generate synthetic data: `health` (0–100), `dist_to_player` (0–40),
     `player_score` (0–500).
  2. Label each sample: low health → retreat (2), mid health + close →
     defensive (1), otherwise → aggressive (0).
  3. Train an `AdaBoostClassifier` with 10 stumps (`max_depth=1`).
  4. Print training accuracy.
  5. Run three representative samples through `clf.predict` — one per health
     bracket — and print which behaviour the model predicts for each.
  6. Print two `#define` constants: `DRAGON_HEALTH_LOW_THRESH` and
     `DRAGON_HEALTH_HIGH_THRESH`.

  Run it: `python train/boost.py`.

- [ ] **7.4 — Read the output**

  Look at what `boost.py` printed.
  - What thresholds did it produce?
  - Are the representative predictions what you expected?
  - The thresholds are on a 0–100 scale. The game uses 0–10. What is the
    scaled equivalent?

  Write your answers as comments at the top of `train/boost.py`.

- [ ] **7.5 — Understand the brackets**

  The 10-stump ensemble reduces to two integers.
  Answer these in a comment in `train/boost.py`:
  - What information is *lost* when you distill the ensemble to two thresholds?
  - Why is `health` the dominant feature, not `dist_to_player`?
  - Could you get the same result with a single decision tree? What would you
    lose by doing that?

---

## Build

- [ ] **7.6 — Replace hardcoded thresholds with trained values**

  Take the thresholds from `train/boost.py` output.
  Scale them from 0–100 to the game's 0–10 health range.
  Update the `#define` constants in `src/ai_dragon.c`.

  The logic stays identical — only the numbers change.

- [ ] **7.7 — Wire up the dragon in `enemy.c` and `game.h`**

  Three changes:
  1. Add `ENEMY_DRAGON` to the enum in `game.h` (after `ENEMY_SCOUT`).
  2. Declare `void ai_dragon_update(Enemy *e, Player *p)` in `game.h`.
  3. In `enemy.c` wave 8: spawn one `ENEMY_DRAGON` at column 16, row 1; then
     spawn 2–3 grunts as escorts.
  4. In `enemy.c` dispatch switch: add a `case ENEMY_DRAGON:` that calls
     `ai_dragon_update`.

  Also: in `collision.c` or wherever bullet hits are handled, make sure a
  bullet hitting a dragon decrements `e->health` and removes the bullet.

- [ ] **7.8 — Compare against `reference/src_7/`**

  Check your files against:
  - `reference/src_7/ai_dragon.c`
  - `reference/src_7/enemy.c`
  - `reference/src_7/game.h`

  Differences are fine — the reference is one correct answer, not the only one.
  Note any structural differences in a comment at the top of your
  `src/ai_dragon.c`.

---

## Gate

Build and run the game through wave 8.

- [ ] Dragon spawns at wave 8.
- [ ] Dragon chases at full health.
- [ ] Dragon shifts to defensive behaviour when health drops below the high
  threshold.
- [ ] Dragon retreats when health drops below the low threshold.
- [ ] Game does not crash when dragon health reaches zero.

Gate passes when all five checkboxes are true.
