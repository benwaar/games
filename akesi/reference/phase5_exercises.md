# Phase 5 Exercises — Linear Regression (Bomber AI)

Read `explainers/phase5-regression.md` before starting.

---

## Simple

### 5.1 Hardcode a crude prediction
- [ ] Open `src/ai_bomber.c` (or create it if it does not exist yet).
- [ ] Instead of a weighted sum, hardcode: `predicted_x = p->x + INT_TO_FP(5)`.
- [ ] Move the bomber toward `predicted_x` by half a cell per frame.
- [ ] Build and run. The bomber should aim 5 cells ahead of the player.
- [ ] Try moving the player left and right. Does the bomber lead or trail?

### 5.2 Add downward drift
- [ ] After the x movement, add: `e->y += FP_ONE / 4`.
- [ ] Build and run. The bomber should slowly fall toward the player.
- [ ] Adjust the step — try `FP_ONE / 8` and `FP_ONE / 2`. Notice the trade-off between aggression and predictability.

---

## Learn

### 5.3 Write train/regression.py
- [ ] Create `train/regression.py`.
- [ ] Generate 200 training examples: random `x_pos` (0–31) and `vx` (-4 to +4).
- [ ] Compute labels: `future_x = x_pos + vx * 5`, clipped to [0, 31].
- [ ] Fit `sklearn.linear_model.LinearRegression` on `[x_pos, vx]` → `future_x`.
- [ ] Print the trained weights and bias as C `#define` constants in 8.8 fixed-point (multiply each float by 256 and round to int).
- [ ] Check: w0 should be close to 256 (≈1.0), w1 close to 1280 (≈5.0).
- [ ] Compare your output against `reference/train_5/regression.py`.

### 5.4 Understand FP_MUL
- [ ] Look up `FP_MUL` in `game.h`. Write down what it does in one line.
- [ ] Work through this by hand: `FP_MUL(256, 512)`. What is the intermediate value? What does the `>> 8` do? What is the result?
- [ ] Now try: `FP_MUL(1280, 512)`. Same steps.
- [ ] What happens if `a = 1280` and `b = 32768` (a large fixed-point position)? Does the int32_t intermediate overflow?
- [ ] Write down the safe range for each operand to avoid overflow with 32-bit intermediates.

### 5.5 Compare decision tree and regression
- [ ] Open `src/ai_grunt.c` and `reference/src_5/ai_bomber.c` side by side.
- [ ] In one sentence each: what does the grunt model output? What does the bomber model output?
- [ ] The grunt uses `>` and `<` comparisons on thresholds. The bomber uses `FP_MUL`. Why?
- [ ] Could you implement the bomber as a decision tree? What would the tree look like?
- [ ] Could you implement the grunt as a regression? What would it predict?

---

## Build

### 5.6 Write ai_bomber.c with trained weights
- [ ] Run `python3 train/regression.py` and copy the printed `#define` lines.
- [ ] Create `src/ai_bomber.c`. Include `game.h`.
- [ ] Paste the `#define` constants at the top.
- [ ] Implement `ai_bomber_update(Enemy *e, Player *p)`:
  - Compute `predicted_x` using `FP_MUL(BOMBER_W0, p->x) + FP_MUL(BOMBER_W1, p->vx) + BOMBER_BIAS`.
  - Move `e->x` toward `predicted_x` by `FP_ONE / 2` per frame.
  - Add `FP_ONE / 4` to `e->y` each frame (downward drift).
- [ ] Build with `make native`. Fix any compile errors.

### 5.7 Add ENEMY_BOMBER dispatch in enemy.c and game.h
- [ ] Open `src/game.h`. Add `ENEMY_BOMBER` to the enemy type enum.
- [ ] Add the declaration: `void ai_bomber_update(Enemy *e, Player *p);`
- [ ] Open `src/enemy.c`. In `enemy_wave_spawn`, add bombers to waves 4 and later (1–2 per wave).
- [ ] In `enemy_update_all`, add a `case ENEMY_BOMBER:` that calls `ai_bomber_update`.
- [ ] Build and run. Bombers should appear from wave 4 onward.
- [ ] Check: do bombers lead the player? Move at a constant speed — do they intercept you?

### 5.8 Compare against the reference
- [ ] Diff your `src/ai_bomber.c` against `reference/src_5/ai_bomber.c`.
- [ ] Diff your `src/enemy.c` against `reference/src_5/enemy.c`.
- [ ] Note any differences. Are they equivalent? Could yours be simpler or more robust?

---

## Gate

The phase is done when:

- [ ] Bombers appear from wave 4 onward.
- [ ] Bombers demonstrably lead the player — moving left causes bombers to converge ahead of the player's direction, not behind.
- [ ] The game builds cleanly with `make native` (no warnings about ai_bomber).
- [ ] `train/regression.py` runs and prints weights that match the `#define` constants in `ai_bomber.c`.
