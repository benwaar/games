# Phase 5 — Linear Regression: Predicting the Player

## What is linear regression?

A linear regression model maps input features to a single output value using a weighted sum:

```
output = w0 * feature0 + w1 * feature1 + bias
```

For the bomber AI, the output is **predicted future player x** — where the player will be in 5 frames.

```
predicted_x = w0 * player_x + w1 * player_vx + bias
```

The bomber moves toward that prediction instead of chasing the player's current position.

---

## Training: what the model learns

`train/regression.py` generates 200 synthetic examples:

- Random player positions (0–31) and velocities (-4 to +4)
- Label: `future_x = player_x + player_vx * 5` (5 frames ahead)

`LinearRegression().fit(X, y)` finds w0, w1, bias that minimise prediction error.

The model learns what a human would work out by hand:
- w0 ≈ 1.0 — future x starts with current x
- w1 ≈ 5.0 — multiply velocity by frames-ahead
- bias ≈ 0

That is not surprising: the training labels *are* `x + vx * 5`. Regression recovers the formula from data.

---

## Fixed-point: what the numbers mean

The game uses 8.8 fixed-point: a 16-bit integer where the top 8 bits are the whole part and the bottom 8 bits are the fraction. The scale factor is 256.

| Float value | 8.8 fixed-point constant |
|-------------|--------------------------|
| 1.0         | 256                       |
| 5.0         | 1280                      |
| 0.5         | 128                       |

`BOMBER_W0 = 256` means w0 = 1.0.  
`BOMBER_W1 = 1280` means w1 = 5.0.

The script converts trained float weights to constants like this:

```python
w0_fp = int(round(w0 * 256))   # float → 8.8 integer
```

---

## FP_MUL: multiply-accumulate in fixed-point

Multiplying two 8.8 numbers produces a result scaled by 256²  = 65536. To bring it back to 8.8 scale, shift right by 8:

```c
#define FP_MUL(a, b)  ((fixed_t)(((int32_t)(a) * (int32_t)(b)) >> 8))
```

The MAC (multiply-accumulate) in `ai_bomber.c`:

```c
fixed_t predicted_x = FP_MUL((fixed_t)BOMBER_W0, p->x)
                    + FP_MUL((fixed_t)BOMBER_W1, p->vx)
                    + BOMBER_BIAS;
```

Each `FP_MUL` multiplies a weight (in 8.8) by a game value (also in 8.8), then shifts to keep the result in 8.8. The three terms are added together.

**What can go wrong:** if either operand is large, the intermediate 32-bit product overflows before the shift. Keep values in range — this is why player coordinates are bounded to the screen (0–31 cells).

---

## Decision tree vs regression

| | Decision tree (grunt) | Linear regression (bomber) |
|---|---|---|
| Output | A discrete **action** (move left / right / down) | A continuous **value** (predicted x) |
| Question asked | "Which category does this situation fall into?" | "What number should I predict?" |
| Training target | A label per situation | A float per sample |
| C representation | Nested if/else thresholds | Weighted sum + fixed-point MAC |
| Interpretability | Follow the branches | Check the weight values |

Both are trained in Python and exported as C constants. Neither runs Python at game time.

---

## In practice: leading the player

A grunt moves toward the player's **current** x. If the player is moving, the grunt always lags behind.

The bomber moves toward the **predicted** x. It aims where the player *will be*, not where they are. At w1 = 5.0 and velocity = 2, the bomber leads by 10 cells.

```
player x = 10, vx = +2
predicted_x = 1.0 * 10 + 5.0 * 2 = 20
```

The bomber steers to x = 20. The player runs into it.

This makes bombers feel qualitatively different from grunts: grunts are easy to dodge by moving; bombers punish movement.

---

## What phase 5 adds

- `train/regression.py` — trains weights, prints C `#define` output
- `src/ai_bomber.c` — fixed-point MAC, move toward prediction, drift down
- `src/enemy.c` — `ENEMY_BOMBER` added to wave spawning (waves 4+)
- `src/game.h` — `ai_bomber_update` declaration added

The weights in `ai_bomber.c` start as `256` and `1280` (the hand-crafted values). After running `regression.py` and pasting its output, they become trained values. For this problem the values are nearly identical — the model recovers the formula — but the workflow is the same as for harder problems.
