# Concept Map — C and ML concepts by phase

Maps each phase to the new concepts it introduces. Used by the tutor to know what to explain and by the builder to know what the learner has seen so far.

Exercises that say "game design only" introduce no new C or ML — just new uses of existing patterns.

---

## Phase 1 — Toolchain

| Concept | Type | New |
|---------|------|-----|
| Cross-compilation | C toolchain | gcc, emcc, zcc target the same source |
| Platform abstraction | C pattern | Header with function pointers, separate implementations |
| `#include`, `#define`, `#ifndef` guards | C basics | Preprocessor |
| `uint8_t`, `stdint.h` | C types | Fixed-width integers |

## Phase 2 — Game loop + player

| Concept | Type | New |
|---------|------|-----|
| Game loop | Game pattern | input → update → render → wait |
| Fixed-point 8.8 | C/math | `int16_t`, shift 8, `INT_TO_FP`/`FP_TO_INT` |
| `FP_MUL` | C/math | `(a*b)>>8` via int32_t to avoid overflow |
| Gravity as accumulation | Physics | `vy += constant` each frame |
| Thrust as reset | Physics | `vy = -constant` (not `vy -=`) |
| Bounds clamping | C pattern | Clamp + zero velocity on contact |
| `struct` composition | C types | Player inside Game, nested access |
| `memset` for init | C pattern | Zero a struct, then set non-zero fields |

## Phase 3 — Bullet + collision

| Concept | Type | New |
|---------|------|-----|
| Single-active pattern | Game pattern | One bullet, `active` flag |
| Cell-based collision | Game/math | `FP_TO_INT` comparison (integer cells) |
| Find-first-dead slot | C pattern | Loop array, find `alive==0` |
| LCG pseudo-random | C/math | `seed * 1103515245 + 12345`, extract bits |
| Wave progression | Game design | Increasing enemy count per wave |
| `uint8_t` underflow | C gotcha | Guard `lives > 0` before decrement |
| `break` on collision | C pattern | Exit loop after player death to avoid double-hit |

## Phase 4 — Decision tree (grunt)

| Concept | Type | New |
|---------|------|-----|
| Decision tree | ML | Splits on features, leaves are actions |
| Synthetic training data | ML | Generate data from rules, train on it |
| `DecisionTreeClassifier` | Python/sklearn | `max_depth`, `fit`, tree export |
| Train-then-export | ML pipeline | Python trains, C infers, no Python at runtime |
| Fixed-point thresholds | ML/C bridge | `float * 256 → int16_t` for threshold constants |
| `switch` dispatch | C pattern | Enemy type → AI function |

## Phase 5 — Linear regression (bomber)

| Concept | Type | New |
|---------|------|-----|
| Linear regression | ML | `y = w0*x0 + w1*x1 + bias` |
| Multiply-accumulate (MAC) | C/math | `FP_MUL(weight, feature)` chain |
| Prediction vs classification | ML concept | Regression outputs a value, tree outputs a class |
| `#define` weight constants | C pattern | Trained weights as compile-time constants |

## Phase 6 — K-means (scout)

| Concept | Type | New |
|---------|------|-----|
| K-means clustering | ML | Group positions into k centroids |
| Manhattan distance | Math | `|dx| + |dy|` — no sqrt needed on Z80 |
| Centroid table | C/data | `static const` 2D array of fixed-point coords |
| Per-enemy state | C pattern | `e->state` field vs shared static (the bug) |
| Patrol + dive state machine | Game pattern | Mode switch based on distance threshold |

## Phase 7 — Boosted ensemble (dragon)

| Concept | Type | New |
|---------|------|-----|
| Boosting / AdaBoost | ML | Combine weak learners, re-weight errors |
| Decision stumps | ML | Depth-1 trees as weak learners |
| Model distillation | ML concept | Complex ensemble → simple bracket lookup |
| Health brackets | Game/ML | Threshold-based behaviour selection |
| Multi-hit enemies | Game pattern | `health--` instead of `alive = 0` |

---

## Cumulative: what the learner knows after each phase

| After | C patterns | ML techniques | Math |
|-------|-----------|--------------|------|
| Phase 1 | cross-compile, platform abstraction | — | — |
| Phase 2 | game loop, structs, memset, clamping | — | fixed-point 8.8, FP_MUL |
| Phase 3 | slot arrays, LCG, uint8_t guards | — | cell collision, pseudo-random |
| Phase 4 | switch dispatch, #define constants | decision tree, train-then-export | FP thresholds |
| Phase 5 | MAC chain | linear regression | weighted sum |
| Phase 6 | per-entity state, const arrays | k-means clustering | Manhattan distance |
| Phase 7 | health decrement, bracket logic | boosting, distillation | threshold scaling |
