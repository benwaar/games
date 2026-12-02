# Phase 4 — Decision Tree AI, Training in Python, Exporting to C

## What is a decision tree?

A decision tree is a classifier. It takes input features and returns a label (class). To decide, it asks a series of yes/no questions — "is this feature above this threshold?" — and follows a path down to a **leaf node**, which holds the predicted class.

```
dx_fp <= -1024?
  ├── yes → move_right   (player is to the left, chase right)
  └── no  → dx_fp <= 1024?
              ├── yes → idle
              └── no  → move_left
```

- **Internal node** — a split: one feature, one threshold, two branches
- **Leaf node** — a class label: the prediction
- **Depth** — how many questions deep. `max_depth=3` allows up to 3 nested questions.

The tree always terminates at a leaf. For any input, one and only one leaf is reached.

---

## Training in Python

### Synthetic data

There is no recorded gameplay. Instead, `train/decision_tree.py` **generates** synthetic data with rules:

```python
# Player is to the right → grunt should move left
labels[(dx > 4)] = 0   # move_left

# Player is to the left → grunt should move right
labels[(dx < -4)] = 1  # move_right
```

This is "cheating" — you are hard-coding the correct answer to generate training data. The point is not to discover the rule; it is to teach the pipeline. Later AIs (phases 5-7) learn from emergent game data where the correct answer is not obvious.

### Training

```python
clf = DecisionTreeClassifier(max_depth=3, random_state=42)
clf.fit(X, y)
```

- `X` — 2D array, one row per sample, columns are features: `[dx, dy, firing]`
- `y` — 1D array of integer class labels
- `max_depth=3` — limits tree size. Deeper = more complex = risk of overfitting.
- `random_state=42` — reproducible splits

After `fit`, the classifier has learned thresholds for each split. These are the numbers you will export.

### Reading the tree

```python
tree.tree_.feature      # which feature is split at each node
tree.tree_.threshold    # the split value at each node (float)
tree.tree_.children_left / children_right  # child node indices
tree.tree_.value        # class distribution at each leaf
```

A leaf is detected when `children_left[node] == children_right[node]`.

---

## Exporting to C

### The key step: float threshold → fixed-point integer

The tree stores thresholds as floats — e.g. `4.5`. But in `ai_grunt.c`, `dx` is a `fixed_t` (`int16_t` in 8.8 format). To compare them, the threshold must be in the same units.

```
4.5 (screen cells) × 256 (FP_SHIFT) = 1152
```

So the Python emitter does:

```python
thresh = int(threshold[node] * FIXED_SHIFT)  # FIXED_SHIFT = 256
```

And emits:

```c
if (dx_fp <= 1152) {
    return 0; /* move_left */
}
```

### Reading a threshold back

`dx_fp <= 512` — what does that mean?

```
512 / 256 = 2.0 screen cells
```

The grunt acts when the player is within 2 cells. With `INT_TO_FP(2) = 512`, this is the same as writing `dx > INT_TO_FP(2)` by hand — the tree learned the same boundary the reference `ai_grunt.c` uses directly.

### In practice: `dx_fp > 512`

The reference `ai_grunt.c` does this explicitly:

```c
if (dx > INT_TO_FP(2))
    e->x += FP_ONE / 2;
```

The exported tree would express the same condition as:

```c
if (dx_fp <= 512) {
    /* player within 2 cells left or player is to the left */
} else {
    return 0; /* move_left — player is > 2 cells to the right */
}
```

Same threshold, same logic — one written by hand, one learned from data.

---

## The train-then-export pattern

```
Python (train/)      →      C (src/)
generate data              ai_grunt.c
fit model                  if/else chain
emit if/else               no Python
print constants            no sklearn
```

**At runtime, there is no Python.** The C file contains only integers and comparisons. The Z80 does not know a decision tree was ever involved.

This matters because:
- Z80 has no Python runtime
- WASM bundle size is tight
- Inference must run in microseconds, not milliseconds

The model is **baked in** at build time. If you retrain with new data, you re-emit the C file and recompile.

---

## Connecting to enemy.c

After `ai_grunt_update` exists, `enemy_update` can call it:

```c
switch (g->enemies[i].type) {
case ENEMY_GRUNT:
    ai_grunt_update(&g->enemies[i], &g->player);
    break;
default:
    break;
}
```

Each enemy type gets its own `ai_*_update` function. The switch dispatches to the right one. Adding a new enemy type (phase 5+) means adding one `case`.

---

## Summary

| Concept | Detail |
|--------|--------|
| Decision tree | Nested if/else over features, one leaf per path |
| Training data | Synthetic — rules are known, pipeline is the point |
| max_depth | Caps tree complexity; 3 is enough for simple chase AI |
| Threshold export | `float × 256` → fixed-point integer constant in C |
| Runtime cost | Zero — it is just comparisons, no library at all |
| Adding AI types | One new `.c` file + one `case` in enemy.c |
