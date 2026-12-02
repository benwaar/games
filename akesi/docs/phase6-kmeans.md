# Phase 6 — K-Means: Scout Patrol AI

## What k-means does

K-means groups a set of positions into **k clusters**. Each cluster has a **centroid** — the average position of all points in it.

Here the clusters represent strategic patrol zones. The 4 centroids become the **waypoints** scouts cycle through.

---

## Three ML flavours so far

| Phase | Algorithm | Task | Output |
|-------|-----------|------|--------|
| 4 | Decision tree | Classify → fire or dodge | Label (enum) |
| 5 | Linear regression | Predict → how far to strafe | Number (delta-x) |
| 6 | K-means | Cluster → where to patrol | Centroids (x,y pairs) |

**Classify, predict, cluster** — each answers a different question.

---

## Training: `train/kmeans.py`

```
generate_data()   → 100 strategic positions spread across 4 screen quadrants
KMeans(k=4).fit() → assign each position to its nearest centroid, iterate
km.cluster_centers_ → 4 (x, y) centroids
```

The training loop minimises **inertia** — the sum of squared distances from each point to its centroid. It stops when centroids stop moving.

Output is a C array in 8.8 fixed-point (multiply float by 256):

```c
static const int16_t SCOUT_CENTROIDS[4][2] = {
    {  1536,  1024 },  /* centroid 0: ( 6.0,  4.0) */
    {  6400,  1024 },  /* centroid 1: (25.0,  4.0) */
    ...
};
```

The centroids land roughly in the four screen quadrants — top-left, top-right, mid-left, mid-right — because that is how the training data was distributed.

---

## Nearest-centroid without sqrt

On a Z80 (or any constrained target) `sqrt` is expensive. For patrol **we do not need true Euclidean distance**.

**Manhattan distance** is enough:

```c
fixed_t abs_dc = (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy);
```

`|dx| + |dy|` — no multiply, no square root, no floating point. It overestimates diagonal distances by up to 41% but the error is symmetric and does not affect patrol correctness.

---

## Per-enemy state: target_idx

Each scout stores its **current waypoint index** in `e->state`.

```c
uint8_t target_idx = e->state;
...
e->state = target_idx;  /* write back after advancing */
```

If `target_idx` were a shared `static` variable, all scouts would fight over the same waypoint. Scout A advancing to index 1 would immediately drag Scout B there too — they would clump together and patrol in lockstep.

**Rule:** any value that differs between enemies belongs in `Enemy.state`, not in a file-scope static.

---

## State machine: patrol + dive

```
                    abs_dp < 5 tiles?
                   /                  \
              YES (dive)           NO (patrol)
          move toward player    move toward centroid[target_idx]
                                      |
                               close enough? (< 2 tiles)
                                      |
                               advance target_idx → (idx+1) % 4
```

- **Patrol speed:** half a tile per frame (`FP_ONE / 2`).
- **Dive speed:** full tile per frame (`FP_ONE`).
- The dive check runs first — when the player is close the centroid is ignored entirely.

---

## In the C code (`src/ai_scout.c`)

```c
void ai_scout_update(Enemy *e, Player *p)
{
    uint8_t target_idx = e->state;
    /* ... Manhattan distance to player ... */
    if (abs_dp < INT_TO_FP(5)) {
        /* dive — move toward player at full speed */
    } else {
        /* patrol — move toward centroid, advance index on arrival */
    }
}
```

The centroid table in `ai_scout.c` starts as hardcoded values. After running `kmeans.py` you replace the table with the trained output.

---

## In practice

Scouts create a figure-8-ish patrol across the four screen quadrants. They cover the whole arena, so the player cannot safely hide in a corner.

When the player drifts within 5 tiles, the scout breaks its patrol and dives. After passing through (or being shot), a new scout spawns at a fresh position and immediately starts the cycle again.

This is **emergent threat design** — the patrol comes from geometry (centroids) and the attack comes from proximity (distance check). Neither is scripted.

---

## Connecting it to game.h and enemy.c

Two small additions:

```c
/* game.h */
void ai_scout_update(Enemy *e, Player *p);
```

```c
/* enemy.c dispatch */
case ENEMY_SCOUT:
    ai_scout_update(&g->enemies[i], &g->player);
    break;
```

Spawn scouts in waves 6-8 alongside grunts and bombers.
