# Feature Engineering for Game AI — What the Model Sees

Every ML model in akesi takes the same raw question: "given the current game state, what should this enemy do?" The answer depends entirely on how you encode that state.

---

## The input problem

The game engine knows everything: player position, health, bullet positions, enemy positions, wave number, spawn timers. But a decision tree or regression model can't take a raw game struct — it needs a flat vector of numbers that capture what actually matters for the decision.

---

## What akesi extracts

Each AI module picks features relevant to its behaviour:

**Grunt AI (decision tree):**
- Distance to player (fixed-point)
- Angle to player (quantised to 8 directions)
- Player health bracket (high/mid/low)
- Nearby bullet count
- Time since last direction change

**Bomber AI (regression):**
- Player velocity (dx, dy)
- Distance to player
- Frames since player last fired
- Open-space score (how exposed the player is)

**Scout AI (k-means):**
- Current patrol zone (cluster assignment)
- Distance to nearest cluster centroid
- Player proximity to any cluster

---

## Why this matters

The features *are* the model's intelligence. A decision tree trained on distance and angle will learn spatial tactics. Add bullet count and it learns to dodge. Remove it and no amount of training teaches caution.

This is the same principle as lipu's 80-dimensional state vector, but simpler: akesi's features are handcrafted per enemy type rather than one universal encoding. Handcrafted features are interpretable — you can read the tree and see "if player is close AND bullets nearby → retreat" — which matters when debugging fixed-point C on a Z80.

---

## The export constraint

Every feature must be computable in fixed-point C. This rules out anything requiring:
- Trigonometric functions (use lookup tables or approximations)
- Square roots (use squared distance instead)
- Normalisation (use quantised brackets)

The feature engineering and the export pipeline are inseparable: you can only use features you can compute on the target.
