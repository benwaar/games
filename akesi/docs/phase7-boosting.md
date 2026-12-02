# Phase 7 — Boosting and the Dragon Boss

## What is boosting?

Boosting combines many *weak learners* into one strong classifier.
A weak learner is a model that is only slightly better than random guessing.
The classic example is a **decision stump** — a one-level decision tree that
asks exactly one yes/no question.

On its own, a stump is useless.
Combine ten of them and you have something that can capture complex patterns.

## AdaBoost: re-weighting mistakes

AdaBoost (Adaptive Boosting) trains stumps one at a time.
After each stump, it looks at which examples were misclassified and gives
them **higher weight** in the next round.
Later stumps focus on the hard cases the earlier ones got wrong.

The final prediction is a **weighted majority vote** across all stumps.
Stumps that performed better get more say in the final answer.

```
Round 1: stump trained on even weights → misclassifies some examples
Round 2: stump trained, hard examples weighted up → fixes some of round 1's errors
...
Round N: final vote, each stump weighted by its accuracy
```

The result is a classifier that is strictly stronger than any individual stump.

## Health brackets: the ensemble in disguise

The dragon AI has three behaviours:

| Behaviour  | Trigger            | What it does                    |
|------------|--------------------|---------------------------------|
| Aggressive | High health        | Chase player at full speed      |
| Defensive  | Mid health         | Match player x, hold mid-row    |
| Retreat    | Low health         | Flee from player at full speed  |

After training, `boost.py` evaluates the ensemble at three representative
health samples and reads off which behaviour the model predicts.
It then exports two threshold constants.

The ensemble learned the same brackets a human designer would have drawn —
but the threshold positions came **from the data**, not from guesswork.

This is **distillation**: take a complex multi-stump model, reduce it to the
minimum structure needed to match its predictions, then bake those into C.
The brackets *are* the model. The stumps are discarded.

## Why boosting for a boss?

Each earlier AI maps to one ML technique:

| Enemy   | Technique    | Core idea                          |
|---------|--------------|------------------------------------|
| Grunt   | Decision tree | Classify: should I chase or dodge? |
| Bomber  | Regression   | Predict: how close is the player?  |
| Scout   | k-means      | Cluster: which patrol zone am I in?|
| Dragon  | AdaBoost     | Ensemble: which phase am I in?     |

A boss needs **multiple distinct modes**.
Single trees overfit a dominant mode.
Regression gives a continuous output, not a discrete mode switch.
k-means clusters position, not intent.

Boosting is a natural fit because:
- It handles multi-class output natively (aggressive / defensive / retreat).
- Stumps are individually interpretable — each asks one question.
- The weighted vote lets later stumps override early ones when health changes.

## In practice: desperation curve

As the dragon takes damage it moves through the brackets:

```
Health high  →  AGGRESSIVE  (dragon is confident, hunts you)
Health mid   →  DEFENSIVE   (dragon is hurt, holds ground)
Health low   →  RETREAT     (dragon is desperate, flees)
```

The thresholds the ensemble learned reflect patterns in the synthetic training
data — where proximity and score also play a role.
Distilling those back to two constants is a lossy compression, but it
preserves the most important signal: **health is the dominant predictor**.

## The distillation pipeline

```
Synthetic data  →  AdaBoost (10 stumps)  →  representative sample probe
                                          →  export threshold #defines
                                          →  ai_dragon.c reads defines
```

The C code never calls scikit-learn.
The game ships the two integers.
The model lives only in `train/boost.py` and `docs/`.

This is the same pattern as the earlier phases but made explicit:
train in Python, export constants, implement in C.
