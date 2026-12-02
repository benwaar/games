<!-- Generated from knowledge/curated/ml/ — all 31 chunks, frontmatter stripped -->

# AdaBoost for Adaptive Difficulty

AdaBoost (Adaptive Boosting) is a specific boosting algorithm that re-weights training examples based on previous errors. Applied to game AI, it can create an enemy that adapts its difficulty profile based on player performance.

## How AdaBoost Works

1. Start with equal weights on all training examples.
2. Train a weak learner (decision stump).
3. Compute its error rate — how many weighted examples did it misclassify?
4. Give the learner a weight inversely proportional to its error: good learners vote more.
5. Increase weights on misclassified examples (they're harder — focus here next).
6. Repeat for N rounds.

The final prediction is a weighted majority vote of all learners.

```python
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

ada = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),  # stumps
    n_estimators=50,
    learning_rate=1.0
)
ada.fit(X_train, y_train)
```

## Mapping to Adaptive Difficulty

Think of three difficulty tiers as "weak behaviours" to blend:

- **Easy behaviour:** slow reaction, rarely fires, predictable patrol.
- **Medium behaviour:** standard AI, balanced chase/dodge.
- **Hard behaviour:** fast reaction, fires aggressively, dodges well.

Each is a separate trained model or hand-tuned parameter set. AdaBoost learns the *weight* to give each based on the player's recent performance history.

```python
# Player performance vector: [recent_deaths, shots_landed, survival_time, dodge_rate]
# Target: which difficulty mix worked well (from play-testing)

X = performance_vectors
y = ideal_difficulty_tier  # 0=easy, 1=medium, 2=hard

ada.fit(X, y)

# In-session: predict correct tier from current performance
current_perf = [deaths, shots_landed, survival, dodge_rate]
tier = ada.predict([current_perf])[0]
```

## Cooldown and Smoothing

Changing difficulty too quickly is jarring. Apply a moving average or cooldown:

```python
# Slow the tier transitions
smoothed_tier = 0.8 * previous_tier + 0.2 * new_tier
```

This creates a gradual ramp rather than abrupt switches.

## Why Use AdaBoost Here?

AdaBoost naturally handles the "which examples are hard" question. Players who hover between easy and medium are the hardest to classify correctly — AdaBoost focuses on getting those edge cases right, which is exactly where difficulty transitions matter most.

**On the Spectrum:** The difficulty tier is a single byte. When it changes (max once every 10 seconds), swap to the appropriate AI routine or reload the appropriate LUT page. No per-frame overhead — just an occasional byte write and a routine pointer update.

---

# Boosting Basics

Boosting builds a strong model from many weak ones — trained sequentially rather than in parallel. Each new learner focuses on the mistakes of all the learners before it.

## The Idea

A **weak learner** is a model that performs only slightly better than random guessing — like a decision stump (a one-level tree). On its own, useless. Combined with many others, surprisingly powerful.

The process:
1. Train a weak learner on the data.
2. Find the examples it gets wrong.
3. Give those examples higher weight in the next training round.
4. Train the next weak learner on the re-weighted data.
5. Repeat N times.
6. Combine all learners with weighted voting.

Learners that were trained on "hard" examples (ones everyone keeps getting wrong) get higher voting weight in the final ensemble.

## Why It Works

Early learners handle the easy cases. Later learners specialise on the hard ones — the edge cases that simple rules miss. The combination covers the full complexity.

```python
from sklearn.ensemble import GradientBoostingClassifier, AdaBoostClassifier

ada = AdaBoostClassifier(n_estimators=50, random_state=42)
ada.fit(X_train, y_train)
```

## Game Example: Combining Simple Heuristics into a Strong AI

Three simple enemy heuristics:
- **Always-chase:** if player_dist < 100, chase; else patrol.
- **Always-dodge:** if bullet_dist < 40, dodge; else chase.
- **Always-aim:** if angle_error < 20, fire; else reposition.

Each is a weak learner. Individually, each is exploitable. A player who stays at distance 101 beats always-chase trivially.

Boosting trains a weighted combination. The weights tell you which heuristic to trust most in which situation. The resulting AI covers the gaps: it chases appropriately, dodges when it should, and fires when the angle is good — without any of those being perfectly specified.

The boosted model is harder to exploit because no single simple rule drives it. Players can't find the one trick that breaks it.

**On the Spectrum:** The final boosted model is distilled to a LUT like any other. The sequential training is all offline. Only the combined output matters at runtime.

---

# Exporting K-Means Results as Lookup Tables

Once k-means has found your clusters, the model's useful output is just the centroid coordinates. Store them as compact byte arrays for use on the Spectrum.

## The Centroids Are the Model

After training, the only data you need at runtime is the centroid table. For k=4 clusters with 2D positions:

```python
centroids = kmeans.cluster_centers_
# array([[45.2, 30.1], [180.5, 60.8], [120.3, 180.2], [220.1, 200.4]])

# Quantise to bytes (positions are 0-255)
centroid_bytes = centroids.round().astype(int)
# [[45, 30], [181, 61], [120, 180], [220, 200]]
```

## Generating Z80 Data

```python
lines = ["centroid_table:"]
for i, (cx, cy) in enumerate(centroid_bytes):
    lines.append(f"  DEFB {cx}, {cy}  ; cluster {i}")

print("\n".join(lines))
```

Output:
```asm
centroid_table:
  DEFB 45, 30   ; cluster 0 (top-left hub)
  DEFB 181, 61  ; cluster 1 (top-right hub)
  DEFB 120, 180 ; cluster 2 (centre hub)
  DEFB 220, 200 ; cluster 3 (bottom-right hub)
```

## Finding Nearest Centroid in Z80

```asm
; Input: B=enemy_x, C=enemy_y
; Output: A=nearest cluster index (0-3)
; Uses: HL=centroid_table, DE=scratch

find_cluster:
    LD HL, centroid_table
    LD D, 4             ; 4 clusters
    LD E, 0xFF          ; best distance so far
    LD A, 0             ; best index
    LD B_idx, 0
.loop:
    ; compute Manhattan distance: |B - (HL)| + |C - (HL+1)|
    ; ... (subtract, abs, add, compare with E)
    ; if smaller, update E and A
    INC HL
    INC HL
    DEC D
    JR NZ, .loop
    RET
```

Manhattan distance (|dx| + |dy|) avoids multiply and is close enough to Euclidean for spatial clustering.

## Memory Cost

4 clusters × 2 bytes = 8 bytes. Even 16 clusters is only 32 bytes — negligible. The whole k-means model fits in a quarter of a register pair.

**On the Spectrum:** The patrol AI becomes: load centroid table address, run nearest-centroid routine (≈ 80 T-states for k=4), branch on result. The ML model is 8 bytes of data and 30 bytes of code.

---

# Data Collection for Game AI

A model is only as good as its training data. For game AI, data collection means recording gameplay sessions and labelling what happened.

## What to Record

Every frame (or every N frames), record the full game state:

```python
record = {
    "frame": frame_count,
    "player_x": player.x,
    "player_y": player.y,
    "enemy_x": enemy.x,
    "enemy_y": enemy.y,
    "player_health": player.health,
    "enemy_health": enemy.health,
    "bullet_active": bullet.active,
    "bullet_x": bullet.x if bullet.active else 0,
    "bullet_y": bullet.y if bullet.active else 0,
    "action": None  # to be labelled
}
```

Store as CSV or JSON. Recording at 50Hz for 10 minutes generates 30,000 rows — a reasonable starting dataset.

## Labelling Strategies

**Expert labelling:** A human watches the replay and labels each moment with the correct action. Accurate but slow and expensive.

**Outcome-based labelling:** Automatically label based on game outcomes. If a shot fired at frame N hit the player, label frame N as "fire = correct". If the enemy dodged a bullet at frame N, label as "dodge = correct".

**Behaviour cloning:** Record what a skilled human player (or a hand-tuned AI) does and treat those actions directly as labels. The model learns to imitate the expert.

```python
# Behaviour cloning: human's action IS the label
record["action"] = human_player.last_action  # "chase", "dodge", "patrol"
```

## Data Quality

Bad data produces bad models. Watch for:

- **Class imbalance:** if 90% of frames are `patrol`, the model never learns `dodge`. Undersample `patrol` or oversample `dodge` to balance.
- **Redundant frames:** consecutive frames are nearly identical. Sample every 5th frame to get more varied examples.
- **Noisy labels:** outcome-based labels sometimes misattribute — a dodge labelled as `correct` might have been lucky, not skilful.

## Augmentation

If data is scarce, augment it. Mirror all gameplay horizontally (flip x coordinates) — a shot from the left should mirror a shot from the right. This doubles your dataset size for free.

**On the Spectrum:** The game itself can be the recorder. Add a recording mode that dumps frame snapshots to tape or disk during development. Load these into Python on the PC for training. The recording code can be removed before shipping.

---

# Decision Tree Basics

A decision tree is a flowchart where each internal node asks a yes/no question about your data, each branch is the answer, and each leaf gives a final decision. You start at the root, answer questions until you reach a leaf, and that leaf is your prediction.

## How Splits Work

The tree is built by repeatedly splitting data into groups. At each step, the algorithm asks: "which question most cleanly separates my classes?" If you have gameplay records labelled `chase`, `dodge`, or `patrol`, a good split separates these labels as purely as possible.

A useful measure is **information gain** — how much does a split reduce uncertainty? A split that produces two groups, each containing mostly one class, gains a lot of information. A split that produces two equally mixed groups gains nothing.

For example, "player distance > 80 pixels?" might cleanly separate `chase` from `patrol` records. That's a high-gain split and gets chosen first.

## Game Example: Enemy Choosing an Action

In void-duel, an enemy ship has to decide each frame: chase the player, dodge incoming bullets, or patrol its zone. With a decision tree, the decision looks like this:

```
Is player distance < 60?
  Yes → Is own health < 30%?
           Yes → Dodge
           No  → Chase
  No  → Patrol
```

This tree was built from recorded matches where a human expert labelled what the ideal response was at each moment. After training, the tree captures those patterns automatically without you hand-coding every rule.

## Why Trees Work Well for Games

- The output is a human-readable set of rules — easy to debug and tweak.
- Inference is fast: just test a handful of conditions.
- They handle mixed inputs (distances, flags, percentages) without normalisation.

**On the Spectrum:** The final tree maps directly to Z80 compare and branch instructions (`CP n` / `JR C,offset`). No maths at runtime — just integer comparisons. A three-level tree might be six or eight instructions and run in under 50 clock cycles, well within a game's per-enemy budget.

---

# Exporting Decision Trees to Code

A trained sklearn tree can be exported as a series of if/else checks — no ML library needed at runtime. This is ideal for constrained targets like the ZX Spectrum.

## Python to If/Else

sklearn's `export_text` gives a readable tree, but for code generation use `tree_` attributes directly:

```python
from sklearn.tree import _tree

def tree_to_code(clf, feature_names):
    tree = clf.tree_
    def recurse(node, depth):
        indent = "  " * depth
        if tree.children_left[node] == _tree.TREE_LEAF:
            cls = tree.value[node].argmax()
            print(f"{indent}return {cls}")
        else:
            feat = feature_names[tree.feature[node]]
            thresh = int(tree.threshold[node])
            print(f"{indent}if {feat} <= {thresh}:")
            recurse(tree.children_left[node], depth + 1)
            print(f"{indent}else:")
            recurse(tree.children_right[node], depth + 1)
    recurse(0, 0)
```

## Exporting to Z80 Assembly

Once thresholds are known, each split becomes a `CP` + `JR` pair. The leaves become the action constants.

```asm
; Decision tree: choose action
; Input: B = player_dist, C = enemy_health
; Output: A = action (0=patrol, 1=chase, 2=dodge)

enemy_ai:
    LD A, B          ; load player_dist
    CP 60            ; is dist <= 60?
    JR NC, .patrol   ; no → patrol
    LD A, C          ; load enemy_health
    CP 30            ; is health <= 30?
    JR NC, .chase    ; no → chase
    LD A, 2          ; dodge
    RET
.chase:
    LD A, 1
    RET
.patrol:
    LD A, 0
    RET
```

This is 14 bytes and around 40 T-states — fast enough to run for four enemies per frame at 50Hz.

## Threshold Quantisation

Tree thresholds from sklearn are floating-point. Before export, multiply by your game's scale factor (e.g. distances in pixels 0–255 stay as-is; health 0.0–1.0 becomes 0–255 by multiplying by 256).

**On the Spectrum:** The entire decision tree becomes pure Z80 with no data structures, no loops, and no RAM beyond the registers. The ML model ceases to exist at runtime — only its logic remains.

---

# Decision Tree Training

Training a decision tree means finding the best set of questions (splits) from your data. The most common algorithm is **CART** — Classification and Regression Trees.

## CART and Gini Impurity

CART evaluates every possible split on every feature and picks the one with the lowest **Gini impurity** after the split. Gini impurity measures how often a randomly chosen element would be mislabelled if labelled randomly according to the class distribution in that node.

- Gini = 0: the node is perfectly pure (all one class).
- Gini = 0.5 (for two classes): maximally mixed.

The algorithm greedily picks the lowest-Gini split, creates two child nodes, and repeats recursively until some stopping condition is met (max depth reached, node too small, or Gini already zero).

## Pruning

A fully-grown tree will memorise training data. **Pruning** cuts back branches that don't generalise. Two approaches:

- **Pre-pruning:** stop splitting when a node is smaller than `min_samples_split` or the gain is below a threshold.
- **Post-pruning (cost-complexity pruning):** grow the full tree, then remove branches that improve generalisation on a validation set.

In sklearn: `DecisionTreeClassifier(max_depth=5, min_samples_leaf=10)`.

## Game Example: Training on Recorded Gameplay

You record 2,000 frames of void-duel gameplay. Each row is a snapshot: player position, enemy position, bullet positions, health values. Each row is labelled with the action an expert player used: `chase`, `dodge`, or `patrol`.

```python
from sklearn.tree import DecisionTreeClassifier
import pandas as pd

df = pd.read_csv("gameplay_sessions.csv")
X = df[["player_dist", "bullet_dist", "enemy_health", "player_angle"]]
y = df["action"]

clf = DecisionTreeClassifier(max_depth=5, min_samples_leaf=15)
clf.fit(X, y)
```

The resulting tree encodes the expert's decision logic. Max depth 5 prevents it memorising specific fights; min 15 samples per leaf keeps splits statistically meaningful.

**On the Spectrum:** Training always happens offline on a PC. The trained tree is then exported as code or data. The ZX Spectrum never runs CART — it only runs the final tree at game time.

---

# Difficulty Curves with Regression

Good games feel challenging but fair. Regression can map a player's demonstrated skill level to enemy aggressiveness — automatically calibrating difficulty without the designer hand-tuning each level.

## The Idea

Collect a signal for player skill: recent score rate, death count, average survival time, or accuracy. Map this to an AI aggressiveness parameter (fire rate, reaction speed, pursuit aggression) using a regression model trained on play-testing data.

The simplest version is linear: if the player is doing well, aggressiveness goes up. But linear feels mechanical — too abrupt. Regression can model smoother curves.

## Training Data

Play-testing produces rows like:

```
skill_score | ideal_aggression
0.1         | 12
0.3         | 18
0.5         | 30
0.7         | 48
0.9         | 70
```

"Ideal aggression" is labelled by a designer watching the test sessions: at this skill level, this aggression produced fun, close matches.

```python
from sklearn.linear_model import LinearRegression
import numpy as np

skill = np.array([[0.1],[0.3],[0.5],[0.7],[0.9]])
aggression = np.array([12, 18, 30, 48, 70])

lr = LinearRegression()
lr.fit(skill, aggression)

# At play session end, compute player skill and look up aggression
player_skill = compute_skill_score(recent_games)
new_aggression = lr.predict([[player_skill]])[0]
```

## Rolling Skill Score

Skill score shouldn't be computed once — it should roll. A weighted average of the last N seconds gives a smooth signal:

```python
skill_score = 0.7 * current_skill + 0.3 * previous_skill
```

This prevents sudden spikes changing difficulty mid-fight.

## Clamping

Regression outputs can go out of range. Always clamp: `aggression = max(5, min(100, predicted))`. Don't let the model produce negative fire rates or aggression beyond 100%.

**On the Spectrum:** Store the skill score as a single byte (0–255). Map it to aggressiveness with a 256-byte lookup table generated by your regression model offline. At game time: `LD A, (skill_score)` then a table lookup — one instruction to adjust difficulty.

---

# Evaluation Metrics

Accuracy alone often isn't enough. It doesn't tell you *how* your model is failing, and for imbalanced classes it can be completely misleading.

## Confusion Matrix

For a binary classifier (dodge / don't dodge), the confusion matrix shows:

|  | Predicted: Dodge | Predicted: No Dodge |
|---|---|---|
| **Actual: Dodge** | True Positive (TP) | False Negative (FN) |
| **Actual: No Dodge** | False Positive (FP) | True Negative (TN) |

```python
from sklearn.metrics import confusion_matrix, classification_report

y_pred = clf.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
```

## Precision and Recall

**Precision:** Of all the times the AI chose to dodge, how often was a dodge actually needed?
```
precision = TP / (TP + FP)
```
Low precision = dodging when you don't need to (wasteful).

**Recall:** Of all the times a dodge was actually needed, how often did the AI dodge?
```
recall = TP / (TP + FN)
```
Low recall = failing to dodge when needed (getting hit).

For game AI, you usually want high recall on dodge decisions — missing a necessary dodge is worse than a few unnecessary ones.

## Game-Specific Metrics

Beyond standard ML metrics, measure game outcomes:

- **Hit rate:** percentage of shots that connect. Combines aim quality, fire timing, and lead accuracy.
- **Survival time:** average number of frames the AI survives per match.
- **Kill rate:** average time to eliminate the player.
- **Dodge success rate:** when the AI chose to dodge, how often did it avoid the bullet?

These are harder to compute but more meaningful than raw prediction accuracy.

## Multi-Class Metrics

With three or more classes (chase/dodge/patrol), use macro-averaged precision and recall — average across all classes, treating each equally.

```python
print(classification_report(y_test, y_pred, target_names=["patrol", "chase", "dodge"]))
```

Watch for class imbalance: if 80% of labels are `patrol`, an AI that always says `patrol` gets 80% accuracy without being useful.

**On the Spectrum:** Build a test harness that replays recorded sessions through your exported Z80 AI routine (or its Python equivalent) and counts hits, dodges, and deaths. Run this after every change to catch regressions before flashing the ROM.

---

# Feature Selection

Feature selection is the process of choosing which inputs to include in your model — and which to leave out. Unlike PCA, which transforms features into new combinations, feature selection picks a subset of the original features directly.

## Why It Matters

More inputs means:
- More RAM to hold game state per enemy.
- More register loads before the AI routine.
- More noise — irrelevant features can hurt accuracy.
- Larger lookup tables if you're distilling to a LUT.

The goal is to keep only the features that actually help predict the right action.

## Methods

**Random Forest Importance:** Train a random forest and read `feature_importances_`. Features with low importance are candidates for removal.

```python
rf = RandomForestClassifier(n_estimators=100)
rf.fit(X_train, y_train)

for name, imp in sorted(zip(feature_names, rf.feature_importances_), key=lambda x: -x[1]):
    print(f"{name}: {imp:.3f}")
```

**Mutual Information:** Measures how much knowing feature X reduces uncertainty about the label. Available in sklearn:

```python
from sklearn.feature_selection import mutual_info_classif
scores = mutual_info_classif(X, y)
```

**Recursive Feature Elimination (RFE):** Train on all features, remove the least important, retrain, repeat until performance drops.

## Game Example: Does Ammo Count Matter?

You have 7 features. Feature importance from a random forest shows:

```
player_dist:    0.38
player_angle:   0.29
own_health:     0.18
bullet_nearby:  0.09
player_health:  0.04
ammo_remaining: 0.01
time_in_zone:   0.01
```

Ammo and time-in-zone contribute almost nothing. Removing them costs 2% accuracy but halves the input complexity. For game AI, that trade is almost always worth it.

The insight: the enemy doesn't need to know its ammo to decide whether to dodge a bullet. Those are independent decisions.

## Ablation Testing

Systematically remove one feature at a time, retrain, and measure accuracy. The features whose removal hurts most are the keepers.

**On the Spectrum:** Each feature removed is one fewer byte to read per AI call, one fewer register to manage, and potentially a much smaller LUT. Going from 7 features to 5 might halve your LUT size (5-bit index = 32 entries vs 7-bit = 128).

---

# Fixed-Point Arithmetic for Z80

The ZX Spectrum's Z80 processor has no floating-point unit. All maths is integer. For ML models that use weights and fractions — regression coefficients, distances, probabilities — you need **fixed-point arithmetic**.

## What is Fixed-Point?

Fixed-point represents a fractional number as an integer with an implied binary point. In **8.8 fixed-point**, a 16-bit value has 8 bits for the integer part and 8 bits for the fraction:

```
Value = raw_integer / 256
```

So the byte pair `0x01 0x80` represents `1 + 128/256 = 1.5`.

Range: 0 to 255.996 (unsigned 8.8). Precision: 1/256 ≈ 0.004.

## Multiply in Z80

Z80 has no hardware multiply. You build it from shifts and adds. Multiply A by constant K:

```asm
; A * 3 = A*2 + A
LD B, A
ADD A, A    ; A = A*2
ADD A, B    ; A = A*3
```

For a regression coefficient like `0.375` (= 3/8), multiply by 3 then shift right 3:

```asm
; A * 0.375 (= * 3/8)
LD B, A
ADD A, A    ; *2
ADD A, B    ; *3
SRL A       ; /2
SRL A       ; /2
SRL A       ; /2
```

## Multiply-Accumulate for Regression

A linear regression inference is: `result = w1*x1 + w2*x2 + b`. In Z80, with weights pre-scaled to 8-bit integers:

```asm
; result = w1*dist + w2*angle + bias
; Inputs: B=dist, C=angle
; Weights: W1=3, W2=5, BIAS=20 (pre-quantised from training)

enemy_fire_score:
    LD A, B         ; A = dist
    LD D, 3
    CALL mul8       ; A = dist * 3
    LD E, A
    LD A, C         ; A = angle
    LD D, 5
    CALL mul8       ; A = angle * 5
    ADD A, E        ; A = dist*3 + angle*5
    ADD A, 20       ; + bias
    CP 128          ; threshold check
    RET             ; carry set = fire
```

## Precision Trade-offs

More bits = more precision but slower and more RAM. For game AI, 8-bit precision is usually enough — enemy behaviour doesn't need to be accurate to 0.001, just directionally correct.

**On the Spectrum:** The entire 48KB RAM must be shared between game code, graphics, and AI. Keep AI data structures to tens of bytes, not kilobytes. 8-bit weights and 8.8 intermediates hit the sweet spot.

---

# Hierarchical Clustering

K-means requires you to choose k upfront. Hierarchical clustering builds a tree of nested clusters — the **dendrogram** — and lets you choose the number of clusters after the fact by cutting the tree at different heights.

## Agglomerative (Bottom-Up) Approach

Start with each data point as its own cluster. Repeatedly merge the two closest clusters until everything is one cluster. The merging history forms the dendrogram.

```python
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt

# Visualise the dendrogram
Z = linkage(X, method='ward')
dendrogram(Z)
plt.show()

# Cut to 4 clusters
clustering = AgglomerativeClustering(n_clusters=4, linkage='ward')
labels = clustering.fit_predict(X)
```

## Linkage Methods

How do you measure the distance between two clusters (not points)?

- **Single linkage:** distance of the two closest points.
- **Complete linkage:** distance of the two furthest points.
- **Ward:** minimises the total within-cluster variance. Usually best for compact, equal-sized clusters.

## Game Example: Grouping Enemy Types by Behaviour

Record behaviour vectors for 50 enemy configurations in void-duel: fire rate, movement speed, dodge frequency, range preference. Run agglomerative clustering to find natural families.

The dendrogram might reveal:
- **Level 2:** two broad groups (close-combat vs ranged)
- **Level 4:** four subtypes (rushers, snipers, circlers, defenders)

You choose the cut level based on what's useful for game design — do you want 2 enemy types or 4?

## Why Use Hierarchical Instead of K-Means?

- No need to precommit to k.
- Reveals structure at multiple scales.
- Better for small datasets (< 1000 points) where the dendrogram is readable.
- K-means is faster for large datasets.

**On the Spectrum:** Like k-means, only the final cluster assignments matter at runtime. The entire hierarchy is computed offline on a PC. The Spectrum only stores the resulting cluster label per enemy type — one byte per enemy configuration.

---

# K-Means Clustering Basics

K-means groups data into **k clusters** where each point belongs to the cluster with the nearest centre (**centroid**). It's unsupervised — no labels needed.

## The Algorithm

1. **Initialise:** Pick k random centroids.
2. **Assign:** Each data point is assigned to the nearest centroid.
3. **Update:** Each centroid moves to the mean position of all points assigned to it.
4. **Repeat** steps 2–3 until centroids stop moving (convergence).

```python
from sklearn.cluster import KMeans
import numpy as np

positions = np.array([...])  # (x, y) patrol positions from gameplay

kmeans = KMeans(n_clusters=4, random_state=42)
kmeans.fit(positions)

centroids = kmeans.cluster_centers_   # 4 (x, y) cluster centres
labels = kmeans.labels_               # which cluster each position belongs to
```

## Choosing K

There's no single right answer. Plot the **inertia** (sum of squared distances to centroids) for k = 1 to 10. Look for the "elbow" where adding more clusters gives diminishing returns.

## Game Example: Grouping Enemy Patrol Positions into Formations

In void-duel, enemies don't move randomly — they follow patrol patterns. You record 500 enemy positions across many game sessions. K-means with k=4 finds the four natural patrol hubs: top-left corner, centre-top, right flank, bottom corridor.

```python
kmeans = KMeans(n_clusters=4)
kmeans.fit(recorded_positions)

# Assign current enemy to nearest hub
current_pos = np.array([[120, 80]])
nearest_hub = kmeans.predict(current_pos)[0]
# → 2 (right flank)
```

Enemies are assigned a hub at spawn and patrol around it. The AI just needs to know its hub index — a single byte.

## Distance Measure

K-means uses Euclidean distance by default. For game positions this is natural. Ensure your x and y coordinates are on the same scale (both 0–255 for a Spectrum screen).

**On the Spectrum:** Store the four centroid coordinates as 8 bytes (4 × 2 bytes). At runtime, compute distance to each centroid (4 subtracts, 4 multiplies, 4 adds — or use a fast approximate distance without sqrt), find the minimum, and return the hub index. Roughly 50–80 T-states.

---

# Clustering Game States to Identify Play Styles

Unsupervised clustering can reveal natural groupings in player behaviour without anyone labelling them. Run k-means on gameplay metrics and let the algorithm find the play styles that actually exist in your data.

## What to Cluster

Aggregate stats per play session or per minute of play:

| Feature | What it captures |
|---|---|
| `shots_fired_per_sec` | aggression |
| `distance_to_enemy_avg` | range preference |
| `dodges_per_sec` | defensiveness |
| `zone_coverage` | exploration |
| `shot_accuracy` | precision vs spray |

Normalise each feature to 0–1 before clustering — features on different scales will dominate the distance calculation.

## Finding Play Styles

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(session_features)

kmeans = KMeans(n_clusters=3, random_state=0)
kmeans.fit(X_scaled)

# Cluster 0: high shots, low distance → Aggressive Rusher
# Cluster 1: low shots, high dodge → Defensive Evader
# Cluster 2: high coverage, medium everything → Tactical Explorer
```

The cluster labels come from inspecting the centroid values, not from labels you set.

## Using Play Styles in Game AI

Once you've identified three play styles, you can train three separate AI trees — one tuned to counter each style. At game start (or after 30 seconds), classify the current player and activate the appropriate counter-strategy.

```python
# After first 30 seconds of play
current_stats = extract_session_stats(last_30_sec)
current_scaled = scaler.transform([current_stats])
play_style = kmeans.predict(current_scaled)[0]
# → 0 (Aggressive Rusher) → use defensive counter AI
```

This creates an AI that adapts to the player without any hard-coded rules.

## Keeping Clusters Stable

K-means results vary by random initialisation. Use `KMeans(init='k-means++', n_init=10)` to run 10 initialisations and keep the best. This gives stable, reproducible clusters across training runs.

**On the Spectrum:** Player classification happens once (in the first 30 seconds). Store the result as a 2-bit value (4 styles max). The AI routine reads this byte and branches to the appropriate strategy table. Zero overhead after classification.

---

# Linear Regression Basics

Linear regression fits a straight line through data to predict a continuous value. The classic form is:

```
y = m*x + b
```

Where `m` is the slope, `b` is the intercept, `x` is your input feature, and `y` is the predicted output.

## Least Squares

The best line minimises the **sum of squared errors** — the squared differences between the predicted `y` and the actual `y` for each training example. This has an exact closed-form solution for one variable:

```
m = Σ((x - x̄)(y - ȳ)) / Σ((x - x̄)²)
b = ȳ - m * x̄
```

For multiple input features (multiple regression), the same principle extends to matrix form.

## Gradient Descent

For large datasets or many features, we solve iteratively instead. Start with `m = 0, b = 0`, then repeatedly nudge each parameter in the direction that reduces error:

```
m = m - learning_rate * (∂loss/∂m)
b = b - learning_rate * (∂loss/∂b)
```

Small learning rate = slow but stable. Large learning rate = fast but may overshoot.

## Game Example: Predicting Target Position

In void-duel, a bullet takes time to travel. If you aim at where the player *is*, you'll always miss a moving target. Aim at where the player *will be*.

Use linear regression on the last N frames of player position to predict position in K frames:

```python
from sklearn.linear_model import LinearRegression
import numpy as np

# Last 8 frames of player_x
frames = np.array([[0],[1],[2],[3],[4],[5],[6],[7]])
positions = np.array([100, 103, 106, 108, 111, 114, 116, 119])

lr = LinearRegression()
lr.fit(frames, positions)

# Predict where player will be in 5 more frames
future_frame = np.array([[12]])
predicted_x = lr.predict(future_frame)  # ≈ 135
```

The slope tells you the player's velocity. The prediction is: fire where they're heading.

**On the Spectrum:** The slope is computed offline or approximated at runtime with integer arithmetic: `velocity = (x_now - x_5_frames_ago) / 5`. Target = `x_now + velocity * bullet_travel_frames`. No library needed — just a multiply and add.

---

# Logistic Regression

Despite the name, logistic regression is a **classification** algorithm. Instead of predicting a continuous value, it predicts the probability that an input belongs to a class — typically 0 or 1.

## The Sigmoid Function

The core idea is to pass a linear combination of inputs through a sigmoid:

```
p = 1 / (1 + e^(-(m*x + b)))
```

The sigmoid squashes any real number into the range (0, 1). A large positive input gives p close to 1; a large negative gives p close to 0. The threshold is usually 0.5: predict class 1 if p > 0.5, else predict class 0.

## Decision Boundary

The decision boundary is the line (or hyperplane) where p = 0.5. Points on one side are predicted as class 1, points on the other as class 0. Logistic regression finds the boundary that best separates your labelled examples.

## Training

Logistic regression is trained with **maximum likelihood estimation** — find the parameters `m` and `b` that make the observed class labels as probable as possible. In practice this is done with gradient descent on the **binary cross-entropy loss**:

```
loss = -[y * log(p) + (1-y) * log(1-p)]
```

## Game Example: Should the AI Fire?

Not every frame is a good moment to fire. The shot might miss (bad angle, target moving fast), waste ammo, or expose the enemy. Logistic regression can model this as a binary decision.

Features: `distance_to_player`, `angle_error` (how far off-aim the enemy is). Label: 1 if the shot would have hit, 0 if it would have missed (from recorded gameplay).

```python
from sklearn.linear_model import LogisticRegression

X = df[["distance", "angle_error"]]
y = df["hit"]  # 1 = hit, 0 = miss

lr = LogisticRegression()
lr.fit(X, y)

# Current state: distance=80, angle_error=15
prob_hit = lr.predict_proba([[80, 15]])[0][1]
should_fire = prob_hit > 0.6  # fire if 60%+ chance of hitting
```

**On the Spectrum:** The full sigmoid is expensive. Instead, extract the trained coefficients, scale them to integers, and evaluate the linear part only. If `m1*dist + m2*angle > threshold`, fire. This is one multiply, one add, and one compare in Z80 — fast enough for every enemy every frame.

---

# Model Selection

Choosing the right algorithm for the job is a skill in itself. Different ML models have different strengths. Picking the wrong one leads to unnecessary complexity or poor performance.

## A Quick Decision Guide

| Task | Good choices | Avoid if... |
|---|---|---|
| Classify action from game state | Decision tree, random forest, SVM | Many similar classes with overlap |
| Predict continuous value (position, score) | Linear/polynomial regression | Relationship is highly non-linear |
| Group players or states | K-means, hierarchical clustering | You need probability estimates |
| Reduce input dimensions | PCA, feature selection | Interpretability matters |
| Adaptive difficulty | Regression, decision tree | You need sharp transitions |

## When to Use a Tree vs Regression vs Clustering

**Decision tree:** when you need discrete action choices and want the logic to be auditable. Easy to export to Z80 branch chains. Great first choice for enemy action selection.

**Regression:** when the output is continuous and should vary smoothly — aiming angle, fire probability, difficulty level. Exports to a multiply + compare.

**Clustering:** when you want to discover natural groupings you haven't pre-defined — player styles, patrol zones, enemy archetypes. Runs offline; outputs small lookup tables.

## Game AI Examples

- **"Which action should the enemy take?"** → Decision tree. Discrete output, auditable rules, fast Z80 export.
- **"Where will the player be in 5 frames?"** → Linear regression. Continuous output, velocity-based prediction.
- **"What kind of player am I facing?"** → K-means clustering. Discover styles from session history.
- **"Should I fire right now?"** → Logistic regression. Binary output with probability calibration.
- **"How aggressive should the AI be?"** → Regression. Maps skill score to aggression parameter smoothly.

## Start Simple

Always try the simplest model first. A depth-3 decision tree with 4 features might solve your problem. Only move to random forests, SVM, or boosting if the simple model clearly underperforms. Complexity has a cost — in development time, in code size, and in debugging.

**On the Spectrum:** The simpler the model, the smaller the Z80 footprint. A linear regression inference is 10–15 bytes of Z80. A lookup table is 64–256 bytes. A full decision tree is 50–200 bytes of branch logic. All are feasible; pick the one that fits your game's requirements.

---

# Model Distillation to Lookup Tables

Model distillation is the process of compressing a complex model's knowledge into a simpler, faster structure. The most extreme form for constrained hardware: distil the model into a lookup table (LUT).

## The Core Idea

Instead of running inference at runtime, pre-compute the model's output for every possible input combination. Store the results in a table. At runtime, just index into the table.

```
output = table[game_state_index]
```

This trades RAM for speed and simplicity. One memory read replaces all the maths.

## Building the LUT

1. Quantise your input space into discrete bins.
2. For every combination of bins, run the trained model and record the output.
3. Store the outputs as a flat byte array.

```python
actions = []
for dist_bin in range(8):    # 8 bins for distance
    for health_bin in range(4):  # 4 bins for health
        for angle_bin in range(8):  # 8 bins for angle
            dist = (dist_bin + 0.5) * 32        # centre of bin
            health = (health_bin + 0.5) * 64
            angle = (angle_bin + 0.5) * 32
            action = clf.predict([[dist, health, angle]])[0]
            actions.append(action)

# 256-entry table
lut = bytes(actions)
```

## Table Size

8 bins × 4 bins × 8 bins = 256 entries. One byte per entry (action code 0–3) = 256 bytes of ROM. That's very small.

The number of entries grows exponentially with features. 4 features × 8 bins each = 4096 entries = 4KB. Still manageable. 6 features = 32KB — too big for many scenarios.

## Game Example: 256-Entry LUT for void-duel

State: `dist_bin` (3 bits, 0-7), `health_bin` (2 bits, 0-3), `angle_bin` (3 bits, 0-7).

Index = `dist_bin << 5 | health_bin << 3 | angle_bin`.

```asm
; A = dist_bin, B = health_bin, C = angle_bin
; Output: A = action

enemy_action:
    SLA A           ; dist_bin << 5: A = A * 32
    SLA A
    SLA A
    SLA A
    SLA A
    LD D, B
    SLA D           ; health_bin << 3
    SLA D
    SLA D
    OR D
    OR C            ; combine all three bin indices
    LD HL, action_lut
    ADD HL, A       ; HL = table + index (note: use 16-bit add)
    LD A, (HL)      ; fetch action
    RET

action_lut:
    DEFB 0, 1, 1, 2, ...  ; 256 bytes
```

**On the Spectrum:** This is the gold standard for game AI on the Spectrum. 256 bytes of ROM, ~15 T-states of runtime. The entire ML model vanishes at runtime — it lives on as a byte array.

---

# Overfitting and Underfitting

The central tension in ML is between a model that's too simple and one that's too complex.

## Underfitting (High Bias)

An underfit model is too simple to capture the real pattern in the data. It makes the same mistake consistently — a systematic error. This is called **high bias**.

Example: a depth-1 decision tree that only checks "is the player close?". It ignores health, bullets, and everything else. It always chases, always patrols — never sophisticated enough to actually play well. It fails on training data *and* test data.

Symptoms: low training accuracy, low test accuracy. The gap between them is small — the model is equally bad at everything.

## Overfitting (High Variance)

An overfit model has memorised the training data. It fits training examples perfectly but has learned the noise rather than the signal. This is **high variance**.

Example: a depth-20 tree that has a different branch for nearly every game scenario in the training sessions. It's perfect against those players but fails against anyone new. Tiny changes in game state send it down completely wrong branches.

Symptoms: high training accuracy, much lower test accuracy. The gap between them is large.

## The Bias-Variance Tradeoff

As model complexity increases:
- Bias decreases (model can fit more complex patterns)
- Variance increases (model is more sensitive to training data specifics)

The sweet spot is somewhere in the middle. For decision trees, `max_depth` controls this directly.

```
Depth 1: high bias, low variance (underfit)
Depth 5: moderate bias, moderate variance (good)
Depth 20: low bias, high variance (overfit)
```

## Complexity Curves

Plot training accuracy and validation accuracy against model complexity (depth):

- Underfit region: both curves are low.
- Sweet spot: both curves are high and close together.
- Overfit region: training accuracy is high but validation accuracy drops.

The sweet spot is where validation accuracy peaks.

## Game Example

An AI that memorises one player is overfit. An AI that just always charges is underfit. You want an AI that's learned the *principles* of the game — when to be aggressive, when to dodge, when to patrol — not specific session memories.

**On the Spectrum:** An underfit AI is short Z80 code but boring. An overfit AI is too much code (deep tree) for too little generalisation. The sweet spot tree is 3–5 levels deep, exports to about 30–60 bytes of Z80 branch logic.

---

# PCA Basics

Principal Component Analysis (PCA) reduces many input features to a smaller set while keeping as much information as possible. It finds new axes — **principal components** — that capture the most variance in the data.

## The Core Idea

Imagine your data is a cloud of points in 12-dimensional space (12 game state variables). PCA finds the direction in which the data varies most — that's the first principal component. The second is the direction of second most variance, perpendicular to the first. And so on.

You then project your data onto just the first 2, 3, or 4 components, discarding the dimensions that carry the least variance.

## In Practice

```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Standardise first — PCA is sensitive to scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=4)
pca.fit(X_scaled)

# How much variance does each component explain?
print(pca.explained_variance_ratio_)
# [0.52, 0.21, 0.12, 0.07]  → 4 components explain 92% of variance

X_reduced = pca.transform(X_scaled)  # shape: (n_samples, 4)
```

## Game Example: Reducing 12 Game State Variables to 4 for AI Input

An enemy AI might have access to: player_x, player_y, player_vx, player_vy, player_health, player_ammo, enemy_x, enemy_y, enemy_health, bullet1_x, bullet1_y, bullet_active.

That's 12 numbers. But many are correlated — player_x and enemy_x together form relative_distance; player_vx and player_vy form velocity magnitude and direction. PCA finds these natural combinations automatically.

After PCA, the AI gets 4 numbers instead of 12. These 4 numbers capture 92% of the variation in game state. The AI runs faster, uses less memory, and often performs just as well (sometimes better — less noise in the input).

## What Do Components Mean?

PCA components are linear combinations of original features. The first might be roughly "how aggressive is the situation" (weighted sum of distance, health gap, bullet activity). They're often interpretable, but not always.

**On the Spectrum:** Fewer inputs means fewer register loads before running the AI. If PCA reduces to 4 components, the AI reads 4 bytes, not 12. The PCA transform itself is pre-baked into the lookup table or model — no matrix multiply at runtime.

---

# PCA for Memory-Constrained Platforms

PCA's dimensionality reduction isn't just about computation — it's also a compression tool. Fewer features means smaller lookup tables, fewer registers consumed, and leaner AI state.

## The Memory Argument

An AI that reads 12 byte-sized inputs needs 12 bytes of state per enemy. Multiply by 6 enemies and that's 72 bytes of game-state working memory. On a 48KB machine shared with graphics, code, and audio, every byte counts.

PCA to 4 components cuts that to 24 bytes — a third of the footprint. More importantly, the action lookup table shrinks dramatically.

## Fitting Game State into Registers

The Z80 has four general-purpose 8-bit registers available during a routine: A, B, C, D (E is often used as a temporary). That's 4 bytes.

If your AI decision can be driven by 4 principal components, each fitting in a register, the AI state is literally just the register file — no RAM load at all.

```asm
; PC1 in A: aggression index (distance + health gap)
; PC2 in B: threat index (bullets nearby + relative speed)
; PC3 in C: opportunity index (ammo + angle accuracy)
; PC4 in D: momentum index (recent movement pattern)

; Decision tree on 4 registers — zero RAM reads
enemy_ai:
    CP 80           ; PC1 > 80? (high aggression situation)
    JR NC, .aggressive_branch
    ...
```

## Computing PCA at Build Time

You never run PCA on the Spectrum. Instead:

1. Train PCA offline on your gameplay dataset.
2. For each quantised game state you care about, pre-compute its 4 component values.
3. Quantise those components to bytes.
4. Store the result as a lookup table or bake it into your AI decision tables.

The Spectrum code just reads pre-computed values.

## Variance Retention as a Design Choice

Choosing how many components to keep is a tradeoff between fidelity and cost. Plot cumulative explained variance:

```python
import numpy as np
cumulative = np.cumsum(pca.explained_variance_ratio_)
# [0.52, 0.73, 0.85, 0.92, 0.96, ...]
```

If 4 components give 92% variance, you lose 8% of the information but gain dramatic simplicity. For game AI, 90–95% is usually fine.

**On the Spectrum:** The sweet spot for void-duel is likely 3–4 components. That matches the register count, fits in a byte-indexed LUT, and captures enough game state to make meaningful decisions.

---

# Polynomial Regression

Linear regression fits a straight line. But many real relationships are curved. **Polynomial regression** fits curves by adding powers of the input features.

## How it Works

Instead of `y = m*x + b`, use:

```
y = a*x² + b*x + c   (degree 2, quadratic)
y = a*x³ + b*x² + c*x + d   (degree 3, cubic)
```

The trick is that this is still linear regression — linear in the *coefficients* (`a`, `b`, `c`). You just transform your features first:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

poly_model = Pipeline([
    ("poly", PolynomialFeatures(degree=2)),
    ("lr", LinearRegression())
])
poly_model.fit(X_train, y_train)
```

## Degree Selection

- Degree 1: straight line, underfits most curves.
- Degree 2: parabola, good for many physical motions.
- Degree 3+: very flexible but overfits quickly on small datasets.

Use cross-validation to find the degree where validation error stops improving.

## Game Example: Non-Linear Projectile Paths

Void-duel could add gravity or wind. A bullet fired at angle θ with speed v follows a parabolic path. If you want the enemy to lead its aim to account for the curved trajectory, you need to predict where the target will be under that curve.

Polynomial regression can learn this from simulated trajectory data:

```python
# x_offset over time under gravity
time_steps = np.array([0, 1, 2, 3, 4, 5]).reshape(-1, 1)
x_positions = np.array([0, 8, 15, 21, 26, 30])  # slowing from drag
```

A degree-2 fit captures the deceleration curve. The enemy uses the predicted x at `t = bullet_travel_time` to aim.

## Pre-computing the Curve

You don't need the full regression at runtime. Compute the trajectory curve offline for a fixed launch angle and speed, store it as a table of (time → x_offset) byte pairs, and look it up at game time.

**On the Spectrum:** A quadratic `y = a*t² + b*t` can be computed in Z80 with two multiplies and two adds if `a` and `b` are small integers. Or precompute the entire 16-step trajectory as a 16-byte table in ROM — no maths at runtime, just indexed reads.

---

# Quantisation

Quantisation maps continuous values to discrete bins. It's what makes lookup tables feasible — instead of 256 distinct distance values each requiring a separate table entry, you group them into 8 bins and only need 8 entries per other dimension.

## Why Quantise?

A continuous input has infinite possible values. A byte input has 256. A 3-bit input has 8. Every bit you quantise away halves the table size. Going from 8-bit inputs to 3-bit inputs reduces a single-feature table from 256 entries to 8.

The tradeoff: coarser bins means less precision. Distance bins of 32 pixels mean the AI treats "player at 64" the same as "player at 95". This is usually fine for game AI — these situations call for similar responses anyway.

## How to Quantise

**Equal-width bins:** divide the value range into equal segments.

```python
def quantise(value, num_bins, value_max=255):
    bin_size = value_max // num_bins
    return min(value // bin_size, num_bins - 1)

# Distance 0-255 → 8 bins
bin = quantise(87, num_bins=8)  # → 2 (87 // 32 = 2)
```

**Percentile bins:** use data-driven bins so each bin has roughly equal training examples. Useful when your data is skewed — most distances might be 40-120, rarely 200+.

```python
import numpy as np
percentiles = np.percentile(distances, [12.5, 25, 37.5, 50, 62.5, 75, 87.5])
```

## Game Example: Distance and Angle Bins

Player distance 0–255 → 8 bins (32 pixels each):
- Bin 0: 0–31 (point-blank)
- Bin 1: 32–63 (close)
- Bin 2: 64–95 (medium-close)
- ...
- Bin 7: 224–255 (far)

Player angle relative to enemy aim 0–255 (full circle) → 8 bins (45° each):
- Bin 0: 0–31 (straight ahead, good aim)
- Bin 3–4: 96–159 (side shot)
- Bin 7: 224–255 (almost behind, very hard shot)

Combined: 8 distance bins × 8 angle bins = 64 table entries. That's 64 bytes for a fire-decision LUT — trivially small.

## Choosing Bin Count

More bins = finer control but larger table. Start with the smallest number that gives acceptable AI behaviour. 4–8 bins per feature is usually enough.

For a 3-feature LUT, aim for total entries ≤ 256. Three 6-bin features give 216 entries; three 7-bin features give 343 — too many.

**On the Spectrum:** The quantisation step in Z80 is a right shift. 8 bins from a byte: `SRL A / SRL A / SRL A` — 3 instructions, shifts out the bottom 5 bits, leaving a 3-bit bin index. Fast and simple.

---

# Random Forest Basics

A random forest is a collection of decision trees that each vote on the final answer. Instead of trusting a single tree, you train many trees on slightly different subsets of data, then take the majority vote. This usually beats any single tree.

## Bagging

Each tree in the forest is trained on a **bootstrap sample** — a random sample of the training data with replacement. Some rows appear twice, others not at all. This means each tree sees a slightly different dataset and learns slightly different splits.

Additionally, each split only considers a random subset of features (typically sqrt(n_features)). This decorrelates the trees: if one strong feature would dominate every tree, this sampling breaks that dominance.

## Voting

At inference time, every tree in the forest produces a class prediction. The forest outputs whichever class gets the most votes. More trees = more stable predictions. Typical forest sizes: 100–500 trees.

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100, max_depth=5)
rf.fit(X_train, y_train)
print(rf.predict([[55, 20, 0.8, 90]]))  # one game state
```

## Game Example: Enemy Personality Voting

Imagine each tree in the forest represents a different enemy "personality" — an aggressive tree, a cautious tree, a territorial tree. Each tree casts a vote for the best action given the current game state. The action with the most votes is what the enemy actually does.

This creates emergent, mixed behaviour: the enemy isn't purely aggressive or purely cautious. Against an experienced player, more cautious votes win. Against a reckless player, aggressive votes dominate.

You don't design these personalities — they emerge naturally from trees trained on different slices of gameplay data.

## Feature Importance

A useful side effect: forests give you feature importance scores — how often each feature was used for a split, weighted by how much it improved purity. This tells you which game state inputs actually drive decisions.

**On the Spectrum:** A full random forest doesn't run on the Spectrum live. Instead, distil it: find what the forest predicts across all quantised game states, store that as a lookup table, and use that table at runtime. The forest's collective wisdom is baked in at build time.

---

# State Encoding as Feature Vectors

A machine learning model takes a **feature vector** — a fixed-length list of numbers — as input. Converting a live game state into such a vector is called encoding. Getting this right is foundational.

## What to Encode

Every piece of information the AI needs must be captured as a number. In void-duel, a minimal encoding might be:

| Index | Feature | Raw | Encoded |
|---|---|---|---|
| 0 | `player_x` | 0–255 | 0–255 (byte) |
| 1 | `player_y` | 0–191 | 0–191 (byte) |
| 2 | `enemy_x` | 0–255 | 0–255 (byte) |
| 3 | `enemy_y` | 0–191 | 0–191 (byte) |
| 4 | `bullet_active` | boolean | 0 or 1 |
| 5 | `player_health` | 0–100% | 0–255 (scaled) |

Six values → six bytes → one feature vector.

## Normalisation

Many ML models (SVM, regression, neural nets) expect inputs on a similar scale. Values from 0 to 255 and values from 0 to 1 in the same vector cause the large-range features to dominate.

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)  # all values now 0.0–1.0
```

Decision trees don't need normalisation (they only compare thresholds), but most other models do.

## Derived Features vs Raw

Raw coordinates are less useful than relative ones:

```python
df["rel_x"] = df["player_x"] - df["enemy_x"]   # signed distance
df["rel_y"] = df["player_y"] - df["enemy_y"]
df["distance"] = np.sqrt(df["rel_x"]**2 + df["rel_y"]**2)
df["angle"] = np.arctan2(df["rel_y"], df["rel_x"]) * 128 / np.pi  # scaled to byte
```

The model learns from where the player is *relative to the enemy*, not where each is in screen coordinates.

## Fixed-Length Requirement

Every row in your training data must have exactly the same features in exactly the same order. If a bullet doesn't exist, encode `bullet_x = 0, bullet_y = 0, bullet_active = 0`. Never omit features for absent objects.

**On the Spectrum:** The encoding is a memory layout. Define a fixed 8-byte struct in RAM: `ENEMY_STATE: DEFB 0, 0, 0, 0, 0, 0, 0, 0`. The game loop fills it every frame. The AI routine reads from this struct — clean, predictable, fast.

---

# SVM Basics

A Support Vector Machine (SVM) finds the boundary between two classes that has the **largest margin** — the widest possible gap between the boundary line and the nearest training examples.

## The Hyperplane and Margin

In 2D, a "hyperplane" is just a line. In higher dimensions, it's a plane or higher-dimensional surface. The SVM finds the line that:
1. Correctly separates the two classes.
2. Is as far as possible from the nearest example of each class.

Those nearest examples are the **support vectors** — the data points that define the margin. The SVM ignores everything else.

## Why Maximum Margin?

A larger margin means the boundary generalises better. A line squeezed close to the training data is brittle — small changes in new data push it over the boundary. A line with wide margins has more room to absorb variation.

```python
from sklearn.svm import SVC

svm = SVC(kernel='rbf', C=1.0)  # radial basis function kernel
svm.fit(X_train, y_train)
print(svm.score(X_test, y_test))
```

## The Kernel Trick

Sometimes data isn't linearly separable — no straight line divides the classes. The kernel trick maps data into a higher-dimensional space where it *is* separable, without explicitly computing that space.

Common kernels:
- **Linear:** simple, fast. Good when classes are nearly separable.
- **RBF (radial basis function):** handles complex, curved boundaries.
- **Polynomial:** good for structured patterns.

## Game Example: Drawing the Line Between "Dodge" and "Attack"

In void-duel, for any game state defined by (distance, angle), the right decision is either dodge or attack. Plot 1000 labelled frames on these two axes — most dodge examples cluster at close distance + bad angle; most attack examples cluster at wider distance + good angle.

An SVM finds the curved boundary (with RBF kernel) that best divides them. This boundary is more precise than a decision tree split, which must be axis-aligned (a horizontal or vertical line in feature space).

**On the Spectrum:** SVMs don't export as cleanly as trees. The decision function is `sign(w·x + b)` for a linear SVM, which is a dot product — doable in Z80. For non-linear kernels, distil to a LUT: evaluate the SVM offline for all quantised states, store the results.

---

# Multi-Class SVM for Action Selection

SVMs are naturally binary classifiers. For more than two classes — like chase, dodge, patrol, attack, retreat — you need to extend them.

## One-vs-Rest (OvR)

Train one SVM per class. Each SVM answers: "is this class or not?" Pick the class whose SVM gives the highest confidence score.

For 5 classes: 5 SVMs. At inference, run all 5 and pick the argmax.

```python
from sklearn.svm import SVC

svm_ovr = SVC(kernel='rbf', decision_function_shape='ovr')
svm_ovr.fit(X_train, y_train)
prediction = svm_ovr.predict([[dist, angle, health, bullet]])
```

## One-vs-One (OvO)

Train one SVM for every pair of classes. For 5 classes: 10 SVMs. Each votes. The class with the most votes wins.

OvO trains smaller, more specialised SVMs and often performs better, but needs more classifiers.

```python
svm_ovo = SVC(kernel='rbf', decision_function_shape='ovo')
```

sklearn's `SVC` uses OvO by default.

## Game Example: Classifying Game State into 5 Actions

Your training data has 5 action labels: chase (0), dodge (1), patrol (2), attack (3), retreat (4). Each row is a feature vector of game state.

```python
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

model = Pipeline([
    ("scale", StandardScaler()),
    ("svm", SVC(kernel='rbf', C=2.0, gamma='scale'))
])
model.fit(X_train, y_train)
score = model.score(X_test, y_test)
# Typically 5–15% better than a decision tree for well-separated classes
```

## When SVM Beats Trees

- When the decision boundary is curved and smooth (not axis-aligned).
- When data is high-dimensional relative to the number of examples.
- When you have large margins between classes in feature space.

When trees beat SVMs:
- When you need the exported logic to be readable.
- When direct Z80 export is required (no kernel computation at runtime).

## Export Strategy

For Z80, distil the multi-class SVM to a LUT:

```python
lut = []
for state_index in range(256):
    state = decode_state(state_index)
    action = model.predict([state])[0]
    lut.append(action)
```

256 bytes, one read at runtime. The SVM complexity disappears.

**On the Spectrum:** SVMs are powerful training tools, not runtime tools. Use them to find better decision boundaries than a tree can, then bake the result into a LUT. You get SVM accuracy at tree speed.

---

# Train-Test Split

You can't evaluate how well a model generalises by testing it on the same data it was trained on. A model can memorise training data and score 100% — then fail completely on new data. The train-test split solves this.

## The Basic Split

Reserve some data for testing before training. Common split: 80% training, 20% testing.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

clf.fit(X_train, y_train)
score = clf.score(X_test, y_test)  # never seen during training
```

The `random_state` makes the split reproducible. Without it, you'd get different results each run.

## Why 80/20?

More training data usually means a better model. More test data gives a more reliable estimate of performance. 80/20 is a common default, not a law. For small datasets (< 500 rows), use cross-validation instead.

## Cross-Validation

Instead of one split, divide data into k folds. Train on k-1 folds, test on the remaining fold. Repeat k times, each time with a different test fold. Average the k scores.

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(clf, X, y, cv=5)  # 5-fold CV
print(f"Accuracy: {scores.mean():.2f} ± {scores.std():.2f}")
```

5-fold CV gives 5 estimates of accuracy. The mean and standard deviation tell you both the expected performance and how stable it is.

## Game Example: Training on Recorded Games, Testing on Held-Out Matches

You have 50 recorded void-duel sessions. You train your enemy AI on 40 sessions and test on the remaining 10. If the model scores 88% on the training set but only 62% on the test set, that's a sign of overfitting — the AI learned the specific players in the training set, not general game strategy.

The held-out sessions are your ground truth. Never look at them during development. They're the final exam.

## Data Leakage

A subtle mistake: if you normalise data using the full dataset before splitting, the test set's statistics have leaked into training. Always fit scalers, PCA, and other preprocessors on training data only, then apply them to the test set.

```python
scaler.fit(X_train)            # fit only on training
X_train_s = scaler.transform(X_train)
X_test_s  = scaler.transform(X_test)   # apply same transform
```

**On the Spectrum:** The train-test split is a development-time tool only. The Spectrum runs the trained model. But keeping held-out test sessions as Z80 playback recordings is useful — you can replay them through your exported AI to verify performance before shipping.

---

# Feature Engineering for Game State

A decision tree (or any ML model) is only as good as the inputs you give it. **Feature engineering** is the process of deciding what information to extract from the game state and how to represent it.

## What is a Feature?

A feature is a single measurable property of your input data. For a game AI, features are numbers that describe what's happening right now: distances, angles, health values, flags.

## Candidate Features for void-duel

| Feature | Type | Range | Useful because... |
|---|---|---|---|
| `player_dist` | continuous | 0–360 | Drives chase vs patrol |
| `player_angle` | continuous | 0–255 | Affects aim accuracy |
| `own_health` | continuous | 0–255 | Triggers retreat/dodge |
| `player_health` | continuous | 0–255 | Signals aggression opportunity |
| `bullet_nearby` | boolean | 0 or 1 | Immediate dodge trigger |
| `ammo_remaining` | continuous | 0–8 | Affects fire decision |
| `time_in_zone` | continuous | 0–255 | Patrol drift correction |

## Feature Selection Matters

More features isn't always better. Irrelevant features add noise and can create spurious splits — your tree might learn "only dodge if ammo is odd", which is nonsense. Use feature importance from a random forest to identify which inputs actually drive good decisions:

```python
importances = rf.feature_importances_
for name, score in zip(feature_names, importances):
    print(f"{name}: {score:.3f}")
```

Often you'll find that 3–4 features do 90% of the work.

## Derived Features

Sometimes the raw values aren't as useful as combinations. Relative angle to the player — the difference between the enemy's facing direction and the direction to the player — is more useful than absolute positions separately.

```python
df["rel_angle"] = (df["player_angle"] - df["enemy_facing"]) % 256
```

## Feature Representation

Tree splits work on raw numbers, but make sure units are consistent. Keep distances in the same pixel scale. Health should be 0–255 (a byte). Boolean flags work as 0/1.

**On the Spectrum:** Fewer features means fewer registers to load before the tree runs. If your tree only needs `B` (distance) and `C` (health), those are already available from enemy state. Six features would need six loads before the first comparison — small but real cost.

---

# Overfitting in Decision Trees

Overfitting is when a model learns the training data too well — including its noise and quirks — and then performs poorly on new, unseen data. Decision trees are especially prone to this because they can grow deep enough to memorise every single training example.

## What Overfitting Looks Like

An overfit tree has very deep branches that split on tiny differences. Instead of learning "chase when the player is close", it might learn "chase when the player is at exactly pixel 47 and health is exactly 78 and frame count is divisible by 3". That rule was true in the training data but is useless in general.

You'll see it as: high accuracy on training data, low accuracy on a held-out test set.

## Game Example: Perfect Against One Player, Terrible Against Others

You train an enemy AI exclusively on recordings of one player. That player always circles left before firing. The tree learns this quirk deeply. The AI becomes perfect against Player A — it anticipates their pattern exactly.

Then Player B sits down. Player B circles right. The AI never saw this pattern and collapses — it keeps making the same move expecting a left circle that never comes. Accuracy drops from 92% to 51%.

This is overfitting. The model memorised a player, not the game.

## How to Fix It

**Max depth:** `max_depth=4` stops the tree from growing too specific. Shallower trees generalise better.

**Min samples per leaf:** `min_samples_leaf=20` prevents splits on tiny subgroups.

**Pruning:** After training, remove branches that improve test accuracy.

**More diverse training data:** Record many different players across different difficulty settings. The more varied the training data, the harder it is for the tree to memorise any single pattern.

```python
# Regularised tree — harder to overfit
clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, min_impurity_decrease=0.01)
```

**On the Spectrum:** An overfit tree also means a deeper tree with more branches — more Z80 instructions and more code bytes. Pruning for generalisation has a direct payoff in code size too.

---

# Running Inference on Z80

"Running inference" on a Z80 means executing the trained model's decision logic in assembly. Depending on how the model was distilled, this might be a table lookup, a decision tree, or a simple linear expression.

## Option 1: Lookup Table — One Instruction

The fastest possible inference: a single indexed memory read.

```asm
; Assume A = packed state index (0-255)
; Returns: A = action (0=patrol, 1=chase, 2=dodge, 3=attack)

enemy_action:
    LD HL, action_lut
    LD D, 0
    LD E, A
    ADD HL, DE      ; HL = &action_lut[state_index]
    LD A, (HL)      ; A = action
    RET
```

Runtime: ~30 T-states. The quantisation to build the index is extra (see `quantisation.md`), typically another 20–40 T-states.

## Option 2: Decision Tree as CP/JR Chains

Export a trained tree directly as compare-and-branch:

```asm
; Input: B=dist, C=health
; Output: A=action

enemy_ai:
    LD A, B
    CP 64           ; dist <= 64?
    JR NC, .far

.near:
    LD A, C
    CP 80           ; health <= 80?
    JR NC, .chase
    LD A, 2         ; dodge (low health, close player)
    RET

.chase:
    LD A, 1         ; chase
    RET

.far:
    LD A, 0         ; patrol
    RET
```

Runtime: 4–12 T-states per decision depending on depth. Code size: about 5–8 bytes per tree node.

## Option 3: Linear Expression

For a logistic regression fire decision:

```asm
; Compute: score = dist*(-3) + angle*(-2) + 200
; Fire if score > 128

fire_decision:
    LD A, B         ; dist
    LD D, A
    ADD A, D
    ADD A, D        ; A = dist*3
    NEG             ; A = -dist*3 (approx)
    LD E, A
    LD A, C         ; angle
    ADD A, C        ; A = angle*2
    NEG
    ADD A, E        ; A = -dist*3 - angle*2
    ADD A, 200      ; + bias
    CP 128          ; threshold
    RET             ; carry flag = fire
```

## Timing Budget

At 50Hz, one frame = 69,888 T-states. For 4 enemies running AI every frame:

- LUT inference: 4 × 50 T-states = 200 T-states (<0.3% of budget)
- Tree (depth 4): 4 × 60 T-states = 240 T-states
- Linear (2 weights): 4 × 80 T-states = 320 T-states

All three are negligible. The Spectrum can easily afford multiple AI models per frame.

**On the Spectrum:** The choice between LUT, tree, and linear isn't driven by speed — they're all fast enough. It's driven by code size, RAM, and how smoothly the AI should behave. LUT is most flexible; tree is most readable; linear is most compact.