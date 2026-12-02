"""boost.py — Train dragon AI AdaBoost classifier, export health-bracket C constants."""

import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

FIXED_SHIFT = 256  # 8.8 fixed-point

# Health bracket boundaries (raw, not fixed-point — health is 0-100 integer)
HEALTH_LOW_THRESH = 33
HEALTH_HIGH_THRESH = 66


def generate_data(n=200, seed=42):
    rng = np.random.default_rng(seed)
    health = rng.integers(0, 101, n).astype(float)
    dist = rng.integers(0, 41, n).astype(float)
    score = rng.integers(0, 501, n).astype(float)

    labels = np.full(n, 0)  # default: aggressive

    # Low health → retreat
    labels[health < HEALTH_LOW_THRESH] = 2

    # Medium health + close → defensive
    mid = (health >= HEALTH_LOW_THRESH) & (health < HEALTH_HIGH_THRESH)
    labels[mid & (dist < 15)] = 1

    # High score makes dragon more aggressive (lowers retreat threshold by ~5)
    high_score = score > 300
    labels[(health < HEALTH_LOW_THRESH + 5) & high_score] = 2

    X = np.column_stack([health, dist, score])
    return X, labels


def main():
    X, y = generate_data()

    stump = DecisionTreeClassifier(max_depth=1)
    clf = AdaBoostClassifier(estimator=stump, n_estimators=10, random_state=42)
    clf.fit(X, y)
    acc = clf.score(X, y)

    # Derive bracket behaviour by evaluating on representative samples
    # Low health bracket: health=15, dist=20, score=250
    # Med health bracket: health=50, dist=10, score=250
    # High health bracket: health=85, dist=20, score=250
    samples = np.array([
        [15.0, 20.0, 250.0],
        [50.0, 10.0, 250.0],
        [85.0, 20.0, 250.0],
    ])
    preds = clf.predict(samples)
    class_names = ["aggressive", "defensive", "retreat"]

    low_behaviour = int(preds[0])
    med_behaviour = int(preds[1])
    high_behaviour = int(preds[2])

    print("/* boost.py — AdaBoostClassifier dragon AI")
    print(f"   n_estimators=10, stump max_depth=1")
    print(f"   Training accuracy: {acc:.2f}")
    print("   Features: health (0-100), dist_to_player (0-40), player_score (0-500)")
    print("   Labels:   0=aggressive, 1=defensive, 2=retreat")
    print()
    print("   Health bracket predictions (representative samples):")
    print(f"     low  health (15): {class_names[low_behaviour]}")
    print(f"     med  health (50): {class_names[med_behaviour]}")
    print(f"     high health (85): {class_names[high_behaviour]}")
    print("*/")
    print()
    print(f"#define DRAGON_HEALTH_LOW_THRESH   {HEALTH_LOW_THRESH}")
    print(f"#define DRAGON_HEALTH_HIGH_THRESH  {HEALTH_HIGH_THRESH}")
    print()
    print(f"#define DRAGON_BEHAVIOUR_LOW    {low_behaviour}  /* {class_names[low_behaviour]} */")
    print(f"#define DRAGON_BEHAVIOUR_MED    {med_behaviour}  /* {class_names[med_behaviour]} */")
    print(f"#define DRAGON_BEHAVIOUR_HIGH   {high_behaviour}  /* {class_names[high_behaviour]} */")
    print()
    print("/* Dragon decide macro — returns behaviour constant for current health */")
    print("#define DRAGON_DECIDE(health) \\")
    print("    ((health) < DRAGON_HEALTH_LOW_THRESH  ? DRAGON_BEHAVIOUR_LOW  : \\")
    print("     (health) < DRAGON_HEALTH_HIGH_THRESH ? DRAGON_BEHAVIOUR_MED  : \\")
    print("                                            DRAGON_BEHAVIOUR_HIGH)")


if __name__ == "__main__":
    main()
