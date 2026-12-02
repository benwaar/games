"""decision_tree.py — Train grunt AI decision tree, export as C if/else body."""

import numpy as np
from sklearn.tree import DecisionTreeClassifier

FIXED_SHIFT = 256  # 8.8 fixed-point: multiply by 256


def generate_data(n=200, seed=42):
    rng = np.random.default_rng(seed)
    dx = rng.integers(-32, 33, n).astype(float)
    dy = rng.integers(-24, 25, n).astype(float)
    firing = rng.integers(0, 2, n).astype(float)

    labels = np.full(n, 3)  # default: idle

    close = np.abs(dx) < 8
    very_close = np.abs(dx) < 4

    # Player is to the left → move right (chase)
    labels[(dx < -4)] = 1
    # Player is to the right → move left (chase)
    labels[(dx > 4)] = 0
    # Player is above → move down
    labels[(dy < -4)] = 2
    # Player firing and very close → dodge (idle as "dodge" placeholder)
    labels[(firing == 1) & very_close] = 3

    X = np.column_stack([dx, dy, firing])
    return X, labels


def emit_tree(tree, feature_names, class_names, indent=0):
    left = tree.tree_.children_left
    right = tree.tree_.children_right
    threshold = tree.tree_.threshold
    feature = tree.tree_.feature
    value = tree.tree_.value

    lines = []

    def recurse(node, depth):
        pad = "    " * depth
        if left[node] == right[node]:  # leaf
            cls = int(np.argmax(value[node]))
            lines.append(f"{pad}return {cls}; /* {class_names[cls]} */")
        else:
            feat = feature_names[feature[node]]
            thresh = int(threshold[node] * FIXED_SHIFT)
            lines.append(f"{pad}if ({feat} <= {thresh}) {{")
            recurse(left[node], depth + 1)
            lines.append(f"{pad}}} else {{")
            recurse(right[node], depth + 1)
            lines.append(f"{pad}}}")

    recurse(0, indent)
    return "\n".join(lines)


def main():
    X, y = generate_data()
    clf = DecisionTreeClassifier(max_depth=3, random_state=42)
    clf.fit(X, y)
    acc = clf.score(X, y)

    feature_names = ["dx_fp", "dy_fp", "firing"]
    class_names = ["move_left", "move_right", "move_down", "idle"]

    print("/* decision_tree.py — DecisionTreeClassifier, max_depth=3")
    print(f"   Training accuracy: {acc:.2f}")
    print("   Features: dx_fp (fixed-point dx*256), dy_fp, firing")
    print("   Labels:   0=move_left, 1=move_right, 2=move_down, 3=idle")
    print("   Paste into ai_grunt.c as the body of grunt_decide(). */")
    print()
    print("/* int grunt_decide(int16_t dx_fp, int16_t dy_fp, int firing) { */")
    print(emit_tree(clf, feature_names, class_names, indent=1))
    print("/* } */")


if __name__ == "__main__":
    main()
