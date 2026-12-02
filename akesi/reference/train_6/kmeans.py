"""kmeans.py — Train scout AI k-means patrol positions, export as C array."""

import numpy as np
from sklearn.cluster import KMeans

FIXED_SHIFT = 256  # 8.8 fixed-point
COLS = 32
ROWS = 22  # playfield rows (0-21, leaving HUD row)
K = 4


def generate_data(n=100, seed=42):
    rng = np.random.default_rng(seed)
    per_quad = n // 4

    # top-left
    tl_x = rng.integers(0, COLS // 2, per_quad).astype(float)
    tl_y = rng.integers(0, ROWS // 2, per_quad).astype(float)

    # top-right
    tr_x = rng.integers(COLS // 2, COLS, per_quad).astype(float)
    tr_y = rng.integers(0, ROWS // 2, per_quad).astype(float)

    # mid-left
    ml_x = rng.integers(0, COLS // 2, per_quad).astype(float)
    ml_y = rng.integers(ROWS // 2, ROWS, per_quad).astype(float)

    # mid-right
    mr_x = rng.integers(COLS // 2, COLS, n - 3 * per_quad).astype(float)
    mr_y = rng.integers(ROWS // 2, ROWS, n - 3 * per_quad).astype(float)

    xs = np.concatenate([tl_x, tr_x, ml_x, mr_x])
    ys = np.concatenate([tl_y, tr_y, ml_y, mr_y])
    return np.column_stack([xs, ys])


def main():
    positions = generate_data()
    km = KMeans(n_clusters=K, random_state=42, n_init=10)
    km.fit(positions)

    inertia = km.inertia_
    centroids = km.cluster_centers_

    print("/* kmeans.py — KMeans scout AI patrol centroids")
    print(f"   k={K}, inertia={inertia:.2f}")
    print(f"   Playfield: {COLS} cols x {ROWS} rows")
    print("   Coordinates in 8.8 fixed-point (multiply by 256).")
    print("   Usage: compare enemy position to nearest centroid to pick patrol target. */")
    print()
    print(f"static const int16_t SCOUT_CENTROIDS[{K}][2] = {{")
    for i, (cx, cy) in enumerate(centroids):
        cx_fp = int(round(cx * FIXED_SHIFT))
        cy_fp = int(round(cy * FIXED_SHIFT))
        comma = "," if i < K - 1 else ""
        print(f"    {{{cx_fp:6d}, {cy_fp:6d}}}{comma}  /* centroid {i}: ({cx:.1f}, {cy:.1f}) */")
    print("};")


if __name__ == "__main__":
    main()
