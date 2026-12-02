"""regression.py — Train bomber AI linear regression, export as C #define constants."""

import numpy as np
from sklearn.linear_model import LinearRegression

FIXED_SHIFT = 256  # 8.8 fixed-point
FRAMES_AHEAD = 5


def generate_data(n=200, seed=42):
    rng = np.random.default_rng(seed)
    x_pos = rng.integers(0, 32, n).astype(float)
    vx = rng.integers(-4, 5, n).astype(float)

    future_x = x_pos + vx * FRAMES_AHEAD
    future_x = np.clip(future_x, 0, 31)

    X = np.column_stack([x_pos, vx])
    return X, future_x


def main():
    X, y = generate_data()
    reg = LinearRegression()
    reg.fit(X, y)
    acc = reg.score(X, y)

    w0, w1 = reg.coef_
    bias = reg.intercept_

    w0_fp = int(round(w0 * FIXED_SHIFT))
    w1_fp = int(round(w1 * FIXED_SHIFT))
    bias_fp = int(round(bias * FIXED_SHIFT))

    print("/* regression.py — LinearRegression bomber AI")
    print(f"   Training R²: {acc:.4f}")
    print(f"   Predicts player x in {FRAMES_AHEAD} frames.")
    print("   Usage: future_x_fp = (BOMBER_W0*x_fp + BOMBER_W1*vx_fp + BOMBER_BIAS) >> 8")
    print("   All weights in 8.8 fixed-point (multiply float by 256). */")
    print()
    print(f"#define BOMBER_W0    {w0_fp:6d}  /* weight for player_x  (float: {w0:.4f}) */")
    print(f"#define BOMBER_W1    {w1_fp:6d}  /* weight for player_vx (float: {w1:.4f}) */")
    print(f"#define BOMBER_BIAS  {bias_fp:6d}  /* bias term            (float: {bias:.4f}) */")


if __name__ == "__main__":
    main()
