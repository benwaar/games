# Fixed-Point Arithmetic — No Floats Allowed

Akesi bans floating-point in all game code. Every calculation — physics, AI decisions, distances — uses fixed-point integers. This isn't a stylistic choice; it's a hard constraint from the Z80 target.

---

## Why no floats

The ZX Spectrum's Z80 CPU has no floating-point unit. Software float emulation exists but costs hundreds of cycles per operation — far too slow for a 60fps game loop. Fixed-point gives you fractional precision using only integer arithmetic the CPU handles natively.

The same constraint applies to the WASM and native targets for consistency: one codebase, same numerical behaviour everywhere.

---

## How it works

Fixed-point represents fractions by reserving some bits for the fractional part:

- **8.8 format:** 8 bits integer, 8 bits fraction. Range: 0–255 with 1/256 precision. Used for positions, velocities.
- **16.16 format:** 16 bits each. Higher precision for accumulated values like distances.

Multiply two 8.8 values → you get a 16.16 result, then shift right 8 to get back to 8.8. Addition and subtraction work normally.

```c
// 8.8 fixed-point: 1.5 * 2.0
int16_t a = 0x0180;  // 1.5 in 8.8
int16_t b = 0x0200;  // 2.0 in 8.8
int16_t c = (a * b) >> 8;  // 3.0 in 8.8
```

---

## Impact on ML export

When akesi trains AI in Python (floats), the export step must convert everything to fixed-point:

- **Decision tree thresholds** → scaled to 8.8 integers
- **Regression coefficients** → quantised with known precision loss
- **K-means centroids** → integer coordinates

This is a different problem from neural network quantisation (INT8). There's no calibration dataset or activation range analysis — it's direct arithmetic conversion with a known, bounded precision loss.

---

## Trade-offs

- **Pro:** Fast, deterministic, identical across all three targets
- **Con:** Precision loss accumulates. Distance calculations drift slightly from float equivalents. AI decisions occasionally differ at boundary cases.

The game tolerates this because enemy AI doesn't need sub-pixel precision — a grunt that chases "roughly toward the player" is good enough.
