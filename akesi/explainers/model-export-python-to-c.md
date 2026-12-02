# Model Export — Python to C

Akesi trains all AI in Python (scikit-learn) and deploys in C. There's no runtime — the trained model is converted to C constants, lookup tables, and if/else chains at build time.

---

## Why not ship the model

Neural network deployment has ONNX, TFLite, WASM runtimes. But akesi's models are classical ML — decision trees, linear regression, k-means — and the target is a Z80 with 48KB of RAM. There's no inference runtime to call. The model *becomes* the code.

---

## What gets exported

**Decision tree → nested if/else:**

Python trains a tree, then the export script walks it and emits C:

```c
// Generated from decision_tree.py
if (distance < 0x0300) {        // < 3.0 in 8.8
    if (bullets_nearby > 2) {
        return ACTION_RETREAT;
    }
    return ACTION_CHARGE;
}
return ACTION_PATROL;
```

The thresholds are converted to fixed-point during export. The tree structure is frozen — no runtime interpretation.

**Linear regression → multiply-accumulate:**

Coefficients become `const int16_t` arrays. Inference is a dot product in fixed-point:

```c
const int16_t coeff[4] = {0x0120, 0xFF80, 0x0040, 0x0010};
int16_t predict(int16_t features[4]) {
    int32_t acc = 0;
    for (int i = 0; i < 4; i++)
        acc += (int32_t)features[i] * coeff[i];
    return (int16_t)(acc >> 8);
}
```

**K-means → centroid table:**

Cluster centres become a const array. Assignment is nearest-centroid using squared distance (no square root needed):

```c
const int16_t centroids[3][2] = {{0x0A00, 0x0500}, ...};
```

---

## Validation

The export scripts compare Python predictions against the C implementation on a test set. Akesi's threshold: predictions must agree on 95%+ of test cases. Disagreements at decision boundaries are expected (fixed-point rounding) and tolerated.

---

## Comparison with neural network export

| | Akesi (classical ML) | Lipu (neural network) |
|---|---|---|
| Format | C source code | ONNX / WASM / JSON weights |
| Runtime | None — model is compiled in | Inference engine required |
| Precision | 8.8 fixed-point | Float32 or INT8 |
| Size | ~100 bytes of constants | ~4KB weights (TinyNN) |
| Targets | Same C code everywhere | Different runtime per target |

Both projects solve the same problem — ship a trained model to constrained hardware — but the solutions look nothing alike.
