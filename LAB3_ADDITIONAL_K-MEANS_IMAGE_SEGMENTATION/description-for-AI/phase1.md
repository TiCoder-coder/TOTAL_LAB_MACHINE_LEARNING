# Phase 1 — Import Libraries and Global Configuration

**Status**: Complete  
**Notebook cell**: code cell execution count 45  
**Output**: console version log

---

## What this phase does

This phase prepares the environment for the full K-Means image segmentation
pipeline.

It verifies and imports:

- OpenCV
- NumPy
- pandas
- matplotlib
- scikit-learn
- PIL
- scipy
- joblib
- kneed

---

## Latest environment

| Library | Version |
|---|---:|
| opencv-python | `4.13.0` |
| numpy | `1.26.4` |
| pandas | `2.3.3` |
| matplotlib | `3.10.8` |
| scikit-learn | `1.9.0` |
| PIL | `12.1.0` |

---

## Global configuration

```text
RANDOM_SEED = 42
TARGET_SIZE = 256
OUTPUT_DIR = output_fixed/
```

The output directory for the current notebook run is:

```text
segment/output_fixed/
```

---

## Key point

This phase is not model training. It makes the notebook reproducible and sets
shared constants used by all later phases.
