# Phase 11 — scikit-learn vs OpenCV K-Means Cross-Library Validation

**Status**: Complete  
**Notebook cell**: code cell execution count 55  
**Outputs**: `output_fixed/sklearn_opencv_k_comparison.png`, `output_fixed/sklearn_opencv_segmentation_diff.png`, `output_fixed/sklearn_opencv_comparison.json`

---

## What this phase does

This phase validates whether the final sklearn segmentation can be reproduced
with OpenCV K-Means.

It compares:

1. scikit-learn KMeans reference
2. OpenCV KMeans with random KMeans++ initialization
3. OpenCV KMeans with `KMEANS_USE_INITIAL_LABELS` for deterministic behavior

---

## Latest comparison

| Metric | Value |
|---|---:|
| sklearn wall-time | `633.53 ms` |
| sklearn inertia | `121,024,536` |
| sklearn iterations | `7` |
| OpenCV free wall-time | `170.24 ms` |
| OpenCV deterministic wall-time | `2.66 ms` |
| OpenCV deterministic compactness | `121,024,001.07` |
| Inertia relative difference | `0.000442%` |
| Label agreement | `99.9695%` |
| Max centroid diff | `1` |

---

## Determinism result

OpenCV `KMEANS_PP_CENTERS` is not deterministic in the latest run.

OpenCV `KMEANS_USE_INITIAL_LABELS` is deterministic across three runs:

```text
121,024,001.07
121,024,001.07
121,024,001.07
```

---

## Deployment recommendation

```text
Fit with scikit-learn for reproducibility.
Deploy with OpenCV using KMEANS_USE_INITIAL_LABELS for speed and deterministic behavior.
```

---

## Outputs

```text
segment/output_fixed/sklearn_opencv_k_comparison.png
segment/output_fixed/sklearn_opencv_segmentation_diff.png
segment/output_fixed/sklearn_opencv_comparison.json
```

---

## Key point

The two libraries match closely enough for this lab. Small differences come from
OpenCV performing a Lloyd refinement step and from integer RGB rounding.
