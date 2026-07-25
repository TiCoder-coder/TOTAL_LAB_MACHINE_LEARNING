# Phase 10 — K-Means Convergence Tracking from Scratch

**Status**: Complete  
**Notebook cell**: code cell execution count 54  
**Outputs**: `output_fixed/phase10_kmeans_convergence_log.csv`, `output_fixed/phase10_kmeans_convergence_tracking.png`

---

## What this phase does

This phase implements a from-scratch K-Means tracking loop to show how inertia,
centroid shift, and label changes evolve during iterations.

It is for learning and explanation, not the final sklearn model.

---

## Latest convergence summary

| Metric | Value |
|---|---:|
| First tracked inertia | `151,829,632` |
| Final tracked inertia | `127,416,880` |
| Stop iteration | `20` |
| Final centroid shift | `0.035048` |
| Final label-change ratio | `0.00009155` |
| Empty clusters | `0` |

---

## Interpretation

The tracked inertia decreases overall, which confirms the core behavior of
Lloyd's K-Means algorithm:

1. Assign pixels to nearest centroids.
2. Recompute centroids.
3. Repeat until centroid movement and label changes become small.

---

## Outputs

```text
segment/output_fixed/phase10_kmeans_convergence_log.csv
segment/output_fixed/phase10_kmeans_convergence_tracking.png
```

---

## Key point

This phase is useful for oral defense because it explains how K-Means converges,
instead of treating `sklearn.KMeans` as a black box.
