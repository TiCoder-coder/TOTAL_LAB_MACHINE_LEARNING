# Phase 6 — Baseline K-Means Clustering

**Status**: Complete  
**Notebook cell**: code cell execution count 50  
**Outputs**: `output_fixed/kmeans_segmentation.png`, `output_fixed/kmeans_model_cache.npz`

---

## What this phase does

This phase runs a baseline K-Means segmentation before the notebook searches for
the best K.

Current baseline parameters:

```text
K_CLUSTERS = 4
n_init = 3
max_iter = 300
```

---

## Latest baseline result

| Metric | Value |
|---|---:|
| Fit wall-time | `242.7 ms` |
| Iterations | `35` |
| Inertia | `156,339,664` |
| Labels shape | `(65536,)` |
| Centroids shape | `(4, 3)` |

---

## Baseline clusters

| Cluster | Centroid RGB | Pixels | Share |
|---:|---|---:|---:|
| 0 | `[71, 34, 73]` | `14,579` | `22.2%` |
| 1 | `[196, 97, 70]` | `21,944` | `33.5%` |
| 2 | `[169, 158, 187]` | `8,246` | `12.6%` |
| 3 | `[234, 183, 90]` | `20,767` | `31.7%` |

---

## Outputs

```text
segment/output_fixed/kmeans_segmentation.png
segment/output_fixed/kmeans_model_cache.npz
```

---

## Key point

The baseline `K=4` is not the final decision. It is a first segmentation used
before Elbow Method chooses the current final `K=5`.
