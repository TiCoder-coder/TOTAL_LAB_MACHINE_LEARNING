# Phase 8 — Final Pipeline: Re-fit with Optimal K and Save Model

**Status**: Complete  
**Notebook cell**: code cell execution count 52  
**Outputs**: `output_fixed/final_pipeline.png`, `output_fixed/kmeans_segmentation.joblib`, `output_fixed/cluster_distribution.png`, `output_fixed/label_map.png`

---

## What this phase does

This phase trains the final model using the Elbow-selected K.

Current final parameters:

```text
K_FINAL = 5
N_INIT_FINAL = 10
RANDOM_SEED = 42
```

---

## Latest final model result

| Metric | Value |
|---|---:|
| Wall-time | `651.3 ms` |
| Iterations | `7` |
| Inertia | `121,024,536` |
| Labels shape | `(65536,)` |
| Centroids shape | `(5, 3)` |
| Label map shape | `(256, 256)` |

---

## Final clusters

| Cluster | Centroid RGB | Pixels | Share |
|---:|---|---:|---:|
| 0 | `[208, 112, 66]` | `19,912` | `30.4%` |
| 1 | `[135, 56, 90]` | `11,513` | `17.6%` |
| 2 | `[236, 189, 93]` | `17,840` | `27.2%` |
| 3 | `[171, 161, 189]` | `7,782` | `11.9%` |
| 4 | `[39, 25, 62]` | `8,489` | `13.0%` |

---

## Model artifact

```text
segment/output_fixed/kmeans_segmentation.joblib
```

The model artifact includes the fitted K-Means model and metadata such as:

- `optimal_k = 5`
- `target_size = 256`
- `random_seed = 42`
- `inertia = 121,024,536`
- `n_iter = 7`

---

## Outputs

```text
segment/output_fixed/final_pipeline.png
segment/output_fixed/kmeans_segmentation.joblib
segment/output_fixed/cluster_distribution.png
segment/output_fixed/label_map.png
```

---

## Key point

This is the current final segmentation phase. Use this phase, not the older
`K=4` or `K=6` descriptions, when presenting the latest result.
