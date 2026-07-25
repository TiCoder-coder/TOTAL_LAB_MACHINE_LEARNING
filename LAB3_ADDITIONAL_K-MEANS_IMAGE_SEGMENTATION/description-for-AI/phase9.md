# Phase 9 — Cluster Interpretation and Inference Sanity Check

**Status**: Complete  
**Notebook cell**: code cell execution count 53  
**Outputs**: `output_fixed/cluster_stats.json`, `output_fixed/cluster_boundaries.png`

---

## What this phase does

This phase interprets the final `K=5` clusters and verifies that the saved model
can be loaded and used for deterministic inference.

---

## Latest cluster interpretation

| Cluster | Label | Centroid RGB | Mean RGB | Pixels | Share |
|---:|---|---|---|---:|---:|
| 0 | orange-brown | `[208, 112, 66]` | `[208.7, 112.1, 66.8]` | `19,912` | `30.38%` |
| 1 | magenta-red | `[135, 56, 90]` | `[135.9, 56.9, 90.4]` | `11,513` | `17.57%` |
| 2 | yellow-orange | `[236, 189, 93]` | `[236.6, 189.3, 93.1]` | `17,840` | `27.22%` |
| 3 | lavender | `[171, 161, 189]` | `[171.7, 161.7, 189.9]` | `7,782` | `11.87%` |
| 4 | dark-purple | `[39, 25, 62]` | `[40.0, 25.3, 62.5]` | `8,489` | `12.95%` |

---

## Inference sanity check

| Check | Latest result |
|---|---:|
| Reloaded labels match | `65,536 / 65,536` |
| Match percentage | `100.0000%` |
| Reloaded segmentation equals final segmentation | pass |
| Prediction deterministic | pass |

---

## Boundary result

```text
Boundary visualization saved to segment/output_fixed/cluster_boundaries.png
```

---

## Cluster purity

| Cluster | Label | Avg std | Purity |
|---:|---|---:|---:|
| 0 | orange-brown | `21.1` | `83.50%` |
| 1 | magenta-red | `29.2` | `77.17%` |
| 2 | yellow-orange | `17.5` | `86.30%` |
| 3 | lavender | `35.2` | `72.53%` |
| 4 | dark-purple | `24.1` | `81.14%` |

---

## Outputs

```text
segment/output_fixed/cluster_stats.json
segment/output_fixed/cluster_boundaries.png
```

---

## Key point

The model is loadable and deterministic on the same processed input. This makes
the saved artifact suitable for repeatable inference demonstrations.
