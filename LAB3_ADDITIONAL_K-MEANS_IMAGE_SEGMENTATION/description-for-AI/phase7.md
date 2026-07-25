# Phase 7 — Find the Optimal K with Elbow Method

**Status**: Complete  
**Notebook cell**: code cell execution count 51  
**Outputs**: `output_fixed/elbow_method.png`, `output_fixed/elbow_cache.npz`

---

## What this phase does

The notebook fits K-Means for:

```text
K = 2..12
```

It records inertia, fit time, and inertia deltas. The current selector is:

```text
kneed.KneeLocator(curve='convex', direction='decreasing')
```

---

## Latest inertia table

| K | Inertia | Fit time |
|---:|---:|---:|
| 2 | `334,191,328` | `104.7 ms` |
| 3 | `233,000,144` | `136.0 ms` |
| 4 | `156,339,664` | `246.3 ms` |
| 5 | `121,024,536` | `181.3 ms` |
| 6 | `104,845,008` | `328.5 ms` |
| 7 | `90,723,480` | `710.2 ms` |
| 8 | `78,623,144` | `405.8 ms` |
| 9 | `70,464,888` | `311.8 ms` |
| 10 | `64,426,112` | `389.1 ms` |
| 11 | `58,870,120` | `555.7 ms` |
| 12 | `54,091,240` | `471.5 ms` |

---

## Current decision

```text
KneeLocator elbow = 5
optimal_k = 5
```

This means the current notebook uses `K=5` for the final segmentation.

---

## Outputs

```text
segment/output_fixed/elbow_method.png
segment/output_fixed/elbow_cache.npz
```

---

## Key point

Older documentation that says Elbow selected `K=4` or `K=6` is stale. The
current notebook run selects `K=5`.
