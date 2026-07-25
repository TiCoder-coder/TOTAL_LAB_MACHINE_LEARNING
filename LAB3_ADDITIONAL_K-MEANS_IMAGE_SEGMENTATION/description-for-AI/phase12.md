# Phase 12 — Mini-Batch K-Means: Speed / Quality Trade-off

**Status**: Complete  
**Notebook cell**: code cell execution count 56  
**Outputs**: `output_fixed/minibatch_comparison.png`, `output_fixed/minibatch_results.json`

---

## What this phase does

This phase compares full K-Means with Mini-Batch K-Means.

Mini-Batch K-Means updates centroids using smaller batches of pixels, which can
be faster for large images.

---

## Batch-size benchmark

| Batch size | Wall-time | Inertia | Inertia increase | Speedup |
|---:|---:|---:|---:|---:|
| 256 | `359.2 ms` | `121,042,712` | `+0.0150%` | `1.76x` |
| 512 | `320.7 ms` | `121,415,656` | `+0.3232%` | `1.98x` |
| 1024 | `244.3 ms` | `121,298,728` | `+0.2266%` | `2.59x` |
| 2048 | `177.8 ms` | `121,191,952` | `+0.1383%` | `3.56x` |
| 4096 | `170.1 ms` | `121,498,272` | `+0.3914%` | `3.73x` |

---

## Best result

```text
Best batch size by inertia = 256
```

| Metric | Value |
|---|---:|
| Best inertia | `121,042,712` |
| Full K-Means inertia | `121,024,536` |
| Inertia increase | `+0.0150%` |
| Pixel exact match | `70.44%` |
| Pixel close match | `99.791%` |
| Max RGB diff per pixel | `123` |
| Mean RGB diff per pixel | `0.2651` |
| ARI | `0.9953` |
| NMI | `0.9899` |
| Deterministic | `true` |

---

## Interpretation

Exact pixel match is low because cluster labels and centroid rounding can shift
slightly. The stronger quality indicators are:

- inertia increase only `+0.0150%`
- close RGB match `99.791%`
- ARI `0.9953`
- NMI `0.9899`

These show Mini-Batch is a valid scalability alternative.

---

## Outputs

```text
segment/output_fixed/minibatch_comparison.png
segment/output_fixed/minibatch_results.json
```

---

## Key point

Mini-Batch K-Means can approximate full K-Means very closely, but the fastest
batch size is not always the best-quality batch size.
