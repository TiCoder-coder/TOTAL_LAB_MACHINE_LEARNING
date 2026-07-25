# Phase 13 — Silhouette Score: Validation of Cluster Quality

**Status**: Complete  
**Notebook cell**: code cell execution count 57  
**Outputs**: `output_fixed/silhouette_analysis.png`, `output_fixed/silhouette_map.png`, `output_fixed/silhouette_vs_elbow_segmentation.png`, `output_fixed/silhouette_results.json`

---

## What this phase does

This phase validates cluster quality with Silhouette score.

Silhouette score measures whether a pixel is closer to its own cluster than to
other clusters.

```text
s(i) = (b(i) - a(i)) / max(a(i), b(i))
```

Range:

- close to `+1`: well assigned
- near `0`: boundary point
- negative: possibly assigned to the wrong cluster

---

## Latest silhouette results

The notebook uses a stratified subsample of up to `3,000` pixels.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | `334,191,168` | `0.4786` |
| 3 | `232,993,392` | `0.3793` |
| 4 | `156,335,296` | `0.4412` |
| 5 | `121,024,536` | `0.4258` |
| 6 | `104,839,824` | `0.4170` |
| 7 | `90,721,288` | `0.3814` |
| 8 | `78,616,632` | `0.3954` |
| 9 | `70,461,744` | `0.3916` |
| 10 | `64,329,768` | `0.3967` |
| 11 | `58,793,104` | `0.3688` |
| 12 | `54,090,652` | `0.3740` |

---

## Cross-validation decision

| Method | K | Score |
|---|---:|---:|
| Elbow | `5` | inertia knee |
| Silhouette | `2` | `0.4786` |

Silhouette at final Elbow K:

```text
K=5 silhouette = 0.4258
```

Difference from best:

```text
0.4786 - 0.4258 = 0.0528
```

---

## Per-cluster silhouette at K=5

| Cluster | Mean | Min | Max | Negative share |
|---:|---:|---:|---:|---:|
| 0 | `0.4016` | `-0.0527` | `0.6431` | `2.24%` |
| 1 | `0.2817` | `-0.0940` | `0.5507` | `6.83%` |
| 2 | `0.5401` | `0.0404` | `0.7158` | `0.00%` |
| 3 | `0.3196` | `-0.1358` | `0.5698` | `10.48%` |
| 4 | `0.5353` | `0.0171` | `0.7010` | `0.00%` |

---

## 2D silhouette proxy

| Metric | Value |
|---|---:|
| Global mean proxy | `0.5397` |
| Pixels with proxy < 0 | `0` (`0.00%`) |
| Pixels with proxy > 0.5 | `39,949` (`60.96%`) |

---

## Outputs

```text
segment/output_fixed/silhouette_analysis.png
segment/output_fixed/silhouette_map.png
segment/output_fixed/silhouette_vs_elbow_segmentation.png
segment/output_fixed/silhouette_results.json
```

---

## Key point

Elbow and Silhouette disagree. This is acceptable if the report explains the
metric trade-off:

- Elbow selects the final visual segmentation model (`K=5`).
- Silhouette prefers a very coarse split (`K=2`).
- K=2 is numerically strong for separation, but too coarse for the visual
  segmentation goal.
