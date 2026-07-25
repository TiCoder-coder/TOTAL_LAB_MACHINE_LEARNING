# Phase 5 — Flatten the Image into a 2D Pixel Feature Matrix

**Status**: Complete  
**Notebook cell**: code cell execution count 49  
**Outputs**: `output_fixed/flattened_pixel_matrix.png`, `output_fixed/pixel_matrix_cache.npz`

---

## What this phase does

K-Means expects a 2D feature matrix.

The notebook reshapes the resized image:

```text
(256, 256, 3) -> (65536, 3)
```

Each row is one pixel:

```text
[R, G, B]
```

---

## Latest matrix summary

| Metric | Value |
|---|---:|
| Shape | `(65536, 3)` |
| Data type | `uint8` |
| Total bytes | `196,608` |

Channel statistics:

| Channel | Min | Mean | Max |
|---|---:|---:|---:|
| R | `0` | `67.60` | `250` |
| G | `0` | `61.54` | `249` |
| B | `0` | `92.18` | `254` |

---

## Pixel sanity checks

| Pixel | Flat index | RGB |
|---|---:|---|
| top-left `(0,0)` | `0` | `(0, 0, 0)` |
| center `(128,128)` | `32896` | `(81, 119, 206)` |
| bottom-right `(255,255)` | `65535` | `(0, 0, 0)` |

---

## Outputs

```text
segment/output_fixed/flattened_pixel_matrix.png
segment/output_fixed/pixel_matrix_cache.npz
```

---

## Key point

This phase transforms the image into tabular ML data. K-Means sees colours, not
image objects.
