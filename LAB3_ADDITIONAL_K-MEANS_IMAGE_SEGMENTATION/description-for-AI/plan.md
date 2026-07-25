# Plan - Current Comprehensive Plan

> Updated to match the latest `segment.ipynb` run and `segment/output_fixed/`.

---

## 1. Master Plan

The current notebook has a 13-phase flow. K-evolution GIF/MP4 outputs are
generated inside Phase 7, not in a separate notebook Phase 14.

| Phase | Goal | Output |
|---:|---|---|
| 1 | Import libraries and set global configuration | version/config table |
| 2 | Load `data_image/image-liquid.jpg` | `phase02_loaded_preview.png` |
| 3 | Convert OpenCV BGR to RGB | `bgr_vs_rgb.png`, `original_image.png` |
| 4 | Resize image to `256 x 256` | `resized_image.png` |
| 5 | Flatten image to `(65536, 3)` pixel matrix | `flattened_pixel_matrix.png`, `pixel_matrix_cache.npz` |
| 6 | Run baseline K-Means with `K=4` | `kmeans_segmentation.png`, `kmeans_model_cache.npz` |
| 7 | Search `K=2..12` with Elbow Method | `elbow_method.png`, `elbow_cache.npz`, `k_evolution.*` |
| 8 | Refit final model with Elbow K | `final_pipeline.png`, `kmeans_segmentation.joblib` |
| 9 | Interpret clusters and verify inference | `cluster_stats.json`, `cluster_boundaries.png` |
| 10 | Track K-Means convergence from scratch | `phase10_kmeans_convergence_tracking.png`, `.csv` log |
| 11 | Validate sklearn against OpenCV | `sklearn_opencv_comparison.json` |
| 12 | Benchmark Mini-Batch K-Means | `minibatch_results.json` |
| 13 | Validate cluster quality with Silhouette | `silhouette_results.json` |

---

## 2. Current Execution Order

```text
P1 -> P2 -> P3 -> P4 -> P5 -> P6 -> P7 -> P8 -> P9 -> P10 -> P11 -> P12 -> P13
```

The notebook is intended to be run top-to-bottom in one session.

---

## 3. Shared Variables

```python
TARGET_SIZE = 256
RANDOM_SEED = 42
OUTPUT_DIR = "output_fixed"
K_RANGE = range(2, 13)
K_CLUSTERS = 4       # Phase 6 baseline
K_FINAL = optimal_k  # current result: 5
```

Current source image:

```text
../data_image/image-liquid.jpg
```

---

## 4. Current Output Strategy

All current artifacts are written to:

```text
K-MEANS_IMAGE_SEGMENTATION/segment/output_fixed/
```

The old `segment/output/` path is stale for the current run.

Current file naming is descriptive, not strictly `phaseN_*` for every artifact.
Examples:

```text
elbow_method.png
final_pipeline.png
cluster_stats.json
sklearn_opencv_comparison.json
minibatch_results.json
silhouette_results.json
k_evolution_animation.json
```

---

## 5. Latest Decision Logic

### K selection

The notebook evaluates `K=2..12`.

Current Elbow Method uses:

```text
kneed.KneeLocator(curve='convex', direction='decreasing')
```

Result:

```text
Elbow K = 5
```

Silhouette result:

```text
Best K by silhouette = 2
Silhouette at K=5 = 0.4258
Silhouette at K=2 = 0.4786
```

Decision:

```text
Use K=5 as the current final model.
Mention K=2 as the silhouette-preferred but visually too-coarse alternative.
```

---

## 6. Validation Strategy

| Validation | Latest result |
|---|---:|
| Final model reload | pass |
| Final cluster count | `5` |
| sklearn vs OpenCV label agreement | `99.9695%` |
| sklearn vs OpenCV inertia diff | `0.000442%` |
| Mini-Batch inertia increase | `+0.0150%` |
| Mini-Batch ARI | `0.9953` |
| Mini-Batch NMI | `0.9899` |
| Silhouette at final K | `0.4258` |
| K-evolution frames generated | `11` |

---

## 7. Risk Mitigation

| Risk | Mitigation | Current status |
|---|---|---|
| K selection ambiguous | Compare Elbow and Silhouette | Elbow K=5, Silhouette best K=2 |
| Non-deterministic K-Means | Use `RANDOM_SEED=42` | applied |
| OpenCV random init differs | Use deterministic initialization / label matching | deterministic OpenCV result |
| Large-image cost | Resize to `256 x 256` | applied |
| Mini-Batch quality loss | Check inertia, ARI, NMI | acceptable |
| Stale docs/caches | Prefer notebook + final JSON/NPZ artifacts | current docs updated |

---

## 8. Final Deliverables Checklist

- [x] `segment/segment.ipynb`
- [x] `segment/output_fixed/`
- [x] Final K-Means model with Elbow `K=5`
- [x] Elbow, Silhouette, OpenCV, Mini-Batch validations
- [x] GIF and MP4 K-evolution artifacts
- [x] Documentation reflecting current results

---

## 9. Next Possible Extensions

- Show `K=2` beside `K=5` to explain why Silhouette is too coarse here.
- Compare RGB with LAB or HSV colour spaces.
- Add `(x, y)` spatial features to reduce same-colour merging.
- Add PSNR/SSIM if presenting this as compression/quantization.
- Build an inference function for any uploaded image.
