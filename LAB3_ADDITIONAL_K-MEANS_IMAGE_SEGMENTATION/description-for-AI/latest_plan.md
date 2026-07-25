# Latest Plan - Current Notebook Status

> Snapshot checked against `segment/segment.ipynb` and `segment/output_fixed/`
> on 2026-07-10.

---

## 1. Current Source of Truth

| Item | Current value |
|---|---|
| Notebook | `segment/segment.ipynb` |
| Input image used by notebook | `../data_image/image-liquid.jpg` |
| Output folder | `segment/output_fixed/` |
| Notebook cells | 27 cells |
| Markdown / code cells | 14 markdown, 13 code |
| Notebook phases | Phase 1 to Phase 13 |
| K-evolution artifact | generated inside Phase 7, not a separate notebook Phase 14 |

Older notes that mention `segment/output/`, `image-sea2.png`, final `K=4`,
or a separate notebook Phase 14 are historical and should not be used as the
latest result.

---

## 2. TL;DR

The current notebook loads `image-liquid.jpg`, resizes it to `256 x 256`, turns
each pixel into an RGB row, and uses K-Means for colour segmentation.

Current decision:

```text
Baseline K in Phase 6 = 4
Elbow-selected final K = 5
Silhouette best K = 2
```

Use `K=5` as the latest final model because Phase 7 selected it with
`KneeLocator`. Explain that Silhouette chooses `K=2` because it rewards very
coarse, strongly separated colour groups, while the Elbow result keeps more
useful visual detail.

---

## 3. Deliverables

### Notebook

```text
segment/segment.ipynb
- 27 cells
- Phase 1 to Phase 13
- uses segment/output_fixed/
```

### Current Output Folder

```text
segment/output_fixed/
├── PNG visualizations
├── JSON reports
├── NPZ caches
├── CSV convergence log
├── joblib model
├── GIF animation
└── MP4 animation
```

Key artifacts:

```text
elbow_method.png
elbow_cache.npz
final_pipeline.png
kmeans_segmentation.joblib
cluster_stats.json
phase10_kmeans_convergence_log.csv
sklearn_opencv_comparison.json
minibatch_results.json
silhouette_results.json
k_evolution_animation.json
```

---

## 4. Latest Metrics

### Input / preprocessing

| Metric | Value |
|---|---:|
| Input image file | `data_image/image-liquid.jpg` |
| Original image size | `3264 x 3264` |
| Original pixels | `10,653,696` |
| Resized shape | `(256, 256, 3)` |
| Resized pixels | `65,536` |
| Pixel matrix shape | `(65536, 3)` |

### Phase 6 baseline

| Metric | Value |
|---|---:|
| Baseline K | `4` |
| Cache file | `kmeans_model_cache.npz` |
| Cached baseline inertia | `156,339,664` |
| Cached centroid shape | `(4, 3)` |

### Phase 7 Elbow

| K | Inertia |
|---:|---:|
| 2 | `334,191,328` |
| 3 | `233,000,144` |
| 4 | `156,339,664` |
| 5 | `121,024,536` |
| 6 | `104,845,008` |
| 7 | `90,723,480` |
| 8 | `78,623,144` |
| 9 | `70,464,888` |
| 10 | `64,426,112` |
| 11 | `58,870,120` |
| 12 | `54,091,240` |

```text
KneeLocator selected K = 5
optimal_k = 5
```

### Final clusters

Current `cluster_stats.json` has 5 final clusters:

| Cluster | Centroid RGB | Pixels | Share | Label |
|---:|---|---:|---:|---|
| 0 | `[208, 112, 66]` | `19,912` | `30.38%` | orange-brown |
| 1 | `[135, 56, 90]` | `11,513` | `17.57%` | magenta-red |
| 2 | `[236, 189, 93]` | `17,840` | `27.22%` | yellow-orange |
| 3 | `[171, 161, 189]` | `7,782` | `11.87%` | lavender |
| 4 | `[39, 25, 62]` | `8,489` | `12.95%` | dark-purple |

### OpenCV validation

| Metric | Value |
|---|---:|
| sklearn inertia | `121,024,536` |
| sklearn iterations | `7` |
| OpenCV deterministic compactness | `121,024,001.07` |
| Inertia relative diff | `0.000442%` |
| Label agreement | `99.9695%` |
| Max centroid diff | `1` |
| OpenCV deterministic speedup | `237.9112x` |

### Mini-Batch

| Metric | Value |
|---|---:|
| Best batch size | `256` |
| Full K-Means inertia | `121,024,536` |
| Best Mini-Batch inertia | `121,042,712` |
| Inertia increase vs full | `+0.0150%` |
| Pixel close match | `99.7910%` |
| ARI | `0.9953` |
| NMI | `0.9899` |

### Silhouette

| Metric | Value |
|---|---:|
| Elbow K | `5` |
| Best silhouette K | `2` |
| Silhouette at K=5 | `0.4258` |
| Best silhouette | `0.4786` |
| Difference | `0.0528` |
| Sample size | `3,000` |

---

## 5. Phase Inventory

| # | Phase | Latest output |
|---:|---|---|
| 1 | Import Libraries and Global Configuration | console/table output |
| 2 | Load the Image | `phase02_loaded_preview.png` |
| 3 | Convert BGR to RGB and Display the Original | `bgr_vs_rgb.png`, `original_image.png` |
| 4 | Resize the Image for Faster K-Means | `resized_image.png` |
| 5 | Flatten the Image into a 2D Pixel Feature Matrix | `flattened_pixel_matrix.png`, `pixel_matrix_cache.npz` |
| 6 | Baseline K-Means Clustering | `kmeans_segmentation.png`, `kmeans_model_cache.npz` |
| 7 | Find the Optimal K with Elbow Method | `elbow_method.png`, `elbow_cache.npz`, `k_evolution.*` |
| 8 | Final Pipeline: Re-fit with Optimal K and Save Model | `final_pipeline.png`, `kmeans_segmentation.joblib` |
| 9 | Cluster Interpretation and Inference Sanity Check | `cluster_stats.json`, `cluster_boundaries.png` |
| 10 | K-Means Convergence Tracking from Scratch | `phase10_kmeans_convergence_tracking.png`, `.csv` log |
| 11 | scikit-learn vs OpenCV K-Means Cross-Library Validation | `sklearn_opencv_comparison.json` |
| 12 | Mini-Batch K-Means: Speed / Quality Trade-off | `minibatch_results.json` |
| 13 | Silhouette Score: Validation of Cluster Quality | `silhouette_results.json` |

---

## 6. Known Limitations

- RGB-only clustering does not understand semantic objects.
- Similar colours from different regions can be merged.
- Silhouette selects `K=2`, which is numerically strongest for separation but
  too coarse for the final visual segmentation goal.
- `kmeans_model_cache.npz` is a Phase 6 baseline cache with `K=4`; do not treat
  it as the final model.
- `k_evolution_animation.json` is generated by Phase 7 and stores relative paths
  under `output_fixed/`.

---

## 7. Current Recommendation

Use `K=5` in the main report because it is the current Elbow-selected final
model and matches `cluster_stats.json`, OpenCV validation, Mini-Batch validation,
and the final cluster interpretation.

When defending the Silhouette disagreement, say:

```text
Elbow and Silhouette optimize different goals. Elbow looks for the point where
adding more clusters gives diminishing inertia reduction, so it selects K=5 for
the current final segmentation. Silhouette prefers K=2 because two broad colour
groups are very strongly separated, but K=2 is too coarse for the visual detail
needed in this image segmentation lab.
```
