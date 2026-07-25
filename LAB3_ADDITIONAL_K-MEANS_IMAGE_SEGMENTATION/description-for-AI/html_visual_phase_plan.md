# HTML Visual Phase Plan

> Purpose: build reviewable HTML visual blocks from the current
> `segment/segment.ipynb` run. Use only files from `segment/output_fixed/`.

---

## 1. Source of Truth

| Item | Current value |
|---|---|
| Notebook | `segment/segment.ipynb` |
| Input image | `data_image/image-liquid.jpg` |
| Output folder | `segment/output_fixed/` |
| Notebook cells | `27` |
| Notebook phases | Phase 1 to Phase 13 |
| Phase 6 baseline K | `4` |
| Current final K | `5` |
| Silhouette best K | `2` |
| K-Evolution | generated inside Phase 7, not a separate notebook Phase 14 |

Do not use older references to `segment/output/`, `image-sea2.png`, final
`K=4`, final `K=6`, or a separate notebook Phase 14 when building the visual
phase report.

---

## 2. Visual Report Pattern

Each block should follow the notebook presentation style:

1. Phase heading.
2. Short purpose paragraph.
3. Main visual result.
4. Key metric/result table only when needed.
5. One short conclusion for presentation.

Recommended HTML block:

```html
<section id="phase-n">
  <h3>Phase N - Phase Name</h3>
  <p>Short explanation of what this phase does.</p>

  <figure>
    <img src="segment/output_fixed/PATH_TO_ARTIFACT.png" alt="Short artifact description" width="720">
    <figcaption>Main result and presentation conclusion.</figcaption>
  </figure>
</section>
```

For video output, use both MP4 and GIF fallback:

```html
<video controls width="720">
  <source src="segment/output_fixed/k_evolution.mp4" type="video/mp4">
  Your browser does not support the video tag.
</video>

<figure>
  <img src="segment/output_fixed/k_evolution.gif" alt="K evolution animation" width="720">
  <figcaption>Fallback GIF for Markdown viewers that do not render video.</figcaption>
</figure>
```

---

## 3. Phase-to-Visual Mapping

| Phase | Name | Main visual artifact | Supporting artifact |
|---:|---|---|---|
| 1 | Import Libraries and Global Configuration | Console/version log only | None |
| 2 | Load the Image | `phase02_loaded_preview.png` | None |
| 3 | Convert BGR to RGB and Display the Original | `bgr_vs_rgb.png` | `original_image.png` |
| 4 | Resize the Image for Faster K-Means | `resized_image.png` | None |
| 5 | Flatten the Image into a 2D Pixel Feature Matrix | `flattened_pixel_matrix.png` | `pixel_matrix_cache.npz` |
| 6 | Baseline K-Means Clustering | `kmeans_segmentation.png` | `kmeans_model_cache.npz` |
| 7 | Find the Optimal K with Elbow Method | `elbow_method.png` | `elbow_cache.npz`, `k_evolution_grid.png`, `k_evolution.gif`, `k_evolution.mp4` |
| 8 | Final Pipeline: Re-fit with Optimal K and Save Model | `final_pipeline.png` | `cluster_distribution.png`, `label_map.png`, `kmeans_segmentation.joblib` |
| 9 | Cluster Interpretation and Inference Sanity Check | `cluster_boundaries.png` | `cluster_stats.json` |
| 10 | K-Means Convergence Tracking from Scratch | `phase10_kmeans_convergence_tracking.png` | `phase10_kmeans_convergence_log.csv` |
| 11 | scikit-learn vs OpenCV K-Means Cross-Library Validation | `sklearn_opencv_k_comparison.png` | `sklearn_opencv_segmentation_diff.png`, `sklearn_opencv_comparison.json` |
| 12 | Mini-Batch K-Means: Speed / Quality Trade-off | `minibatch_comparison.png` | `minibatch_results.json` |
| 13 | Silhouette Score: Validation of Cluster Quality | `silhouette_analysis.png` | `silhouette_map.png`, `silhouette_vs_elbow_segmentation.png`, `silhouette_results.json` |

---

## 4. Current Visual Block Notes

### Phase 2 - Load the Image

Use `data_image/image-liquid.jpg`; original shape is `(3264, 3264, 3)`.

### Phase 4 - Resize

Explain that resizing reduces pixels from `10,653,696` to `65,536`, about
`162.6x` fewer pixels.

### Phase 6 - Baseline

The baseline cache is `K=4`, inertia `156,339,664`, centroid shape `(4, 3)`.
It is not the final model.

### Phase 7 - Elbow and K-Evolution

Elbow searches `K=2..12` and `KneeLocator` selects `K=5`. K-Evolution GIF/MP4
and grid artifacts are generated here as presentation aids.

### Phase 8 - Final Pipeline

The final model uses `K=5`, inertia `121,024,536`, `7` iterations, and 5 final
clusters.

### Phase 9 - Cluster Interpretation

Use the 5 current cluster labels from `cluster_stats.json`:

```text
orange-brown, magenta-red, yellow-orange, lavender, dark-purple
```

### Phase 11 - OpenCV Validation

Use current metrics:

```text
label agreement = 99.9695%
relative inertia diff = 0.000442%
max centroid diff = 1
```

### Phase 12 - Mini-Batch

Use current metrics:

```text
best batch size = 256
inertia increase = +0.0150%
pixel close match = 99.791%
ARI = 0.9953
NMI = 0.9899
```

### Phase 13 - Silhouette

Silhouette best K is `2`, while Elbow final K is `5`.

Presentation conclusion:

```text
Silhouette prefers K=2 because two broad colour groups are strongly separated.
Elbow K=5 is still the better final visual segmentation because it preserves
more useful colour detail.
```

---

## 5. Implementation Options

| Option | Change | Benefit | Risk |
|---|---|---|---|
| A | Keep this file as a standalone plan | Safest; no existing report is changed | README remains text-heavy |
| B | Replace README key phase results with visual blocks | Best for presentation/submission from README | README becomes longer |
| C | Add visual blocks to each `description-for-AI/phase*.md` file | Most detailed per-phase documentation | More duplicated content |
| D | Create a standalone `phase_visual_report.html` | Best rendering control | Adds a new artifact outside Markdown flow |

Recommended next step: use Option B if the README is the final report target.
Use Option C only if each phase file is presented separately.

---

## 6. Validation Checklist

- [ ] All referenced files exist under `segment/output_fixed/`.
- [ ] No visual block uses stale `segment/output/` paths.
- [ ] Input image remains `data_image/image-liquid.jpg`.
- [ ] Final model decision remains `K=5`.
- [ ] Silhouette alternative remains `K=2`.
- [ ] K-Evolution is described as a Phase 7 artifact, not notebook Phase 14.
- [ ] HTML renders in the chosen Markdown viewer.
- [ ] `<video>` has GIF fallback for viewers that block MP4 rendering.
- [ ] JSON/CSV artifacts are summarized, not pasted fully.
