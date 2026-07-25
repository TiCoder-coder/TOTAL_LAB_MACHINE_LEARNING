<div align="center">
  <h1>K-Means Image Segmentation Lab</h1>
  <p><b>Image segmentation using K-Means clustering on RGB pixel features</b></p>
</div>

---

## 1. Project Overview

This project demonstrates **image segmentation** with **K-Means clustering**.
The notebook treats every image pixel as one data point with three features:
`R`, `G`, and `B`.

The current source of truth is:

```text
segment/segment.ipynb
```

Current input image:

```text
data_image/image-sea2.png
```

Current output folder:

```text
segment/output_fixed/
```

The notebook has **29 cells**:

- 15 markdown cells
- 14 code cells
- 14 phases from import/setup to K-evolution animation

The latest executed cells use execution counts **45 to 58**.

---

## 2. Current Result Summary

| Item | Latest value |
|---|---:|
| Input image | `data_image/image-sea2.png` |
| Original image shape | `(876, 1486, 3)` |
| Original pixels | `1,301,736` |
| Resized image shape | `(256, 256, 3)` |
| Pixel matrix shape | `(65536, 3)` |
| Random seed | `42` |
| Initial baseline K | `5` |
| Elbow-selected final K | `4` |
| Silhouette best K | `5` |
| Final model inertia | `98,960,048` |
| Final model iterations | `15` |
| Final model path | `segment/output_fixed/kmeans_segmentation.joblib` |

Main decision:

```text
Use K = 4 as the final compact segmentation from Elbow Method.
Silhouette prefers K = 5, but K = 4 remains strong and visually interpretable.
```

---

## 3. Folder Structure

```text
K-MEANS_IMAGE_SEGMENTATION/
├── README.md
├── data_image/
│   ├── image.png
│   ├── image_copy.png
│   ├── image-sea.png
│   ├── image-sea1.png
│   └── image-sea2.png
├── description-for-AI/
│   ├── define_problem.md
│   ├── discuss_with_AI.md
│   ├── first_plan.md
│   ├── latest_plan.md
│   ├── plan.md
│   └── phase1.md ... phase14.md
└── segment/
    ├── segment.ipynb
    └── output_fixed/
        ├── phase02_loaded_preview.png
        ├── bgr_vs_rgb.png
        ├── original_image.png
        ├── resized_image.png
        ├── flattened_pixel_matrix.png
        ├── pixel_matrix_cache.npz
        ├── kmeans_segmentation.png
        ├── kmeans_model_cache.npz
        ├── elbow_method.png
        ├── elbow_cache.npz
        ├── final_pipeline.png
        ├── kmeans_segmentation.joblib
        ├── cluster_distribution.png
        ├── label_map.png
        ├── cluster_boundaries.png
        ├── cluster_stats.json
        ├── phase10_kmeans_convergence_log.csv
        ├── phase10_kmeans_convergence_tracking.png
        ├── sklearn_opencv_k_comparison.png
        ├── sklearn_opencv_segmentation_diff.png
        ├── sklearn_opencv_comparison.json
        ├── minibatch_comparison.png
        ├── minibatch_results.json
        ├── silhouette_analysis.png
        ├── silhouette_map.png
        ├── silhouette_vs_elbow_segmentation.png
        ├── silhouette_results.json
        ├── k_evolution.gif
        ├── k_evolution.mp4
        ├── k_evolution_grid.png
        └── k_evolution_animation.json
```

---

## 4. Notebook Workflow

| Phase | Name | Main output |
|---:|---|---|
| 1 | Import Libraries and Global Configuration | environment/version log |
| 2 | Load the Image | `phase02_loaded_preview.png` |
| 3 | Convert BGR to RGB and Display the Original | `bgr_vs_rgb.png`, `original_image.png` |
| 4 | Resize the Image for Faster K-Means | `resized_image.png` |
| 5 | Flatten the Image into a 2D Pixel Feature Matrix | `flattened_pixel_matrix.png`, `pixel_matrix_cache.npz` |
| 6 | Baseline K-Means Clustering | `kmeans_segmentation.png`, `kmeans_model_cache.npz` |
| 7 | Find the Optimal K with Elbow Method | `elbow_method.png`, `elbow_cache.npz` |
| 8 | Final Pipeline: Re-fit with Optimal K and Save Model | `final_pipeline.png`, `kmeans_segmentation.joblib` |
| 9 | Cluster Interpretation and Inference Sanity Check | `cluster_stats.json`, `cluster_boundaries.png` |
| 10 | K-Means Convergence Tracking from Scratch | `phase10_kmeans_convergence_tracking.png`, `.csv` log |
| 11 | scikit-learn vs OpenCV K-Means Cross-Library Validation | `sklearn_opencv_comparison.json` |
| 12 | Mini-Batch K-Means: Speed / Quality Trade-off | `minibatch_results.json` |
| 13 | Silhouette Score: Validation of Cluster Quality | `silhouette_results.json` |
| 14 | K-Evolution Animation: From Coarse to Fine | `k_evolution.gif`, `k_evolution.mp4`, `k_evolution_grid.png` |

---

## 5. Key Phase Results

This section uses visual artifacts from `segment/output_fixed/` so each phase
can be reviewed from its actual notebook output.

<section id="phase-1">
  <h3>Phase 1 - Import Libraries and Global Configuration</h3>
  <p>This phase prepares the environment, reproducibility settings, target image size, and output folder used by the full pipeline.</p>
  <table>
    <thead>
      <tr><th>Setting</th><th>Current value</th></tr>
    </thead>
    <tbody>
      <tr><td>Random seed</td><td><code>42</code></td></tr>
      <tr><td>Target size</td><td><code>256 x 256</code></td></tr>
      <tr><td>Output folder</td><td><code>segment/output_fixed/</code></td></tr>
    </tbody>
  </table>
  <p><strong>Presentation point:</strong> this phase makes the notebook reproducible and gives all later phases one shared output location.</p>
</section>

<section id="phase-2">
  <h3>Phase 2 - Load the Image</h3>
  <p>The notebook loads <code>data_image/image-sea2.png</code> and verifies the source image before preprocessing.</p>
  <figure>
    <img src="segment/output_fixed/phase02_loaded_preview.png" alt="Loaded image preview" width="720">
    <figcaption>The image is loaded successfully with shape <code>(876, 1486, 3)</code> and is ready for color conversion.</figcaption>
  </figure>
</section>

<section id="phase-3">
  <h3>Phase 3 - Convert BGR to RGB and Display the Original</h3>
  <p>OpenCV reads images in BGR order, so this phase converts the image to RGB before visualization and K-Means processing.</p>
  <figure>
    <img src="segment/output_fixed/bgr_vs_rgb.png" alt="BGR versus RGB comparison" width="720">
    <figcaption>The comparison shows why channel conversion is required before interpreting image colors.</figcaption>
  </figure>
  <figure>
    <img src="segment/output_fixed/original_image.png" alt="Original RGB image" width="720">
    <figcaption>The RGB image becomes the visual baseline for later segmentation comparisons.</figcaption>
  </figure>
</section>

<section id="phase-4">
  <h3>Phase 4 - Resize the Image for Faster K-Means</h3>
  <p>The image is resized to <code>256 x 256</code>, reducing the pixel count from <code>1,301,736</code> to <code>65,536</code>.</p>
  <figure>
    <img src="segment/output_fixed/resized_image.png" alt="Resized image for K-Means" width="720">
    <figcaption>The resized image keeps the main visual structure while reducing computation by about <code>19.9x</code>.</figcaption>
  </figure>
</section>

<section id="phase-5">
  <h3>Phase 5 - Flatten the Image into a 2D Pixel Feature Matrix</h3>
  <p>The resized image is flattened from <code>(256, 256, 3)</code> into a pixel matrix of shape <code>(65536, 3)</code>.</p>
  <figure>
    <img src="segment/output_fixed/flattened_pixel_matrix.png" alt="Flattened RGB pixel matrix" width="720">
    <figcaption>Each pixel becomes one RGB data point, so K-Means clusters colors instead of semantic objects.</figcaption>
  </figure>
</section>

<section id="phase-6">
  <h3>Phase 6 - Baseline K-Means Clustering</h3>
  <p>This phase runs a baseline K-Means model with <code>K=5</code>, <code>n_init=3</code>, and <code>max_iter=300</code>.</p>
  <figure>
    <img src="segment/output_fixed/kmeans_segmentation.png" alt="Baseline K-Means segmentation" width="720">
    <figcaption>The baseline result shows that RGB clustering can group visually similar colors before final K selection.</figcaption>
  </figure>
  <table>
    <thead>
      <tr><th>Metric</th><th>Value</th></tr>
    </thead>
    <tbody>
      <tr><td>Fit wall-time</td><td><code>252.5 ms</code></td></tr>
      <tr><td>Iterations</td><td><code>9</code></td></tr>
      <tr><td>Inertia</td><td><code>74,285,056</code></td></tr>
    </tbody>
  </table>
</section>

<section id="phase-7">
  <h3>Phase 7 - Find the Optimal K with Elbow Method</h3>
  <p>The notebook evaluates <code>K=2..12</code> and uses KneeLocator to identify the elbow point.</p>
  <figure>
    <img src="segment/output_fixed/elbow_method.png" alt="Elbow method chart" width="720">
    <figcaption>KneeLocator selects <code>K=4</code>, which becomes the final compact model choice.</figcaption>
  </figure>
  <table>
    <thead>
      <tr><th>Decision</th><th>Value</th></tr>
    </thead>
    <tbody>
      <tr><td>Elbow-selected final K</td><td><code>4</code></td></tr>
      <tr><td>Inertia at K=4</td><td><code>98,960,048</code></td></tr>
      <tr><td>Interpretation</td><td>Compact segmentation with fewer color groups</td></tr>
    </tbody>
  </table>
</section>

<section id="phase-8">
  <h3>Phase 8 - Final Pipeline: Re-fit with Optimal K and Save Model</h3>
  <p>The final K-Means model is trained with <code>K=4</code> and saved as <code>output_fixed/kmeans_segmentation.joblib</code>.</p>
  <figure>
    <img src="segment/output_fixed/final_pipeline.png" alt="Final K-Means segmentation pipeline" width="720">
    <figcaption>The final segmentation balances compactness and visual interpretability.</figcaption>
  </figure>
  <figure>
    <img src="segment/output_fixed/cluster_distribution.png" alt="Final cluster distribution" width="720">
    <figcaption>The distribution shows how the <code>65,536</code> resized pixels are assigned across the four final clusters.</figcaption>
  </figure>
  <figure>
    <img src="segment/output_fixed/label_map.png" alt="Final label map" width="720">
    <figcaption>The label map shows the spatial structure of final cluster assignments.</figcaption>
  </figure>
  <table>
    <thead>
      <tr><th>Final metric</th><th>Value</th></tr>
    </thead>
    <tbody>
      <tr><td>Final K</td><td><code>4</code></td></tr>
      <tr><td>Iterations</td><td><code>15</code></td></tr>
      <tr><td>Fit wall-time</td><td><code>579.2 ms</code></td></tr>
      <tr><td>Final inertia</td><td><code>98,960,048</code></td></tr>
    </tbody>
  </table>
</section>

<section id="phase-9">
  <h3>Phase 9 - Cluster Interpretation and Inference Sanity Check</h3>
  <p>This phase explains the learned clusters and verifies that saved-model inference reproduces the final segmentation.</p>
  <figure>
    <img src="segment/output_fixed/cluster_boundaries.png" alt="Cluster boundaries" width="720">
    <figcaption>Cluster boundaries make the segmentation regions easier to inspect visually.</figcaption>
  </figure>
  <table>
    <thead>
      <tr><th>Check</th><th>Result</th></tr>
    </thead>
    <tbody>
      <tr><td>Reloaded labels match final labels</td><td><code>100.0000%</code></td></tr>
      <tr><td>Reloaded segmentation equals final segmentation</td><td>pass</td></tr>
      <tr><td>Prediction deterministic on same input</td><td>pass</td></tr>
      <tr><td>Boundary pixels</td><td><code>12,949</code> (<code>19.76%</code>)</td></tr>
    </tbody>
  </table>
</section>

<section id="phase-10">
  <h3>Phase 10 - K-Means Convergence Tracking from Scratch</h3>
  <p>This phase tracks inertia, centroid shift, and label changes over iterations to explain how K-Means converges.</p>
  <figure>
    <img src="segment/output_fixed/phase10_kmeans_convergence_tracking.png" alt="K-Means convergence tracking" width="720">
    <figcaption>Inertia decreases while centroid shift and label-change ratio move toward stability.</figcaption>
  </figure>
  <table>
    <thead>
      <tr><th>Tracked item</th><th>Value</th></tr>
    </thead>
    <tbody>
      <tr><td>First tracked inertia</td><td><code>151,829,632</code></td></tr>
      <tr><td>Final tracked inertia</td><td><code>127,416,880</code></td></tr>
      <tr><td>Stop iteration</td><td><code>20</code></td></tr>
      <tr><td>Iteration log</td><td><code>phase10_kmeans_convergence_log.csv</code></td></tr>
    </tbody>
  </table>
</section>

<section id="phase-11">
  <h3>Phase 11 - scikit-learn vs OpenCV K-Means Cross-Library Validation</h3>
  <p>This phase validates whether OpenCV can reproduce the scikit-learn final segmentation when initialized deterministically.</p>
  <figure>
    <img src="segment/output_fixed/sklearn_opencv_k_comparison.png" alt="scikit-learn versus OpenCV K comparison" width="720">
    <figcaption>OpenCV with deterministic initialization closely matches the scikit-learn result.</figcaption>
  </figure>
  <figure>
    <img src="segment/output_fixed/sklearn_opencv_segmentation_diff.png" alt="scikit-learn versus OpenCV segmentation difference" width="720">
    <figcaption>The difference map makes cross-library mismatch easy to inspect.</figcaption>
  </figure>
  <table>
    <thead>
      <tr><th>Metric</th><th>Value</th></tr>
    </thead>
    <tbody>
      <tr><td>Label agreement</td><td><code>99.9359%</code></td></tr>
      <tr><td>Max centroid diff</td><td><code>1</code> RGB unit</td></tr>
      <tr><td>Relative inertia diff</td><td><code>0.033412%</code></td></tr>
      <tr><td>OpenCV deterministic speedup</td><td><code>163.789x</code></td></tr>
    </tbody>
  </table>
</section>

<section id="phase-12">
  <h3>Phase 12 - Mini-Batch K-Means: Speed / Quality Trade-off</h3>
  <p>This phase checks whether Mini-Batch K-Means can approximate full K-Means with lower cost.</p>
  <figure>
    <img src="segment/output_fixed/minibatch_comparison.png" alt="Mini-Batch K-Means comparison" width="720">
    <figcaption>Mini-Batch with batch size <code>512</code> stays very close to full K-Means while improving speed.</figcaption>
  </figure>
  <table>
    <thead>
      <tr><th>Metric</th><th>Value</th></tr>
    </thead>
    <tbody>
      <tr><td>Best batch size</td><td><code>512</code></td></tr>
      <tr><td>Inertia increase vs full</td><td><code>+0.0542%</code></td></tr>
      <tr><td>Pixel close match</td><td><code>99.585%</code></td></tr>
      <tr><td>ARI / NMI</td><td><code>0.9916</code> / <code>0.9809</code></td></tr>
    </tbody>
  </table>
</section>

<section id="phase-13">
  <h3>Phase 13 - Silhouette Score: Validation of Cluster Quality</h3>
  <p>This phase evaluates cohesion and separation with Silhouette score on a stratified sample of <code>3,000</code> pixels.</p>
  <figure>
    <img src="segment/output_fixed/silhouette_analysis.png" alt="Silhouette score analysis" width="720">
    <figcaption>Silhouette prefers <code>K=5</code>, while the Elbow Method selects <code>K=4</code>.</figcaption>
  </figure>
  <figure>
    <img src="segment/output_fixed/silhouette_map.png" alt="Silhouette map" width="720">
    <figcaption>The silhouette map shows where the final segmentation is stronger or weaker.</figcaption>
  </figure>
  <figure>
    <img src="segment/output_fixed/silhouette_vs_elbow_segmentation.png" alt="Silhouette versus Elbow segmentation" width="720">
    <figcaption><code>K=4</code> remains valid because its silhouette score is only <code>0.0081</code> below the best score.</figcaption>
  </figure>
  <table>
    <thead>
      <tr><th>Decision point</th><th>Value</th></tr>
    </thead>
    <tbody>
      <tr><td>Elbow K</td><td><code>4</code></td></tr>
      <tr><td>Best silhouette K</td><td><code>5</code></td></tr>
      <tr><td>Silhouette at K=4</td><td><code>0.6656</code></td></tr>
      <tr><td>Best silhouette</td><td><code>0.6737</code></td></tr>
    </tbody>
  </table>
</section>

<section id="phase-14">
  <h3>Phase 14 - K-Evolution Animation: From Coarse to Fine</h3>
  <p>This phase visualizes segmentations for <code>K=2..12</code> so the viewer can see how extra clusters add visual detail.</p>
  <figure>
    <img src="segment/output_fixed/k_evolution_grid.png" alt="K evolution grid" width="720">
    <figcaption>The grid compares segmentation results across K values in one static view.</figcaption>
  </figure>
  <video controls width="720">
    <source src="segment/output_fixed/k_evolution.mp4" type="video/mp4">
    Your browser does not support the video tag.
  </video>
  <figure>
    <img src="segment/output_fixed/k_evolution.gif" alt="K evolution animation" width="720">
    <figcaption>The GIF fallback shows the transition from coarse segmentation to finer segmentation as K increases.</figcaption>
  </figure>
  <table>
    <thead>
      <tr><th>Animation item</th><th>Value</th></tr>
    </thead>
    <tbody>
      <tr><td>K range</td><td><code>2..12</code></td></tr>
      <tr><td>Frames</td><td><code>11</code></td></tr>
      <tr><td>FPS / duration</td><td><code>2 FPS</code> / <code>5.5 s</code></td></tr>
    </tbody>
  </table>
</section>

---

## 6. How to Run

Open:

```text
segment/segment.ipynb
```

Run all cells from top to bottom.

The notebook expects:

```text
data_image/image-sea2.png
```

The notebook writes current artifacts to:

```text
segment/output_fixed/
```

Important files to inspect after running:

```text
segment/output_fixed/elbow_method.png
segment/output_fixed/final_pipeline.png
segment/output_fixed/cluster_boundaries.png
segment/output_fixed/sklearn_opencv_comparison.json
segment/output_fixed/minibatch_results.json
segment/output_fixed/silhouette_results.json
segment/output_fixed/k_evolution.gif
```

---

## 7. Requirements

Main Python packages:

```text
opencv-python
numpy
pandas
matplotlib
pillow
scikit-learn
scipy
joblib
imageio
kneed
```

---

## 8. Presentation Guide

Use this section as a phase-by-phase talk track. The recommended speaking
pattern is:

```text
Phase -> code/pipeline action -> visual output -> conclusion
```

### Opening

```text
In this lab, I use K-Means for image segmentation. The input image is converted
into RGB pixel data, then K-Means groups visually similar colours into clusters.
The final goal is not object detection, but colour-based segmentation.
```

### Phase 1 - Import Libraries and Global Configuration

- **Say:** This phase prepares the notebook environment and makes the pipeline reproducible.
- **Point to:** the settings table: `RANDOM_SEED = 42`, `TARGET_SIZE = 256`, `OUTPUT_DIR = segment/output_fixed/`.
- **Conclusion:** every later phase uses the same seed, target image size, and output folder.

Suggested wording:

```text
Phase 1 is the setup phase. I define the libraries, random seed, target resize
size, and output directory. This is important because the later K-Means results
need to be reproducible and saved consistently.
```

### Phase 2 - Load the Image

- **Say:** This phase loads the source image before any preprocessing.
- **Point to:** `segment/output_fixed/phase02_loaded_preview.png`.
- **Conclusion:** the image is readable, has shape `(876, 1486, 3)`, and can move to preprocessing.

Suggested wording:

```text
Phase 2 loads the original image. At this point, I only check that the file can
be read correctly and that the image has three colour channels. No clustering
happens yet.
```

### Phase 3 - Convert BGR to RGB

- **Say:** OpenCV reads colour images as BGR, while matplotlib and human interpretation usually expect RGB.
- **Point to:** `bgr_vs_rgb.png` and `original_image.png`.
- **Conclusion:** this prevents wrong colour interpretation before K-Means.

Suggested wording:

```text
Phase 3 fixes the colour channel order. If I skip this step, the image can still
be processed, but the displayed colours are misleading. After conversion, the
visual output matches the real RGB image.
```

### Phase 4 - Resize the Image

- **Say:** The original image is large, so resizing reduces computation.
- **Point to:** `resized_image.png`.
- **Conclusion:** the pixel count drops from `1,301,736` to `65,536`, about `19.9x` fewer pixels.

Suggested wording:

```text
Phase 4 resizes the image to 256 by 256. K-Means works on pixels, so fewer
pixels means faster training. The resized image still preserves enough visual
structure for colour segmentation.
```

### Phase 5 - Flatten Pixels into ML Data

- **Say:** K-Means does not receive the image as a 2D picture; it receives a table of RGB pixels.
- **Point to:** `flattened_pixel_matrix.png`.
- **Conclusion:** the feature matrix shape becomes `(65536, 3)`.

Suggested wording:

```text
Phase 5 changes the image from height, width, and channel format into a matrix.
Each row is one pixel, and the three columns are R, G, and B. This is the real
input format for K-Means.
```

### Phase 6 - Baseline K-Means

- **Say:** A baseline model is run before selecting the final K.
- **Point to:** `kmeans_segmentation.png`.
- **Conclusion:** baseline `K=5` proves RGB clustering can already create meaningful colour groups.

Suggested wording:

```text
Phase 6 runs a baseline K-Means model with K equal to 5. This gives an initial
segmentation result before the notebook searches for the best K. It acts as a
reference point, not the final decision.
```

### Phase 7 - Elbow Method

- **Say:** This phase evaluates multiple K values and looks for the elbow point in inertia.
- **Point to:** `elbow_method.png`.
- **Conclusion:** KneeLocator selects `K=4` as the compact final K.

Suggested wording:

```text
Phase 7 searches K from 2 to 12. Inertia decreases when K increases, but after
a certain point the improvement becomes smaller. The elbow point is K=4, so I
use K=4 as the final compact segmentation choice.
```

### Phase 8 - Final K-Means Pipeline

- **Say:** The final model is trained again using the selected `K=4`.
- **Point to:** `final_pipeline.png`, `cluster_distribution.png`, and `label_map.png`.
- **Conclusion:** final inertia is `98,960,048`, and the model is saved as `kmeans_segmentation.joblib`.

Suggested wording:

```text
Phase 8 is the final training phase. I refit K-Means with K=4, reconstruct the
segmented image from the cluster centroids, and save the trained model. The
visual result shows the final colour-based segmentation.
```

### Phase 9 - Cluster Interpretation

- **Say:** This phase checks whether the saved model gives stable predictions and interprets the cluster regions.
- **Point to:** `cluster_boundaries.png`.
- **Conclusion:** reloaded labels match final labels at `100.0000%`.

Suggested wording:

```text
Phase 9 is an interpretation and sanity-check phase. I verify that reloading the
saved model produces the same segmentation. The boundary visualization helps
show where the clusters separate in the image.
```

### Phase 10 - K-Means Convergence Tracking

- **Say:** This phase explains how K-Means optimizes over iterations.
- **Point to:** `phase10_kmeans_convergence_tracking.png`.
- **Conclusion:** inertia decreases, centroid shift becomes smaller, and label changes approach stability.

Suggested wording:

```text
Phase 10 is useful for explaining the algorithm. K-Means repeatedly assigns
pixels to the nearest centroid and updates centroids. The plot shows that the
optimization becomes more stable over iterations.
```

Formula wording:

```text
The assignment step chooses the nearest centroid for each pixel. The update
step recalculates each centroid as the mean RGB value of the pixels assigned to
that cluster.
```

### Phase 11 - scikit-learn vs OpenCV Validation

- **Say:** This phase checks whether another library can reproduce the final result.
- **Point to:** `sklearn_opencv_k_comparison.png` and `sklearn_opencv_segmentation_diff.png`.
- **Conclusion:** label agreement is `99.9359%`, and max centroid difference is only `1` RGB unit.

Suggested wording:

```text
Phase 11 validates the result across libraries. scikit-learn is used for the
main training flow, and OpenCV is used as a cross-check. Because the results are
almost identical, the final segmentation is not just a library-specific accident.
```

### Phase 12 - Mini-Batch K-Means

- **Say:** This phase tests a faster approximation of full K-Means.
- **Point to:** `minibatch_comparison.png`.
- **Conclusion:** best batch size is `512`, with only `+0.0542%` inertia increase versus full K-Means.

Suggested wording:

```text
Phase 12 compares full K-Means with Mini-Batch K-Means. Mini-Batch uses smaller
chunks of data, so it can be faster. In this run, the quality loss is very small,
so Mini-Batch is a practical option when speed matters.
```

### Phase 13 - Silhouette Validation

- **Say:** This phase checks cluster quality from another perspective.
- **Point to:** `silhouette_analysis.png`, `silhouette_map.png`, and `silhouette_vs_elbow_segmentation.png`.
- **Conclusion:** Silhouette prefers `K=5`, but `K=4` is still strong because the score gap is only `0.0081`.

Suggested wording:

```text
Phase 13 shows that Elbow and Silhouette do not always choose the same K.
Elbow selects K=4 because it focuses on compactness and simplicity. Silhouette
selects K=5 because it focuses on separation. Since K=4 is only 0.0081 below
the best silhouette score, K=4 remains a valid final choice.
```

Defense note:

```text
If asked why I did not choose K=5, my answer is: K=5 is a valid finer
alternative, but K=4 gives a simpler model with almost the same silhouette
quality. For this report, I prioritize compact and interpretable segmentation.
```

### Phase 14 - K-Evolution Animation

- **Say:** This phase shows how segmentation changes when K increases.
- **Point to:** `k_evolution_grid.png`, `k_evolution.mp4`, or `k_evolution.gif`.
- **Conclusion:** small K is coarse, larger K adds detail, but too many clusters can make the result less simple.

Suggested wording:

```text
Phase 14 is the visual summary of K selection. When K is small, the image is
segmented into broad colour groups. When K increases, the image gains more
detail. This supports the final decision that K=4 is a compact result, while
K=5 can be mentioned as a finer alternative.
```

### Closing

```text
To conclude, this project converts an image into RGB pixel data and applies
K-Means to group similar colours. The current final model uses K=4 from the
Elbow Method. Silhouette suggests K=5, but K=4 remains strong and easier to
interpret, so it is the selected final segmentation for this lab.
```

---

## 9. Limitations

K-Means segmentation here uses only RGB features.

Limitations:

- It does not understand object semantics.
- It does not use pixel location directly.
- Similar colours in different regions may be grouped together.
- Fine boundaries may be simplified.
- Lighting and shadows can change cluster assignment.

Possible improvements:

- Add `(x, y)` coordinates as spatial features.
- Try HSV or LAB colour spaces.
- Compare with GMM, DBSCAN, or graph-based segmentation.
- Add quantitative image-quality metrics such as PSNR or SSIM.
- Build a small inference UI for uploaded images.

---

## 10. Final Conclusion

The latest notebook run successfully applies **K-Means clustering** to segment
`image-sea2.png` by grouping similar RGB pixels.

The current final model uses:

```text
K = 4
```

This value comes from the current Elbow Method run. Silhouette validation
prefers `K=5`, but confirms that `K=4` remains a strong and valid compact
segmentation choice.

The model and output artifacts are stored in:

```text
segment/output_fixed/
```

---

## Author

| Field | Value |
|---|---|
| Name | Võ Anh Nhật |
| Email | [voanhnhat1612@gmail.com](mailto:voanhnhat1612@gmail.com) |
| Phone | [+84 335 052 899](tel:+84335052899) |
| University | Ho Chi Minh City University of Transport |
| Project | K-Means Image Segmentation Lab |
