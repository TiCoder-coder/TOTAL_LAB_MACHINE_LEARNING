# Discuss with AI - K-MEANS_IMAGE_SEGMENTATION

> Current discussion summary updated from the latest notebook run.

---

## 1. Current State

The project now uses:

```text
segment/segment.ipynb
data_image/image-liquid.jpg
segment/output_fixed/
```

The notebook is a 13-phase K-Means image segmentation pipeline. K-evolution
artifacts exist, but they are generated inside Phase 7 rather than a separate
notebook Phase 14.

Important correction from older discussions:

- Old docs mention `segment/output/`; current outputs are in `segment/output_fixed/`.
- Old docs mention `image-sea2.png`; the current notebook loads `image-liquid.jpg`.
- Old docs mention final `K=4` or `K=6`; the current Elbow-selected final K is `5`.
- Silhouette currently prefers `K=2`, not `K=5` or `K=8`.

---

## 2. Current Decisions

### 2.1 Resize

The input image is resized to `(256, 256, 3)`.

Reason:

- Reduces the pixel matrix to `65,536` rows.
- Makes K-Means fast enough for notebook demonstration.
- Preserves enough visual structure for colour segmentation.

### 2.2 Random seed

The notebook uses:

```text
RANDOM_SEED = 42
```

Reason:

- Makes sklearn K-Means reproducible.
- Makes Mini-Batch deterministic when `random_state=42`.

### 2.3 K range

The notebook searches:

```text
K = 2..12
```

Reason:

- Low K values show coarse segmentation.
- Higher K values show finer colour detail.
- The range is small enough to run quickly.

### 2.4 Baseline and final K

Current Phase 6 baseline:

```text
K_CLUSTERS = 4
```

Current Elbow Method result:

```text
K_FINAL = 5
```

Current Silhouette result:

```text
Best K = 2
```

Decision:

```text
Use K=5 as the current final model.
Mention K=2 as the silhouette-preferred but visually too-coarse alternative.
```

### 2.5 Cross-library validation

OpenCV validation remains important because OpenCV can be faster in deployment.

Current result:

```text
sklearn vs deterministic OpenCV label agreement = 99.9695%
relative inertia difference = 0.000442%
```

### 2.6 Mini-Batch validation

Mini-Batch is kept as the scalability comparison.

Current best:

```text
batch_size = 256
inertia increase = +0.0150%
ARI = 0.9953
NMI = 0.9899
```

---

## 3. Current Insights

1. Elbow and Silhouette do not choose the same K in the latest run.
2. Elbow selects `K=5`, which gives five interpretable colour groups.
3. Silhouette selects `K=2`, because two broad colour groups are most separated.
4. `K=2` is useful for explaining the metric, but too coarse as the final visual result.
5. OpenCV with deterministic initialization is extremely close to sklearn.
6. Mini-Batch quality is strong enough for a scalability argument.

---

## 4. Presentation Answer for K Disagreement

Suggested explanation:

```text
Elbow and Silhouette optimize different goals. Elbow focuses on diminishing
inertia improvement and selects K=5 for the final visual segmentation.
Silhouette focuses on cluster separation and selects K=2, because two broad
colour groups are very clearly separated. For this lab, K=5 is the better final
choice because it keeps more useful image detail.
```

---

## 5. Documentation Rule

When explaining the project, use `segment.ipynb` and `segment/output_fixed/*`
as source of truth. Do not rely on older numbers from historical notes.

---

## Author

| Field | Value |
|---|---|
| Name | Võ Anh Nhật |
| Email | [voanhnhat1612@gmail.com](mailto:voanhnhat1612@gmail.com) |
| Phone | [+84 335 052 899](tel:+84335052899) |
| University | Ho Chi Minh City University of Transport |
| Project | K-Means Image Segmentation Lab |
