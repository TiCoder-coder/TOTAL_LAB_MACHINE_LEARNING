# Define Problem - K-Means Image Segmentation

> Updated problem definition for the current notebook run.

---

## 1. Problem Statement

**Input**: one RGB image, currently:

```text
data_image/image-liquid.jpg
```

The image is loaded through OpenCV, converted from BGR to RGB, and resized to:

```text
256 x 256
```

**Output**: a segmented / quantized image where every pixel is replaced by its
assigned cluster centroid colour.

**Method**: K-Means clustering in RGB feature space.

---

## 2. Formal Definition

Given:

- Resized image `I` with shape `(256, 256, 3)`
- Pixel matrix `X` with shape `(65536, 3)`
- Number of clusters `K`

K-Means learns:

- Centroids `mu_1, ..., mu_K` in RGB space
- Cluster assignment `c(i)` for every pixel `x_i`

The objective is to minimize inertia:

```text
J = sum_i || x_i - mu_c(i) ||^2
```

---

## 3. Current Pipeline

```text
image-liquid.jpg
    -> cv2.imread(...)
    -> BGR to RGB
    -> resize to 256 x 256
    -> flatten to (65536, 3)
    -> baseline K-Means K=4
    -> Elbow search K=2..12
    -> final K-Means K=5
    -> cluster interpretation
    -> OpenCV / Mini-Batch / Silhouette validation
    -> K-evolution artifacts generated inside Phase 7
```

---

## 4. Current Sub-Problems

### 4.1 K selection

Current methods:

- Elbow Method with `KneeLocator`
- Silhouette score on a stratified subsample

Current result:

```text
Elbow K = 5
Silhouette best K = 2
```

Interpretation:

- `K=5` is the current final model selected by Elbow.
- `K=2` has the best Silhouette score, but it is visually too coarse for the
  segmentation goal.
- This disagreement is expected because Elbow measures diminishing inertia
  improvement while Silhouette measures compactness/separation.

### 4.2 Cross-library validation

The notebook compares:

- `sklearn.cluster.KMeans`
- `cv2.kmeans`

Current result:

```text
Label agreement = 99.9695%
Inertia relative difference = 0.000442%
```

### 4.3 Scalability

Mini-Batch K-Means is tested with batch sizes:

```text
256, 512, 1024, 2048, 4096
```

Current best:

```text
batch_size = 256
ARI = 0.9953
NMI = 0.9899
inertia increase = +0.0150%
```

### 4.4 Quality assessment

Silhouette score checks cluster separation:

```text
s(i) = (b(i) - a(i)) / max(a(i), b(i))
```

Current final-K score:

```text
Silhouette at K=5 = 0.4258
```

This is acceptable for a visual segmentation chosen by Elbow, even though
Silhouette numerically prefers the coarser `K=2` split.

---

## 5. Constraints

| Constraint | Current value |
|---|---:|
| Resize size | `256 x 256` |
| Pixel count after resize | `65,536` |
| K search range | `2..12` |
| Random seed | `42` |
| Output directory | `segment/output_fixed/` |
| Feature space | RGB only |

---

## 6. Success Criteria

Current notebook satisfies:

- Pipeline runs through Phase 1 to Phase 13.
- Final model is saved and loadable.
- Final interpretation contains 5 clusters.
- OpenCV deterministic result closely matches sklearn.
- Mini-Batch result stays close to full K-Means.
- Silhouette analysis is reported and its disagreement with Elbow is explained.
- K-evolution GIF/MP4 artifacts are generated.

---

## 7. Out of Scope

- Semantic segmentation with labelled classes.
- Deep learning models such as U-Net.
- Real-time video segmentation.
- Multi-image batch processing.
- Spatial coherence from `(x, y)` features.

---

## 8. Tech Stack

| Layer | Tool |
|---|---|
| Language | Python |
| K-Means | scikit-learn, OpenCV |
| Mini-Batch | scikit-learn `MiniBatchKMeans` |
| Silhouette | scikit-learn |
| Matching / metrics | scipy, scikit-learn |
| Image I/O | OpenCV, PIL |
| Visualization | matplotlib |
| Persistence | joblib, NumPy NPZ, JSON |
| Animation | Pillow writer, OpenCV video writer |

---

## Author

| Field | Value |
|---|---|
| Name | Võ Anh Nhật |
| Email | [voanhnhat1612@gmail.com](mailto:voanhnhat1612@gmail.com) |
| Phone | [+84 335 052 899](tel:+84335052899) |
| University | Ho Chi Minh City University of Transport |
| Project | K-Means Image Segmentation Lab |
