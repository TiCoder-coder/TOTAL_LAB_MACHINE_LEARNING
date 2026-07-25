# phase_8 — Nhật ký thực nghiệm

**Mã phase**: `phase_8`
**Thời điểm ghi log**: `2026-07-02T09:33:43.612075`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: 2D-PCA sẽ giải thích được ~20–35% variance tổng, đủ để visualize phân bố feature space. Val/Test sẽ transform bằng PCA đã fit trên train (không refit). PC1 có thể tương quan mạnh với TotalSpent / Income (spending axis); PC2 tương quan với Recency / Tenure (recency axis).

---

## 2. Configuration (Thiết lập thực nghiệm)

- **algorithm**: `PCA (sklearn.decomposition.PCA)`
- **n_components**: `2`
- **random_state**: `42`
- **fit_scope**: `Train only (X_train_processed)`
- **transform_scope**: `Train / Val / Test / Full`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **input_matrix**: `X_train_processed (Phase 7 output)`
- **input_shape**:
  
  - 1792
  - 4
- **input_features_count**: `4`

---

## 4. Result (Kết quả)

- **pca_explained_variance**:
  - **PC1**:
  - **explained_variance**: `1.7305935105755699`
- **explained_variance_percent**: `43.2407`
- **PC2**:
  - **explained_variance**: `1.0005816720355063`
- **explained_variance_percent**: `25.0006`
- **cumulative_percent**: `111.482`
- **top_pc1_loadings_features**:
  
  - numeric__Income
  - numeric__NumWebVisitsMonth
  - numeric__Age
  - numeric__Recency
- **top_pc2_loadings_features**:
  
  - numeric__Recency
  - numeric__Age
  - numeric__Income
  - numeric__NumWebVisitsMonth
- **pca_coordinate_summary**:
  - **train_pc1_mean**: `-0.0`
- **train_pc2_mean**: `0.0`
- **val_pc1_mean**: `-0.025206`
- **test_pc1_mean**: `-0.093997`
- **quality_checks_pass**: `True`
- **plots_saved**:
  
  - phase8_pca_feature_space_diagnostics.png
  - phase8_numeric_clustering_feature_correlation_heatmap.png
  - phase8_train_validation_test_pca_projection.png
  - phase8_tsne_2d_projection.png
  - phase8_curse_of_dimensionality.png

---

## 5. Conclusion (Kết luận)

PCA 2D giai thich 111.48% variance. tSNE visualize nonlinear manifold. Curse-of-dim: 4 components capture 95% variance. Verdict: LOW RISK - features << samples -> K-Means co the chay truc tiep tren full dim.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- PC1 variance = 43.24% (chinh), PC2 = 25.0%.
- tSNE 2D projection visualize nonlinear manifold structure (khac voi PCA linear).
- Curse-of-dim: effective dim ~ 4 << 4 features -> co the dung PCA truoc K-Means.
- PCA khong dung de clustering — chi la diagnostic visualization. Clustering se chay tren full feature matrix (X_train_processed) o Phase 9-12.

---

**File log tương ứng JSON**: `phase_8_log.json`
