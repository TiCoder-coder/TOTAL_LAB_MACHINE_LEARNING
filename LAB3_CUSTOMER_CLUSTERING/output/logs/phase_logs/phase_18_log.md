# phase_18 — Nhật ký thực nghiệm

**Mã phase**: `phase_18`
**Thời điểm ghi log**: `2026-07-10T02:41:08.676180`

---

## 1. Hypothesis (Giả thuyết)

K-Means cuối cùng được re-fit với n_init=50 và max_iter=500 trên training matrix tại FINAL_K. Phase 18 dùng validation set để validate mô hình; test-only evaluation được tách sang Phase 23.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **kmeans_params**:
  - **n_clusters**: `2`
- **init**: `k-means++`
- **n_init**: `50`
- **max_iter**: `500`
- **random_state**: `42`
- **algorithm**: `lloyd`
- **fit_scope**: `Train only`
- **validation_scope**: `Validation only`
- **prediction_scope**: `Train / Validation / Test / Full`
- **test_evaluation_scope**: `Deferred to Phase 23`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **input_matrix**: `X_train_processed`
- **train_shape**:
  
  - 1792
  - 3
- **validation_shape**:
  
  - 224
  - 3
- **test_shape**:
  
  - 4562
  - 3
- **full_shape**:
  
  - 6578
  - 3
- **selected_final_k**: `2`

---

## 4. Result (Kết quả)

- **final_model_n_iter**: `5`
- **final_model_inertia**: `1686.5362257068618`
- **validation_metrics**:
  
  - {'split': 'validation', 'rows': 224, 'processed_features': 3, 'observed_clusters': 2, 'silhouette_score': 0.3687845964820498, 'davies_bouldin_score': 1.0844535781414504, 'calinski_harabasz_score': 158.1261347116272, 'mean_centroid_distance': 0.9374925689639539, 'median_centroid_distance': 0.9404044374276577, 'std_centroid_distance': 0.3264442689648147, 'min_centroid_distance': 0.1120170974252568, 'max_centroid_distance': 2.1382164374411006}
- **validation_cluster_distribution**:
  
  - {'Split': 'validation', 'Cluster': 0, 'customers': 136, 'percent': 60.7143}
  - {'Split': 'validation', 'Cluster': 1, 'customers': 88, 'percent': 39.2857}
- **test_evaluation_deferred_to**: `phase_23`
- **artifact_saved**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase20_final_kmeans_model.joblib`
- **csv_logs_saved**:
  
  - phase20_train_clustered.csv
  - phase20_validation_clustered.csv
  - phase20_test_clustered.csv
  - phase20_clustered_results.csv
  - phase20_validation_metrics.csv
  - phase20_validation_metrics_only.csv
  - phase20_cluster_distribution.csv
  - phase20_validation_cluster_distribution.csv
  - phase20_final_kmeans_centroids.csv
  - phase20_model_summary.csv
- **plots_saved**:
  
  - phase20_validation_kmeans_distribution_and_metrics.png
  - phase20_validation_kmeans_pca_projection.png

---

## 5. Conclusion (Kết luận)

K-Means final model đã fit xong với FINAL_K=2. validation silhouette=0.3688, validation Davies-Bouldin=1.0845. Train được dùng để fit; test sẽ được đánh giá riêng ở Phase 23. Model artifact saved tại `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase20_final_kmeans_model.joblib`.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Trên VALIDATION: silhouette = 0.3688.
- Train inertia = 1687 chỉ là fit diagnostic của mô hình K-Means.
- Test labels được chuẩn bị để Phase 23 đánh giá trên augmented test set.
- Cluster distribution giữa train/validation/test vẫn được Phase 20 dùng cho stability check.

---

**File log tương ứng JSON**: `phase_18_log.json`
