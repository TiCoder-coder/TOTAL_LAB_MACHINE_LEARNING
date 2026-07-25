# phase_23 — Nhật ký thực nghiệm

**Mã phase**: `phase_23`
**Thời điểm ghi log**: `2026-07-10T02:41:21.219057`

---

## 1. Hypothesis (Giả thuyết)

K-Means final model can be evaluated cleanly on test data without refitting. Internal and external test breakdown helps determine whether weak augmented-test metrics come from model quality or external-data distribution shift.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **model**: `K-Means`
- **final_k**: `2`
- **fit_scope**: `Train only from Phase 18`
- **evaluation_scope**: `Internal test + external test + final augmented test`
- **metrics**:
  
  - Inertia / WCSS
  - WCSS per sample
  - Silhouette score
  - Davies-Bouldin score
  - Calinski-Harabasz score
  - Dunn index
  - Negative silhouette percent
  - Balance ratio
  - Cluster size CV

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **test_matrix**: `X_test_processed`
- **test_shape**:
  
  - 4562
  - 3
- **internal_test_shape**:
  
  - 224
  - 3
- **external_test_shape**:
  
  - 4338
  - 3
- **test_source_summary**:
  
  - {'model_name': 'K-Means', 'evaluation_split': 'internal_test', 'FINAL_K': 2, 'n_samples': 224, 'n_features': 3, 'observed_clusters': 2, 'missing_cluster_count': 0, 'inertia_wcss': 305.3858161426692, 'wcss_per_sample': 1.363329536351202, 'silhouette_score': 0.4467595341585236, 'davies_bouldin_score': 0.6781584534389917, 'calinski_harabasz_score': 170.13622227648554, 'dunn_index': 0.009751818601833039, 'mean_centroid_distance': 1.1573494307226786, 'median_centroid_distance': 1.1678921514314866, 'std_centroid_distance': 0.1545051182229693, 'max_centroid_distance': 1.4805505265606873, 'negative_silhouette_percent': 12.053571428571429, 'balance_ratio': 0.2655367231638418, 'cluster_size_cv': 0.5803571428571429, 'smallest_cluster_percent': 20.9821, 'largest_cluster_percent': 79.0179}
  - {'model_name': 'K-Means', 'evaluation_split': 'external_test', 'FINAL_K': 2, 'n_samples': 4338, 'n_features': 3, 'observed_clusters': 2, 'missing_cluster_count': 0, 'inertia_wcss': 5638.461126117572, 'wcss_per_sample': 1.2997835698749591, 'silhouette_score': 0.4610938861681521, 'davies_bouldin_score': 0.8831222215600433, 'calinski_harabasz_score': 1225.573323402895, 'dunn_index': 0.004642097930139206, 'mean_centroid_distance': 1.1325271124090721, 'median_centroid_distance': 1.1307235059153313, 'std_centroid_distance': 0.13101873733679625, 'max_centroid_distance': 1.950097229765814, 'negative_silhouette_percent': 0.4149377593360996, 'balance_ratio': 0.11545384417588068, 'cluster_size_cv': 0.792992162286768, 'smallest_cluster_percent': 10.3504, 'largest_cluster_percent': 89.6496}
  - {'model_name': 'K-Means', 'evaluation_split': 'augmented_test', 'FINAL_K': 2, 'n_samples': 4562, 'n_features': 3, 'observed_clusters': 2, 'missing_cluster_count': 0, 'inertia_wcss': 5563.701631705408, 'wcss_per_sample': 1.219575105590839, 'silhouette_score': 0.2766603888246397, 'davies_bouldin_score': 1.4379618098277054, 'calinski_harabasz_score': 1519.9283966186647, 'dunn_index': 0.004010314482214139, 'mean_centroid_distance': 1.0511764340834373, 'median_centroid_distance': 1.0206574071607393, 'std_centroid_distance': 0.3385309587297267, 'max_centroid_distance': 2.0292441451805305, 'negative_silhouette_percent': 12.319158263919332, 'balance_ratio': 0.3537091988130564, 'cluster_size_cv': 0.4774221832529592, 'smallest_cluster_percent': 26.1289, 'largest_cluster_percent': 73.8711}

---

## 4. Result (Kết quả)

- **summary**:
  
  - {'model_name': 'K-Means', 'evaluation_split': 'augmented_test', 'fit_scope': 'train_only', 'test_source': 'test_raw after internal holdout plus external append', 'FINAL_K': 2, 'n_samples': 4562, 'n_features': 3, 'observed_clusters': 2, 'missing_cluster_count': 0, 'inertia_wcss': 5563.701631705408, 'wcss_per_sample': 1.219575105590839, 'silhouette_score': 0.2766603888246397, 'davies_bouldin_score': 1.4379618098277054, 'calinski_harabasz_score': 1519.9283966186647, 'dunn_index': 0.004010314482214139, 'mean_centroid_distance': 1.0511764340834373, 'median_centroid_distance': 1.0206574071607393, 'std_centroid_distance': 0.3385309587297267, 'max_centroid_distance': 2.0292441451805305, 'negative_silhouette_percent': 12.319158263919332, 'balance_ratio': 0.3537091988130564, 'cluster_size_cv': 0.4774221832529592, 'smallest_cluster_percent': 26.1289, 'largest_cluster_percent': 73.8711}
- **source_metric_summary**:
  
  - {'model_name': 'K-Means', 'evaluation_split': 'internal_test', 'FINAL_K': 2, 'n_samples': 224, 'n_features': 3, 'observed_clusters': 2, 'missing_cluster_count': 0, 'inertia_wcss': 305.3858161426692, 'wcss_per_sample': 1.363329536351202, 'silhouette_score': 0.4467595341585236, 'davies_bouldin_score': 0.6781584534389917, 'calinski_harabasz_score': 170.13622227648554, 'dunn_index': 0.009751818601833039, 'mean_centroid_distance': 1.1573494307226786, 'median_centroid_distance': 1.1678921514314866, 'std_centroid_distance': 0.1545051182229693, 'max_centroid_distance': 1.4805505265606873, 'negative_silhouette_percent': 12.053571428571429, 'balance_ratio': 0.2655367231638418, 'cluster_size_cv': 0.5803571428571429, 'smallest_cluster_percent': 20.9821, 'largest_cluster_percent': 79.0179}
  - {'model_name': 'K-Means', 'evaluation_split': 'external_test', 'FINAL_K': 2, 'n_samples': 4338, 'n_features': 3, 'observed_clusters': 2, 'missing_cluster_count': 0, 'inertia_wcss': 5638.461126117572, 'wcss_per_sample': 1.2997835698749591, 'silhouette_score': 0.4610938861681521, 'davies_bouldin_score': 0.8831222215600433, 'calinski_harabasz_score': 1225.573323402895, 'dunn_index': 0.004642097930139206, 'mean_centroid_distance': 1.1325271124090721, 'median_centroid_distance': 1.1307235059153313, 'std_centroid_distance': 0.13101873733679625, 'max_centroid_distance': 1.950097229765814, 'negative_silhouette_percent': 0.4149377593360996, 'balance_ratio': 0.11545384417588068, 'cluster_size_cv': 0.792992162286768, 'smallest_cluster_percent': 10.3504, 'largest_cluster_percent': 89.6496}
  - {'model_name': 'K-Means', 'evaluation_split': 'augmented_test', 'FINAL_K': 2, 'n_samples': 4562, 'n_features': 3, 'observed_clusters': 2, 'missing_cluster_count': 0, 'inertia_wcss': 5563.701631705408, 'wcss_per_sample': 1.219575105590839, 'silhouette_score': 0.2766603888246397, 'davies_bouldin_score': 1.4379618098277054, 'calinski_harabasz_score': 1519.9283966186647, 'dunn_index': 0.004010314482214139, 'mean_centroid_distance': 1.0511764340834373, 'median_centroid_distance': 1.0206574071607393, 'std_centroid_distance': 0.3385309587297267, 'max_centroid_distance': 2.0292441451805305, 'negative_silhouette_percent': 12.319158263919332, 'balance_ratio': 0.3537091988130564, 'cluster_size_cv': 0.4774221832529592, 'smallest_cluster_percent': 26.1289, 'largest_cluster_percent': 73.8711}
- **cluster_balance**:
  
  - {'model_name': 'K-Means', 'evaluation_split': 'augmented_test', 'FINAL_K': 2, 'n_samples': 4562, 'observed_clusters': 2, 'missing_cluster_count': 0, 'min_cluster_size': 1192, 'max_cluster_size': 3370, 'smallest_cluster_percent': 26.1289, 'largest_cluster_percent': 73.8711, 'balance_ratio': 0.3537091988130564, 'cluster_size_cv': 0.4774221832529592}
- **cluster_distribution**:
  
  - {'split': 'test', 'cluster': 0, 'Cluster_Label': 'Cluster 0', 'customers': 1192, 'percent': 26.1289, 'is_missing_cluster': False}
  - {'split': 'test', 'cluster': 1, 'Cluster_Label': 'Cluster 1', 'customers': 3370, 'percent': 73.8711, 'is_missing_cluster': False}
- **csv_logs_saved**:
  
  - phase25_kmeans_test_quality_checks.csv
  - phase25_kmeans_test_summary.csv
  - phase25_kmeans_test_metric_details.csv
  - phase25_test_source_metric_summary.csv
  - phase25_test_source_cluster_distribution.csv
  - phase25_kmeans_test_cluster_balance.csv
  - phase25_kmeans_test_cluster_distribution.csv
  - phase25_kmeans_test_per_cluster_silhouette_wcss.csv
  - phase25_kmeans_test_distribution_drift.csv
  - phase25_optional_label_metric_status.csv
  - phase25_kmeans_test_predictions.csv
  - phase25_kmeans_test_dunn_detail.csv
- **plots_saved**:
  
  - phase25_kmeans_test_metric_summary.png
  - phase25_test_source_metric_breakdown.png
  - phase25_kmeans_test_pca_projection.png
  - phase25_kmeans_test_cluster_distribution.png
  - phase25_kmeans_test_silhouette_by_cluster.png
  - phase25_kmeans_test_centroid_distance_wcss.png

---

## 5. Conclusion (Kết luận)

Phase 23 evaluated K-Means on internal, external, and augmented test sources. Augmented test: silhouette=0.2767, Davies-Bouldin=1.4380, Calinski-Harabasz=1519.93, Dunn=0.0040.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Train is used only as the fitted model source, not as a Phase 23 evaluation split.
- Validation remains the Phase 18 validation check; test is isolated here as final holdout evaluation.
- Compare internal_test vs external_test before concluding that the model itself is weak.
- Ground-truth label metrics are documented as not applicable unless trusted segment labels are provided.

---

**File log tương ứng JSON**: `phase_23_log.json`
