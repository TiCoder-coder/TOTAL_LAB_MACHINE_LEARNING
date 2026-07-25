# phase_20 — Nhật ký thực nghiệm

**Mã phase**: `phase_20`
**Thời điểm ghi log**: `2026-07-10T02:41:13.991804`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: Cluster sẽ reproduce được ở validation/test với high stability — metric drift (silhouette, inertia normalized) < 10% so với train. Distribution drift (% cluster size) < 5% absolute. Nếu drift lớn → overfitting warning hoặc data không đủ homogeneous across splits.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **stability_metrics**:
  
  - silhouette
  - inertia_per_sample
  - balance_ratio
- **distribution_drift_metric**: `abs(cluster_pct_test - cluster_pct_train)`
- **thresholds**:
  - **metric_drift_warning_percent**: `8.0`
- **metric_drift_high_severity_percent**: `15.0`
- **distribution_drift_warning_percent**: `4.0`
- **fit_scope**: `Reuse K-Means model fitted at Phase 18 (no refit)`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **splits_evaluated**:
  
  - train
  - validation
  - test
  - full
- **input_model**: `Phase 18 final K-Means model`

---

## 4. Result (Kết quả)

- **overall_stability_status**: `Needs Review`
- **overall_stability_level**: `Unstable / High drift signal`
- **warning_count**: `4`
- **high_severity_count**: `2`
- **internal_metrics_by_split**:
  
  - {'split': 'train', 'rows': 1792, 'processed_features': 3, 'observed_clusters': 2, 'missing_cluster_count': 0, 'silhouette_score': 0.4098633814755025, 'davies_bouldin_score': 0.9732202542616495, 'calinski_harabasz_score': 1610.625230183468, 'mean_centroid_distance': 0.9068831743827513, 'median_centroid_distance': 0.8887731709198876, 'std_centroid_distance': 0.3445436915726739, 'min_centroid_distance': 0.06130660944579551, 'max_centroid_distance': 2.1828514789225197}
  - {'split': 'validation', 'rows': 224, 'processed_features': 3, 'observed_clusters': 2, 'missing_cluster_count': 0, 'silhouette_score': 0.3687845964820498, 'davies_bouldin_score': 1.0844535781414504, 'calinski_harabasz_score': 158.1261347116272, 'mean_centroid_distance': 0.9374925689639539, 'median_centroid_distance': 0.9404044374276577, 'std_centroid_distance': 0.3264442689648147, 'min_centroid_distance': 0.1120170974252568, 'max_centroid_distance': 2.1382164374411006}
  - {'split': 'test', 'rows': 4562, 'processed_features': 3, 'observed_clusters': 2, 'missing_cluster_count': 0, 'silhouette_score': 0.2766603888246397, 'davies_bouldin_score': 1.4379618098277054, 'calinski_harabasz_score': 1519.9283966186647, 'mean_centroid_distance': 1.0511764340834373, 'median_centroid_distance': 1.0206574071607393, 'std_centroid_distance': 0.3385309587297267, 'min_centroid_distance': 0.07782082571685853, 'max_centroid_distance': 2.0292441451805305}
  - {'split': 'full', 'rows': 6578, 'processed_features': 3, 'observed_clusters': 2, 'missing_cluster_count': 0, 'silhouette_score': 0.3563964619726144, 'davies_bouldin_score': 0.9121021433068595, 'calinski_harabasz_score': 2181.8821502410688, 'mean_centroid_distance': 1.144689418630916, 'median_centroid_distance': 1.1372266445332053, 'std_centroid_distance': 0.14247331128840324, 'min_centroid_distance': 0.4677015912452142, 'max_centroid_distance': 2.237717310864082}
- **metric_drift_from_train**:
  
  - {'split': 'train', 'metric': 'silhouette_score', 'train_value': 0.4098633814755025, 'split_value': 0.4098633814755025, 'absolute_drift': 0.0, 'relative_drift_percent': 0.0}
  - {'split': 'train', 'metric': 'davies_bouldin_score', 'train_value': 0.9732202542616495, 'split_value': 0.9732202542616495, 'absolute_drift': 0.0, 'relative_drift_percent': 0.0}
  - {'split': 'train', 'metric': 'calinski_harabasz_score', 'train_value': 1610.625230183468, 'split_value': 1610.625230183468, 'absolute_drift': 0.0, 'relative_drift_percent': 0.0}
  - {'split': 'train', 'metric': 'mean_centroid_distance', 'train_value': 0.9068831743827513, 'split_value': 0.9068831743827513, 'absolute_drift': 0.0, 'relative_drift_percent': 0.0}
  - {'split': 'train', 'metric': 'median_centroid_distance', 'train_value': 0.8887731709198876, 'split_value': 0.8887731709198876, 'absolute_drift': 0.0, 'relative_drift_percent': 0.0}
  - {'split': 'train', 'metric': 'std_centroid_distance', 'train_value': 0.3445436915726739, 'split_value': 0.3445436915726739, 'absolute_drift': 0.0, 'relative_drift_percent': 0.0}
  - {'split': 'validation', 'metric': 'silhouette_score', 'train_value': 0.4098633814755025, 'split_value': 0.3687845964820498, 'absolute_drift': -0.04107878499345269, 'relative_drift_percent': -10.022555527056268}
  - {'split': 'validation', 'metric': 'davies_bouldin_score', 'train_value': 0.9732202542616495, 'split_value': 1.0844535781414504, 'absolute_drift': 0.1112333238798009, 'relative_drift_percent': 11.42940905645146}
  - {'split': 'validation', 'metric': 'calinski_harabasz_score', 'train_value': 1610.625230183468, 'split_value': 158.1261347116272, 'absolute_drift': -1452.4990954718407, 'relative_drift_percent': -90.18231356691122}
  - {'split': 'validation', 'metric': 'mean_centroid_distance', 'train_value': 0.9068831743827513, 'split_value': 0.9374925689639539, 'absolute_drift': 0.030609394581202598, 'relative_drift_percent': 3.3752301780255394}
  - {'split': 'validation', 'metric': 'median_centroid_distance', 'train_value': 0.8887731709198876, 'split_value': 0.9404044374276577, 'absolute_drift': 0.05163126650777006, 'relative_drift_percent': 5.809273749153709}
  - {'split': 'validation', 'metric': 'std_centroid_distance', 'train_value': 0.3445436915726739, 'split_value': 0.3264442689648147, 'absolute_drift': -0.018099422607859184, 'relative_drift_percent': -5.253157451597545}
  - {'split': 'test', 'metric': 'silhouette_score', 'train_value': 0.4098633814755025, 'split_value': 0.2766603888246397, 'absolute_drift': -0.13320299265086277, 'relative_drift_percent': -32.49936409818653}
  - {'split': 'test', 'metric': 'davies_bouldin_score', 'train_value': 0.9732202542616495, 'split_value': 1.4379618098277054, 'absolute_drift': 0.4647415555660559, 'relative_drift_percent': 47.75296789508765}
  - {'split': 'test', 'metric': 'calinski_harabasz_score', 'train_value': 1610.625230183468, 'split_value': 1519.9283966186647, 'absolute_drift': -90.69683356480323, 'relative_drift_percent': -5.631156886476432}
  - {'split': 'test', 'metric': 'mean_centroid_distance', 'train_value': 0.9068831743827513, 'split_value': 1.0511764340834373, 'absolute_drift': 0.14429325970068596, 'relative_drift_percent': 15.910898313765252}
  - {'split': 'test', 'metric': 'median_centroid_distance', 'train_value': 0.8887731709198876, 'split_value': 1.0206574071607393, 'absolute_drift': 0.13188423624085166, 'relative_drift_percent': 14.838908346473866}
  - {'split': 'test', 'metric': 'std_centroid_distance', 'train_value': 0.3445436915726739, 'split_value': 0.3385309587297267, 'absolute_drift': -0.006012732842947177, 'relative_drift_percent': -1.745129279686412}
  - {'split': 'full', 'metric': 'silhouette_score', 'train_value': 0.4098633814755025, 'split_value': 0.3563964619726144, 'absolute_drift': -0.05346691950288812, 'relative_drift_percent': -13.045058895090348}
  - {'split': 'full', 'metric': 'davies_bouldin_score', 'train_value': 0.9732202542616495, 'split_value': 0.9121021433068595, 'absolute_drift': -0.06111811095479003, 'relative_drift_percent': -6.279987565729235}
  - {'split': 'full', 'metric': 'calinski_harabasz_score', 'train_value': 1610.625230183468, 'split_value': 2181.8821502410688, 'absolute_drift': 571.2569200576008, 'relative_drift_percent': 35.46802256366792}
  - {'split': 'full', 'metric': 'mean_centroid_distance', 'train_value': 0.9068831743827513, 'split_value': 1.144689418630916, 'absolute_drift': 0.23780624424816466, 'relative_drift_percent': 26.222368102707595}
  - {'split': 'full', 'metric': 'median_centroid_distance', 'train_value': 0.8887731709198876, 'split_value': 1.1372266445332053, 'absolute_drift': 0.2484534736133177, 'relative_drift_percent': 27.954654994385837}
  - {'split': 'full', 'metric': 'std_centroid_distance', 'train_value': 0.3445436915726739, 'split_value': 0.14247331128840324, 'absolute_drift': -0.20207038028427066, 'relative_drift_percent': -58.64869542725276}
- **distribution_drift_summary**:
  
  - {'split': 'full', 'max_abs_percent_drift_from_train': 29.3891, 'mean_abs_percent_drift_from_train': 29.3891, 'high_drift_cluster_count': 2, 'medium_drift_cluster_count': 0, 'missing_cluster_count': 0}
  - {'split': 'test', 'max_abs_percent_drift_from_train': 30.0095, 'mean_abs_percent_drift_from_train': 30.0095, 'high_drift_cluster_count': 2, 'medium_drift_cluster_count': 0, 'missing_cluster_count': 0}
  - {'split': 'train', 'max_abs_percent_drift_from_train': 0.0, 'mean_abs_percent_drift_from_train': 0.0, 'high_drift_cluster_count': 0, 'medium_drift_cluster_count': 0, 'missing_cluster_count': 0}
  - {'split': 'validation', 'max_abs_percent_drift_from_train': 4.5759, 'mean_abs_percent_drift_from_train': 4.5759, 'high_drift_cluster_count': 0, 'medium_drift_cluster_count': 0, 'missing_cluster_count': 0}
- **phase14_warning**: `Phase 20 stability status: Needs Review. Review phase14_stability_decision_df.`
- **csv_logs_saved**:
  
  - phase14_internal_metrics_by_split.csv
  - phase14_metric_drift_from_train.csv
  - phase14_cluster_distribution_by_split.csv
  - phase14_cluster_distribution_pivot.csv
  - phase14_distribution_drift_from_train.csv
  - phase14_distribution_drift_summary.csv
  - phase14_stability_decision.csv
  - phase14_stability_summary.csv
  - phase14_quality_checks.csv
- **plots_saved**:
  
  - phase14_stability_internal_metrics_by_split.png
  - phase14_metric_drift_from_train.png
  - phase14_distribution_drift_from_train.png

---

## 5. Conclusion (Kết luận)

Stability status: Needs Review (Unstable / High drift signal). High severity issues: 2, total warnings: 4. Phase 20 đánh dấu accept with caution - cần review chi tiết.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Stability level: Unstable / High drift signal
- Internal metrics (silhouette, inertia) dùng để so sánh 3 splits — chỉ số càng gần train càng stable.
- Distribution drift: cluster % mỗi cluster trên val/test so với train — lệch < 5% là OK.
- PHASE_14_WARNING được set nếu có cluster có drift > 30.01%.

---

**File log tương ứng JSON**: `phase_20_log.json`
