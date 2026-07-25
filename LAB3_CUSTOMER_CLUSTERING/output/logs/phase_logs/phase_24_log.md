# phase_24 — Nhật ký thực nghiệm

**Mã phase**: `phase_24`
**Thời điểm ghi log**: `2026-07-10T02:41:21.713553`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: the final project scope uses K-Means as the only operational clustering model. Phase 24 therefore confirms the selected K-Means model, its split metrics, readiness score, and downstream persona/recommendation readiness.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **decision_mode**: `K-Means only finalization`
- **final_model**: `K-Means`
- **final_k**: `2`
- **external_models**: `[]`
- **decision_criteria**:
  
  - Native prediction support
  - Selected FINAL_K consistency
  - Validation and test metric availability
  - Test silhouette signal
  - Test Davies-Bouldin signal
  - Cluster balance
  - Business interpretability

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **input_matrix**: `X_train_processed`
- **train_shape**:
  
  - 1792
  - 3
- **final_k**: `2`
- **validation_metric_source**: `Phase 18`
- **test_metric_source**: `Phase 23`
- **metric_rows_plotted**:
  
  - validation
  - augmented_test

---

## 4. Result (Kết quả)

- **selected_final_model_name**: `K-Means`
- **decision_score**: `0.9707418397626112`
- **model_summary**:
  
  - {'model_name': 'K-Means', 'model_role': 'Final operational segmentation model', 'algorithm_type': 'Centroid-based clustering', 'fit_scope': 'Train only', 'prediction_support': 'Native predict for validation, test, full, and future customers', 'observed_clusters': 2, 'target_cluster_count': 2, 'validation_silhouette_score': 0.3687845964820498, 'test_silhouette_score': 0.2766603888246397, 'validation_davies_bouldin_score': 1.0844535781414504, 'test_davies_bouldin_score': 1.4379618098277054, 'validation_calinski_harabasz_score': 158.1261347116272, 'test_calinski_harabasz_score': 1519.9283966186647, 'test_dunn_index': 0.004010314482214139, 'test_inertia_wcss': 5563.701631705408, 'test_wcss_per_sample': 1.219575105590839, 'test_negative_silhouette_percent': 12.319158263919332, 'test_balance_ratio': 0.3537091988130564, 'test_cluster_size_cv': 0.4774221832529592, 'test_smallest_cluster_percent': 26.1289, 'test_largest_cluster_percent': 73.8711, 'business_interpretability': 'High', 'profiling_readiness': 'High', 'production_readiness': 'High', 'main_limitation': 'Spherical-cluster assumption and sensitivity to feature scaling.'}
- **final_decision**:
  
  - {'decision_item': 'Selected final model', 'value': 'K-Means', 'reason': 'The project now uses K-Means as the only operational clustering model.'}
  - {'decision_item': 'External model comparison', 'value': 'Not used', 'reason': 'External clustering model evaluation was removed per project scope.'}
  - {'decision_item': 'FINAL_K', 'value': 2, 'reason': 'Carried from the K search and final K selection phases.'}
  - {'decision_item': 'Test silhouette', 'value': 0.27666, 'reason': 'Primary holdout metric from the final K-Means model.'}
  - {'decision_item': 'Test Davies-Bouldin', 'value': 1.437962, 'reason': 'Lower is better; evaluated on the final augmented test set.'}
  - {'decision_item': 'Decision score', 'value': 0.970742, 'reason': 'K-Means-only readiness score from metric availability, test signal, balance, and interpretability.'}
- **csv_logs_saved**:
  
  - phase17_kmeans_final_model_summary.csv
  - phase17_kmeans_decision_matrix.csv
  - phase17_kmeans_decision_score.csv
  - phase17_kmeans_final_decision.csv
  - phase17_kmeans_quality_checks.csv
  - phase17_kmeans_run_summary.json
- **plots_saved**:
  
  - phase17_kmeans_final_split_metrics.png
  - phase17_kmeans_final_decision_score.png

---

## 5. Conclusion (Kết luận)

K-Means is confirmed as the final operational clustering model with FINAL_K=2. Validation silhouette=0.3688, test silhouette=0.2767, test Davies-Bouldin=1.4380, decision_score=0.9707.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- This phase no longer runs or compares any external clustering model.
- Phase 18 validates the model on validation; Phase 23 evaluates the augmented test set.
- K-Means remains the operational model because it has stable predict support and complete downstream personas/recommendations.
- Use test metrics together with persona interpretability when presenting final clustering quality.

---

**File log tương ứng JSON**: `phase_24_log.json`
