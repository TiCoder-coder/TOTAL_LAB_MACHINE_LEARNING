# phase_17 — Nhật ký thực nghiệm

**Mã phase**: `phase_17`
**Thời điểm ghi log**: `2026-07-10T02:41:07.679827`

---

## 1. Hypothesis (Giả thuyết)

At FINAL_K=2, K-Means should provide a balanced segmentation. K smaller than FINAL_K may merge different customer behaviors, while K larger than FINAL_K may fragment customer segments into small clusters.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **phase14_input**: `phase9_k_search_results_df + kmeans_search_labels + phase9_cluster_distribution_df`
- **phase15_input**: `FINAL_K + phase10_selection_score_df`
- **fragmentation_rule**: `Cluster size < 5% of training samples is treated as small/fragmented`
- **visualized_k_values**:
  
  - 2
  - 3
  - 4
  - 5
  - 12
- **decision_factors**:
  
  - inertia
  - silhouette_score
  - davies_bouldin_score
  - balance_ratio
  - cluster size distribution
  - fragmentation risk
  - PCA projection

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **input_k_range**:
  
  - 2
  - 3
  - 4
  - 5
  - 6
  - 7
  - 8
  - 9
  - 10
  - 11
  - 12
- **selected_final_k**: `2`
- **input_matrix**: `X_train_processed`
- **pca_matrix**: `X_train_pca`

---

## 4. Result (Kết quả)

- **selected_final_k_distribution**:
  
  - {'cluster': 0, 'customers': 1006, 'percent': 56.1384}
  - {'cluster': 1, 'customers': 786, 'percent': 43.8616}
- **k_evolution_decision**:
  
  - {'decision_item': 'Selected FINAL_K', 'value': 2, 'explanation': 'Final K selected from Phase 13.'}
  - {'decision_item': 'K values visualized in PCA', 'value': '2, 3, 4, 5, 12', 'explanation': 'Includes low-K baseline, selected K, high-K comparison, and top candidate K values.'}
  - {'decision_item': 'Main visualization purpose', 'value': 'K-evolution comparison', 'explanation': 'Shows how customer segments become more granular as K increases.'}
  - {'decision_item': 'Final K interpretation', 'value': 'Balanced segmentation', 'explanation': 'Selected K is treated as the best compromise between separation, balance, and business usability.'}
  - {'decision_item': 'Next phase', 'value': 'Train final K-Means model', 'explanation': 'Phase 18 will build the final model using FINAL_K.'}
- **fragmentation_risk_for_final_k**: `0`
- **csv_logs_saved**:
  
  - phase19_k_evolution_metrics.csv
  - phase19_k_evolution_distribution_summary.csv
  - phase19_fragmentation_risk.csv
  - phase19_projection_summary.csv
  - phase19_evolution_decision_summary.csv
- **plots_saved**:
  
  - phase19_k_evolution_core_metrics.png
  - phase19_k_evolution_cluster_balance.png
  - phase19_cluster_percent_evolution_across_k.png
  - phase19_k_evolution_pca_projection_panels.png
  - phase19_selected_final_k_distribution.png

---

## 5. Conclusion (Kết luận)

K-Evolution visualization supports FINAL_K=2 as a balanced choice. At FINAL_K, there are 0 clusters under 5% of training samples.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- At K=2, small clusters under 5% = 0.
- Lower K values are useful as baseline but may merge distinct customer behaviors.
- Higher K values create more granular clusters but may increase fragmentation risk.
- K evolution should be interpreted together with Phase 13 selection score, Phase 14 bias-variance, Phase 15 stability, and Phase 16 statistical evidence.

---

**File log tương ứng JSON**: `phase_17_log.json`
