# phase_12 — Nhật ký thực nghiệm

**Mã phase**: `phase_12`
**Thời điểm ghi log**: `2026-07-10T02:40:19.740243`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: Với K ∈ [2..12], K-Means (k-means++, n_init=50, lloyd) sẽ cho inertia giảm đều đặn (elbow curve). Có 1+ giá trị K mà inertia_drop_percent giảm mạnh (elbow). Silhouette peak sẽ nằm trong [2..12]. Không có empty cluster nào (vì n_init=10 dùng k-means++).

---

## 2. Configuration (Thiết lập thực nghiệm)

- **k_search_range**: `2 to 12`
- **kmeans_init**: `k-means++`
- **kmeans_n_init**: `50`
- **kmeans_max_iter**: `500`
- **kmeans_algorithm**: `lloyd`
- **random_seed**: `42`
- **fit_scope**: `Train only (Phase 12 không động đến val/test)`
- **metrics_computed**:
  
  - inertia (within-cluster sum of squared distances)
  - silhouette_score
  - davies_bouldin_score
  - calinski_harabasz_score
  - n_iter
  - balance_ratio = min_cluster_size / max_cluster_size

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **input_matrix**: `X_train_processed (Phase 8 output)`
- **input_shape**:
  
  - 1792
  - 3
- **k_values_tested**:
  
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

---

## 4. Result (Kết quả)

- **best_silhouette_k**: `2`
- **best_davies_bouldin_k**: `4`
- **best_calinski_harabasz_k**: `2`
- **best_combined_rank_k**: `2`
- **best_silhouette_score**: `0.4098633814755025`
- **best_combined_rank_score**: `5.0`
- **no_empty_clusters**: `True`
- **csv_logs_saved**:
  
  - phase9_kmeans_k_search_results.csv
  - phase9_cluster_distribution_by_k.csv
  - phase9_k_search_config.csv
- **plots_saved**:
  
  - phase9_kmeans_k_search_metrics.png
  - phase9_kmeans_runtime_iterations.png
  - phase9_cluster_size_percent_across_k.png
  - phase9_all_k_pca_projection_grid.png

---

## 5. Conclusion (Kết luận)

K-Means search đã chạy 11 giá trị K (2–12). K tốt nhất theo silhouette = 2, theo Davies-Bouldin = 4, theo Calinski-Harabasz = 2, theo combined rank = 2. Tất cả K đều converge, không empty cluster. Phase 13 sẽ dùng combined rank + business rule để chọn FINAL_K.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- K = 2 cho silhouette cao nhất, K = 4 cho Davies-Bouldin thấp nhất (càng thấp càng tốt).
- Số iteration (n_iter) nhỏ (<30) cho thấy K-Means converge nhanh trên processed matrix.
- Balance ratio (min/max cluster) là chỉ báo cluster imbalance — không nên chọn K có ratio < 0.1.
- Inertia giảm theo K nhưng giảm mạnh nhất giữa K=2 và K=3 tới K+2 — elbow ở khu vực đầu.

---

**File log tương ứng JSON**: `phase_12_log.json`
