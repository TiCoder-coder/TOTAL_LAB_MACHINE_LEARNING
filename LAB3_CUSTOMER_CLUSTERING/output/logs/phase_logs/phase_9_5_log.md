# phase_9_5 — Nhật ký thực nghiệm

**Mã phase**: `phase_9_5`
**Thời điểm ghi log**: `2026-07-02T09:25:28.556792`

---

## 1. Hypothesis (Giả thuyết)

K đã chọn ở Phase 10 (FINAL_K) sẽ cân bằng giữa bias (silhouette) và variance (cluster size imbalance). Bias proxy: silhouette gap < 0.05. Variance proxy: cluster size CV < 0.5, không có cluster nào < 5% tổng samples.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **FINAL_K**: `2`
- **k_range**:
  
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
- **bias_proxy**: `silhouette_gap = max(silhouette) - silhouette(FINAL_K)`
- **variance_proxy**: `cluster_size_cv = std(counts) / mean(counts)`
- **tiny_cluster_threshold**: `5% of total samples`
- **huge_cluster_threshold**: `50% of total samples`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **X_train_shape**:
  
  - 1792
  - 4
- **n_train_samples**: `1792`

---

## 4. Result (Kết quả)

- **diagnostics_table**:
  
  - {'k': 2, 'silhouette': 0.2705, 'n_tiny_clusters': 0, 'n_huge_clusters': 1, 'cluster_size_min': 808, 'cluster_size_max': 984, 'cluster_size_std': 88.0, 'cluster_size_cv': 0.0982, 'is_final_k': True}
  - {'k': 3, 'silhouette': 0.2322, 'n_tiny_clusters': 0, 'n_huge_clusters': 0, 'cluster_size_min': 578, 'cluster_size_max': 634, 'cluster_size_std': 25.94, 'cluster_size_cv': 0.0434, 'is_final_k': False}
  - {'k': 4, 'silhouette': 0.2331, 'n_tiny_clusters': 0, 'n_huge_clusters': 0, 'cluster_size_min': 375, 'cluster_size_max': 498, 'cluster_size_std': 45.15, 'cluster_size_cv': 0.1008, 'is_final_k': False}
  - {'k': 5, 'silhouette': 0.2358, 'n_tiny_clusters': 0, 'n_huge_clusters': 0, 'cluster_size_min': 265, 'cluster_size_max': 429, 'cluster_size_std': 64.86, 'cluster_size_cv': 0.181, 'is_final_k': False}
  - {'k': 6, 'silhouette': 0.2364, 'n_tiny_clusters': 0, 'n_huge_clusters': 0, 'cluster_size_min': 243, 'cluster_size_max': 392, 'cluster_size_std': 56.01, 'cluster_size_cv': 0.1875, 'is_final_k': False}
  - {'k': 7, 'silhouette': 0.2321, 'n_tiny_clusters': 0, 'n_huge_clusters': 0, 'cluster_size_min': 197, 'cluster_size_max': 382, 'cluster_size_std': 60.73, 'cluster_size_cv': 0.2372, 'is_final_k': False}
  - {'k': 8, 'silhouette': 0.235, 'n_tiny_clusters': 1, 'n_huge_clusters': 0, 'cluster_size_min': 8, 'cluster_size_max': 373, 'cluster_size_std': 98.09, 'cluster_size_cv': 0.4379, 'is_final_k': False}
  - {'k': 9, 'silhouette': 0.2236, 'n_tiny_clusters': 1, 'n_huge_clusters': 0, 'cluster_size_min': 8, 'cluster_size_max': 359, 'cluster_size_std': 94.59, 'cluster_size_cv': 0.4751, 'is_final_k': False}
  - {'k': 10, 'silhouette': 0.2275, 'n_tiny_clusters': 1, 'n_huge_clusters': 0, 'cluster_size_min': 8, 'cluster_size_max': 349, 'cluster_size_std': 82.17, 'cluster_size_cv': 0.4586, 'is_final_k': False}
  - {'k': 11, 'silhouette': 0.2119, 'n_tiny_clusters': 1, 'n_huge_clusters': 0, 'cluster_size_min': 8, 'cluster_size_max': 241, 'cluster_size_std': 59.22, 'cluster_size_cv': 0.3635, 'is_final_k': False}
  - {'k': 12, 'silhouette': 0.2201, 'n_tiny_clusters': 1, 'n_huge_clusters': 0, 'cluster_size_min': 8, 'cluster_size_max': 224, 'cluster_size_std': 54.42, 'cluster_size_cv': 0.3644, 'is_final_k': False}
- **final_silhouette**: `0.2705`
- **silhouette_max**: `0.2705`
- **silhouette_gap**: `0.0`
- **final_cluster_size_cv**: `0.0982`
- **final_n_tiny_clusters**: `0`
- **final_n_huge_clusters**: `1`
- **verdict**: `BALANCED — K tối ưu, không có dấu hiệu bias hay variance cao.`
- **plot_saved**: `phase9_5_bias_variance_diagnostics.png`

---

## 5. Conclusion (Kết luận)

K=2 có silhouette=0.2705 (gap=0.0000), cluster size CV=0.0982, tiny=0, huge=1. Verdict: BALANCED — K tối ưu, không có dấu hiệu bias hay variance cao.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Silhouette gap 0.0000 < 0.05 → FINAL_K capture đủ cluster structure.
- Cluster size CV 0.0982 < 0.5 → cluster sizes balanced.
- Không có cluster nào < 5% tổng samples (n_tiny=0) → không có over-segment.

---

**File log tương ứng JSON**: `phase_9_5_log.json`
