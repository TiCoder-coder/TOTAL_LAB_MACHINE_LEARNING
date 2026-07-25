# phase_14 — Nhật ký thực nghiệm

**Mã phase**: `phase_14`
**Thời điểm ghi log**: `2026-07-10T02:40:36.369450`

---

## 1. Hypothesis (Giả thuyết)

FINAL_K được chọn ở Phase 13 cần cân bằng giữa bias và variance. Bias proxy được đo bằng silhouette gap so với K tốt nhất. Variance proxy được đo bằng cluster size CV, số cụm quá nhỏ và số cụm quá lớn.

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
- **bias_proxy**: `silhouette_gap = max(silhouette across K) - silhouette(FINAL_K)`
- **variance_proxy**: `cluster_size_cv = std(cluster sizes) / mean(cluster sizes)`
- **tiny_cluster_threshold**: `5% of training samples`
- **huge_cluster_threshold**: `50% of training samples`
- **silhouette_gap_warning_threshold**: `0.05`
- **cluster_size_cv_warning_threshold**: `0.5`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **X_train_shape**:
  
  - 1792
  - 3
- **n_train_samples**: `1792`
- **searched_k_values**:
  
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

- **diagnostics_table**:
  
  - {'k': 2, 'silhouette': 0.4099, 'observed_clusters': 2, 'n_tiny_clusters': 0, 'n_huge_clusters': 1, 'cluster_size_min': 786, 'cluster_size_max': 1006, 'cluster_size_std': 110.0, 'cluster_size_cv': 0.1228, 'smallest_cluster_percent': 43.8616, 'largest_cluster_percent': 56.1384, 'is_final_k': True, 'bias_signal': 'Good separation', 'variance_signal': 'Controlled variance risk'}
  - {'k': 3, 'silhouette': 0.3294, 'observed_clusters': 3, 'n_tiny_clusters': 0, 'n_huge_clusters': 0, 'cluster_size_min': 472, 'cluster_size_max': 712, 'cluster_size_std': 98.2695, 'cluster_size_cv': 0.1645, 'smallest_cluster_percent': 26.3393, 'largest_cluster_percent': 39.7321, 'is_final_k': False, 'bias_signal': 'Moderate separation', 'variance_signal': 'Controlled variance risk'}
  - {'k': 4, 'silhouette': 0.3423, 'observed_clusters': 4, 'n_tiny_clusters': 0, 'n_huge_clusters': 0, 'cluster_size_min': 298, 'cluster_size_max': 674, 'cluster_size_std': 140.3353, 'cluster_size_cv': 0.3132, 'smallest_cluster_percent': 16.6295, 'largest_cluster_percent': 37.6116, 'is_final_k': False, 'bias_signal': 'Moderate separation', 'variance_signal': 'Controlled variance risk'}
  - {'k': 5, 'silhouette': 0.3318, 'observed_clusters': 5, 'n_tiny_clusters': 0, 'n_huge_clusters': 0, 'cluster_size_min': 270, 'cluster_size_max': 448, 'cluster_size_std': 75.8119, 'cluster_size_cv': 0.2115, 'smallest_cluster_percent': 15.067, 'largest_cluster_percent': 25.0, 'is_final_k': False, 'bias_signal': 'Moderate separation', 'variance_signal': 'Controlled variance risk'}
  - {'k': 6, 'silhouette': 0.3111, 'observed_clusters': 6, 'n_tiny_clusters': 0, 'n_huge_clusters': 0, 'cluster_size_min': 238, 'cluster_size_max': 377, 'cluster_size_std': 45.0765, 'cluster_size_cv': 0.1509, 'smallest_cluster_percent': 13.2812, 'largest_cluster_percent': 21.0379, 'is_final_k': False, 'bias_signal': 'Moderate separation', 'variance_signal': 'Controlled variance risk'}
  - {'k': 7, 'silhouette': 0.3083, 'observed_clusters': 7, 'n_tiny_clusters': 0, 'n_huge_clusters': 0, 'cluster_size_min': 179, 'cluster_size_max': 343, 'cluster_size_std': 57.4755, 'cluster_size_cv': 0.2245, 'smallest_cluster_percent': 9.9888, 'largest_cluster_percent': 19.1406, 'is_final_k': False, 'bias_signal': 'Moderate separation', 'variance_signal': 'Controlled variance risk'}
  - {'k': 8, 'silhouette': 0.3097, 'observed_clusters': 8, 'n_tiny_clusters': 0, 'n_huge_clusters': 0, 'cluster_size_min': 167, 'cluster_size_max': 299, 'cluster_size_std': 41.3401, 'cluster_size_cv': 0.1846, 'smallest_cluster_percent': 9.3192, 'largest_cluster_percent': 16.6853, 'is_final_k': False, 'bias_signal': 'Moderate separation', 'variance_signal': 'Controlled variance risk'}
  - {'k': 9, 'silhouette': 0.2996, 'observed_clusters': 9, 'n_tiny_clusters': 0, 'n_huge_clusters': 0, 'cluster_size_min': 109, 'cluster_size_max': 289, 'cluster_size_std': 54.4354, 'cluster_size_cv': 0.2734, 'smallest_cluster_percent': 6.0826, 'largest_cluster_percent': 16.1272, 'is_final_k': False, 'bias_signal': 'Moderate separation', 'variance_signal': 'Controlled variance risk'}
  - {'k': 10, 'silhouette': 0.2857, 'observed_clusters': 10, 'n_tiny_clusters': 0, 'n_huge_clusters': 0, 'cluster_size_min': 107, 'cluster_size_max': 271, 'cluster_size_std': 58.6955, 'cluster_size_cv': 0.3275, 'smallest_cluster_percent': 5.971, 'largest_cluster_percent': 15.1228, 'is_final_k': False, 'bias_signal': 'Moderate separation', 'variance_signal': 'Controlled variance risk'}
  - {'k': 11, 'silhouette': 0.2667, 'observed_clusters': 11, 'n_tiny_clusters': 0, 'n_huge_clusters': 0, 'cluster_size_min': 102, 'cluster_size_max': 261, 'cluster_size_std': 44.1268, 'cluster_size_cv': 0.2709, 'smallest_cluster_percent': 5.692, 'largest_cluster_percent': 14.5647, 'is_final_k': False, 'bias_signal': 'Moderate separation', 'variance_signal': 'Controlled variance risk'}
  - {'k': 12, 'silhouette': 0.2668, 'observed_clusters': 12, 'n_tiny_clusters': 1, 'n_huge_clusters': 0, 'cluster_size_min': 88, 'cluster_size_max': 227, 'cluster_size_std': 37.9656, 'cluster_size_cv': 0.2542, 'smallest_cluster_percent': 4.9107, 'largest_cluster_percent': 12.6674, 'is_final_k': False, 'bias_signal': 'Moderate separation', 'variance_signal': 'High variance risk'}
- **final_k**: `2`
- **final_silhouette**: `0.4099`
- **maximum_silhouette**: `0.4099`
- **silhouette_gap**: `0.0`
- **final_cluster_size_cv**: `0.1228`
- **final_n_tiny_clusters**: `0`
- **final_n_huge_clusters**: `1`
- **verdict**: `HIGH VARIANCE RISK — FINAL_K có chất lượng tách cụm ổn nhưng kích thước cụm mất cân đối.`
- **plot_saved**: `phase16_bias_variance_diagnostics.png`

---

## 5. Conclusion (Kết luận)

FINAL_K=2 có silhouette=0.4099, silhouette_gap=0.0000, cluster_size_cv=0.1228, tiny_clusters=0, huge_clusters=1. Verdict: HIGH VARIANCE RISK — FINAL_K có chất lượng tách cụm ổn nhưng kích thước cụm mất cân đối.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Silhouette gap = 0.0000; gap nhỏ cho thấy FINAL_K không thua nhiều so với K tốt nhất về separation.
- Cluster size CV = 0.1228; CV thấp cho thấy phân phối kích thước cụm tương đối ổn định.
- Tiny clusters = 0, huge clusters = 1; hai chỉ số này giúp phát hiện over-segmentation hoặc cụm quá áp đảo.

---

**File log tương ứng JSON**: `phase_14_log.json`
