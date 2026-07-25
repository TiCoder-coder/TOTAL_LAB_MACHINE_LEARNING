# phase_11 — Nhật ký thực nghiệm

**Mã phase**: `phase_11`
**Thời điểm ghi log**: `2026-07-10T02:40:09.321291`

---

## 1. Hypothesis (Giả thuyết)

Reference_KMeans_K8 (k-means++, n_init=50) sẽ vượt trội so với 3 baselines: Random_Assignment, Single_Cluster (K=1), KMeans_random_init_nInit1. Nếu không vượt, kết quả clustering không có ý nghĩa. Nếu FINAL_K chưa tồn tại ở thời điểm chạy Phase 11, đây là reference comparison trước K search.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **baselines**:
  
  - Random_Assignment: pure random labels
  - Single_Cluster_K1: all samples in 1 cluster
  - KMeans_RandomInit_nInit1: high-variance K-Means
  - Reference_KMeans_K8: Pre-final reference model
- **metrics_used**:
  
  - silhouette
  - davies_bouldin
  - calinski_harabasz
  - inertia
- **comparison_k**: `8`
- **comparison_k_source**: `Phase 9 default KMeans baseline`
- **random_seed**: `42`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **X_train_shape**:
  
  - 1792
  - 3
- **n_train_samples**: `1792`
- **n_features**: `3`

---

## 4. Result (Kết quả)

- **metrics_table**:
  
  - {'baseline': 'Random_Assignment', 'n_clusters': 8, 'silhouette': -0.0391, 'davies_bouldin': 49.8935, 'calinski_harabasz': 1.0899, 'inertia': 607.89}
  - {'baseline': 'Single_Cluster_K1', 'n_clusters': 1, 'silhouette': nan, 'davies_bouldin': nan, 'calinski_harabasz': nan, 'inertia': nan}
  - {'baseline': 'KMeans_RandomInit_nInit1', 'n_clusters': 8, 'silhouette': 0.2757, 'davies_bouldin': 1.0944, 'calinski_harabasz': 1049.965, 'inertia': 607.89}
  - {'baseline': 'Reference_KMeans_K8', 'n_clusters': 8, 'silhouette': 0.3097, 'davies_bouldin': 1.0475, 'calinski_harabasz': 1088.6012, 'inertia': 607.89}
- **reference_model_name**: `Reference_KMeans_K8`
- **reference_silhouette**: `0.3097`
- **reference_davies_bouldin**: `1.0475`
- **random_silhouette**: `-0.0391`
- **high_variance_silhouette**: `0.2757`
- **single_cluster_silhouette**: `None`
- **plot_saved**: `phase8_5_baseline_comparison.png`

---

## 5. Conclusion (Kết luận)

Reference_KMeans_K8 silhouette = 0.310 (Random = -0.039, High-variance = 0.276). Reference_KMeans_K8 vượt baselines → clustering học được cấu trúc tốt hơn baseline ngẫu nhiên.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Baseline thinking giúp xác nhận model không phải may mắn.
- Random_Assignment silhouette ~0.0 (theoretical); nếu FINAL < 0.05 → gần như random.
- KMeans random init n_init=1 thể hiện variance cao → k-means++ + n_init=50 giúp ổn định.

---

**File log tương ứng JSON**: `phase_11_log.json`
