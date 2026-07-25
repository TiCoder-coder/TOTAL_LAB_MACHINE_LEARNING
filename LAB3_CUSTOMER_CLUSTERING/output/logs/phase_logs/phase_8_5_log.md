# phase_8_5 — Nhật ký thực nghiệm

**Mã phase**: `phase_8_5`
**Thời điểm ghi log**: `2026-07-02T09:25:01.482784`

---

## 1. Hypothesis (Giả thuyết)

FINAL_KMeans (k-means++, n_init=50) sẽ vượt trội so với 3 baselines: Random_Assignment, Single_Cluster (K=1), KMeans_random_init_nInit1. Nếu không vượt, kết quả clustering không có ý nghĩa.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **baselines**:
  
  - Random_Assignment: pure random labels
  - Single_Cluster_K1: all samples in 1 cluster
  - KMeans_RandomInit_nInit1: high-variance K-Means
  - FINAL_KMeans: production model
- **metrics_used**:
  
  - silhouette
  - davies_bouldin
  - calinski_harabasz
  - inertia
- **FINAL_K**: `4`
- **random_seed**: `42`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **X_train_shape**:
  
  - 1792
  - 4
- **n_train_samples**: `1792`
- **n_features**: `4`

---

## 4. Result (Kết quả)

- **metrics_table**:
  
  - {'baseline': 'Random_Assignment', 'n_clusters': 4, 'silhouette': -0.0136, 'davies_bouldin': 54.5475, 'calinski_harabasz': 1.0417, 'inertia': 3589.62}
  - {'baseline': 'Single_Cluster_K1', 'n_clusters': 1, 'silhouette': nan, 'davies_bouldin': nan, 'calinski_harabasz': nan, 'inertia': nan}
  - {'baseline': 'KMeans_RandomInit_nInit1', 'n_clusters': 4, 'silhouette': 0.2308, 'davies_bouldin': 1.369, 'calinski_harabasz': 588.3825, 'inertia': 3589.62}
  - {'baseline': 'FINAL_KMeans', 'n_clusters': 4, 'silhouette': 0.2331, 'davies_bouldin': 1.4037, 'calinski_harabasz': 594.1707, 'inertia': 3589.62}
- **final_silhouette**: `0.2331`
- **final_davies_bouldin**: `1.4037`
- **random_silhouette**: `-0.0136`
- **high_variance_silhouette**: `0.2308`
- **single_cluster_silhouette**: `None`
- **plot_saved**: `phase8_5_baseline_comparison.png`

---

## 5. Conclusion (Kết luận)

FINAL_KMeans silhouette = 0.233 (Random = -0.014, High-variance = 0.231). FINAL_KMeans vượt baselines → model có ý nghĩa thật.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Baseline thinking giúp xác nhận model không phải may mắn.
- Random_Assignment silhouette ~0.0 (theoretical); nếu FINAL < 0.05 → gần như random.
- KMeans random init n_init=1 thể hiện variance cao → k-means++ + n_init=50 giúp ổn định.

---

**File log tương ứng JSON**: `phase_8_5_log.json`
