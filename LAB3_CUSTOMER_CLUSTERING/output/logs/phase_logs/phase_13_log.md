# phase_13 — Nhật ký thực nghiệm

**Mã phase**: `phase_13`
**Thời điểm ghi log**: `2026-07-10T02:40:34.791627`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: Kết hợp 6 yếu tố (silhouette 25%, Davies-Bouldin 20%, Calinski-Harabasz 15%, balance 15%, elbow signal 10%, business_interpretability 10%, cluster_size_score 5%) sẽ chọn được FINAL_K có cluster hợp lý cho marketing. Empty cluster hoặc cluster < 1% tổng sẽ bị penalty/loại. Các K có smallest_cluster_percent ≥ 3% sẽ được đánh dấu 'Candidate'.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **selection_score_formula**: `0.25*silhouette + 0.20*(1-DB_norm) + 0.15*CH_norm + 0.15*balance + 0.10*elbow_signal + 0.10*business_interp + 0.05*cluster_size`
- **min_cluster_size_percent_filter**: `3.0`
- **empty_cluster_penalty**: `multiplier 1 → 0`
- **final_k_manual_override**: `None`
- **candidate_pool_filter**: `selection_status == 'Candidate'`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **phase9_input**: `phase9_k_search_results_df (Phase 12 output)`
- **k_candidate_count**: `11`

---

## 4. Result (Kết quả)

- **final_k_selected**: `2`
- **top_candidates**:
  
  - {'k': 2, 'final_selection_score': 0.864334}
  - {'k': 5, 'final_selection_score': 0.644915}
  - {'k': 4, 'final_selection_score': 0.56544}
- **score_for_selected_k**: `0.864334`
- **selected_cluster_count**: `2`
- **smallest_cluster_percent**: `43.8616`
- **largest_cluster_percent**: `56.1384`
- **csv_logs_saved**:
  
  - phase10_k_selection_score.csv
  - phase10_final_k_decision.csv
  - phase10_selected_k_cluster_distribution.csv
  - phase10_selection_reasoning.csv
- **plots_saved**:
  
  - phase10_final_k_selection_metrics.png
  - phase10_k_candidate_score_components.png
  - phase10_normalization_score_lines.png
  - phase10_selected_k_pca_projection.png

---

## 5. Conclusion (Kết luận)

FINAL_K = 2 được chọn dựa trên combined selection score. Cluster nhỏ nhất = 43.86%, lớn nhất = 56.14%. Số cluster = FINAL_K, phân bố khá cân đối.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- FINAL_K = 2 được export vào biến toàn cục `FINAL_K` để Phase 26, 12, 13 dùng.
- Top 3 candidates by selection score: [2, 5, 4].
- Phase 13 đánh dấu 'Candidate' cho K có smallest_cluster_percent ≥ 3% và không có empty cluster.
- Số candidates bị penalty = 0 nếu empty_cluster_count > 0 (an toàn tránh cluster rỗng).

---

**File log tương ứng JSON**: `phase_13_log.json`
