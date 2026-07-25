# phase_9_7 — Nhật ký thực nghiệm

**Mã phase**: `phase_9_7`
**Thời điểm ghi log**: `2026-07-02T09:26:44.716089`

---

## 1. Hypothesis (Giả thuyết)

FINAL_K=2 cho silhouette ổn định (CI hẹp) và khác biệt có ý nghĩa thống kê so với K±1. Nếu CI rộng hoặc permutation test p > 0.05, cần xem xét.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **n_bootstrap**: `1000`
- **n_permutation**: `500`
- **alpha**: `0.05`
- **FINAL_K**: `2`
- **candidate_ks_tested**:
  
  - 3

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **X_train_shape**:
  
  - 1792
  - 4
- **n_train_samples**: `1792`

---

## 4. Result (Kết quả)

- **bootstrap**:
  - **silhouette_mean**: `0.2714`
- **silhouette_std**: `0.0058`
- **ci_95_low**: `0.26`
- **ci_95_high**: `0.2828`
- **n_valid_resamples**: `1000`
- **permutation_tests**:
  
  - {'comparison': 'K=2 vs K=3', 'obs_silhouette_diff': 0.0383, 'p_value': 0.0, 'alpha': 0.05, 'verdict': 'SIGNIFICANT'}
- **plot_saved**: `phase9_7_statistical_significance.png`

---

## 5. Conclusion (Kết luận)

Silhouette 95% CI: [0.2600, 0.2828]. Permutation tests: 1 comparisons run.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Bootstrap CI width = 0.0228 → ước lượng ổn định.
- Permutation test: FINAL_K vs K±1 cho thấy khác biệt CÓ ý nghĩa thống kê.

---

**File log tương ứng JSON**: `phase_9_7_log.json`
