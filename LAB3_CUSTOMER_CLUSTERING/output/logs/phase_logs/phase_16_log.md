# phase_16 — Nhật ký thực nghiệm

**Mã phase**: `phase_16`
**Thời điểm ghi log**: `2026-07-10T02:41:04.538909`

---

## 1. Hypothesis (Giả thuyết)

FINAL_K=2 cần có silhouette ổn định qua bootstrap và nên có bằng chứng thống kê khi so sánh với K lân cận. Nếu CI quá rộng hoặc p-value lớn, lựa chọn K cần được xem xét cùng stability và business interpretability.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **FINAL_K**: `2`
- **n_bootstrap**: `1000`
- **bootstrap_sample_size**: `1200`
- **n_permutation**: `500`
- **alpha**: `0.05`
- **candidate_ks_tested**:
  
  - 3
- **permutation_test_type**: `paired sign-flip test on per-sample silhouette differences`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **X_train_shape**:
  
  - 1792
  - 3
- **n_train_samples**: `1792`
- **valid_bootstrap_samples**: `1000`

---

## 4. Result (Kết quả)

- **bootstrap**:
  - **silhouette_mean**: `0.410384`
- **silhouette_std**: `0.007832`
- **ci_95_low**: `0.395594`
- **ci_95_high**: `0.42571`
- **ci_95_width**: `0.030116`
- **n_valid_resamples**: `1000`
- **permutation_tests**:
  
  - {'comparison': 'K=2 vs K=3', 'final_k': 2, 'candidate_k': 3, 'obs_silhouette_diff': 0.080478, 'p_value': 0.001996, 'alpha': 0.05, 'n_eval_samples': 1792, 'verdict': 'SIGNIFICANT', 'test_status': 'Success'}
- **ci_stability_verdict**: `Ổn định`
- **significance_verdict**: `Có ít nhất một khác biệt có ý nghĩa thống kê so với K lân cận.`
- **plot_saved**: `phase18_statistical_significance.png`

---

## 5. Conclusion (Kết luận)

FINAL_K=2 có bootstrap silhouette mean=0.4104, 95% CI=[0.3956, 0.4257], CI width=0.0301. Có ít nhất một khác biệt có ý nghĩa thống kê so với K lân cận.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Bootstrap CI width = 0.0301; đánh giá: Ổn định.
- Permutation test so sánh FINAL_K với K lân cận bằng per-sample silhouette, giúp bổ sung bằng chứng thống kê cho lựa chọn K.
- Kết quả significance không nên dùng một mình; cần kết hợp với Phase 13 selection score, Phase 14 bias-variance và Phase 15 stability.

---

**File log tương ứng JSON**: `phase_16_log.json`
