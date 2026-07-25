# phase_9_6 — Nhật ký thực nghiệm

**Mã phase**: `phase_9_6`
**Thời điểm ghi log**: `2026-07-02T09:25:29.240580`

---

## 1. Hypothesis (Giả thuyết)

FINAL_K=2 sẽ cho ARI >= 0.7 trên 10 subsamples 80%. ARI cao = clustering ổn định, có thể dùng operational. ARI thấp = clustering chỉ là artifact của sample cụ thể.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **n_folds**: `10`
- **subsample_fraction**: `0.8`
- **n_subsample**: `1433`
- **FINAL_K**: `2`
- **init**: `k-means++`
- **n_init**: `20`
- **max_iter**: `300`
- **random_seed_base**: `42`
- **metric**: `Adjusted Rand Index (ARI)`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **X_train_shape**:
  
  - 1792
  - 4
- **n_train_samples**: `1792`

---

## 4. Result (Kết quả)

- **mean_ari**: `0.9857`
- **std_ari**: `0.0092`
- **min_ari**: `0.9618`
- **max_ari**: `1.0`
- **n_valid_pairs**: `45`
- **stability_verdict**: `EXCELLENT — clustering rất ổn định qua các subsamples.`
- **plot_saved**: `phase9_6_subsample_cv_ari.png`

---

## 5. Conclusion (Kết luận)

Mean ARI = 0.9857 (±0.0092). Verdict: EXCELLENT — clustering rất ổn định qua các subsamples.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Mean ARI 0.9857 cho thấy cluster assignments ổn định qua các subsamples.
- Range [0.9618, 1.0000] cho thấy worst-case vs best-case agreement.
- Nếu ARI < 0.5, model đang overfit vào sample cụ thể — KHÔNG dùng operational.

---

**File log tương ứng JSON**: `phase_9_6_log.json`
