# phase_15 — Nhật ký thực nghiệm

**Mã phase**: `phase_15`
**Thời điểm ghi log**: `2026-07-10T02:40:37.447106`

---

## 1. Hypothesis (Giả thuyết)

FINAL_K=2 sẽ tạo ra clustering ổn định khi train trên nhiều subsamples khác nhau. Nếu mean ARI giữa các cặp subsample >= 0.70, có thể xem segmentation tương đối ổn định.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **n_folds**: `10`
- **subsample_fraction**: `0.8`
- **n_subsample**: `1433`
- **FINAL_K**: `2`
- **algorithm**: `KMeans`
- **init**: `k-means++`
- **n_init**: `20`
- **max_iter**: `300`
- **random_seed_base**: `42`
- **stability_metric**: `Adjusted Rand Index (ARI)`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **X_train_shape**:
  
  - 1792
  - 3
- **n_train_samples**: `1792`
- **valid_fold_pairs**: `45`
- **expected_fold_pairs**: `45`

---

## 4. Result (Kết quả)

- **mean_ari**: `0.992874`
- **std_ari**: `0.006393`
- **min_ari**: `0.975596`
- **max_ari**: `1.0`
- **n_valid_pairs**: `45`
- **stability_verdict**: `EXCELLENT — clustering rất ổn định qua các subsamples.`
- **plot_saved**: `phase17_subsample_cv_ari.png`
- **pairwise_ari_table**:
  
  - {'fold_i': 1, 'fold_j': 2, 'common_samples': 1144, 'ari': 0.986049}
  - {'fold_i': 1, 'fold_j': 3, 'common_samples': 1135, 'ari': 0.996475}
  - {'fold_i': 1, 'fold_j': 4, 'common_samples': 1156, 'ari': 0.993084}
  - {'fold_i': 1, 'fold_j': 5, 'common_samples': 1147, 'ari': 0.996512}
  - {'fold_i': 1, 'fold_j': 6, 'common_samples': 1149, 'ari': 1.0}
  - {'fold_i': 1, 'fold_j': 7, 'common_samples': 1131, 'ari': 0.992932}
  - {'fold_i': 1, 'fold_j': 8, 'common_samples': 1150, 'ari': 0.979213}
  - {'fold_i': 1, 'fold_j': 9, 'common_samples': 1141, 'ari': 0.986007}
  - {'fold_i': 1, 'fold_j': 10, 'common_samples': 1151, 'ari': 0.993053}
  - {'fold_i': 2, 'fold_j': 3, 'common_samples': 1152, 'ari': 0.993061}
  - {'fold_i': 2, 'fold_j': 4, 'common_samples': 1148, 'ari': 1.0}
  - {'fold_i': 2, 'fold_j': 5, 'common_samples': 1146, 'ari': 1.0}
  - {'fold_i': 2, 'fold_j': 6, 'common_samples': 1127, 'ari': 0.985839}
  - {'fold_i': 2, 'fold_j': 7, 'common_samples': 1158, 'ari': 0.996545}
  - {'fold_i': 2, 'fold_j': 8, 'common_samples': 1158, 'ari': 0.982783}
  - {'fold_i': 2, 'fold_j': 9, 'common_samples': 1141, 'ari': 1.0}
  - {'fold_i': 2, 'fold_j': 10, 'common_samples': 1140, 'ari': 0.996491}
  - {'fold_i': 3, 'fold_j': 4, 'common_samples': 1148, 'ari': 0.996515}
  - {'fold_i': 3, 'fold_j': 5, 'common_samples': 1154, 'ari': 0.996533}
  - {'fold_i': 3, 'fold_j': 6, 'common_samples': 1133, 'ari': 0.996468}
  - {'fold_i': 3, 'fold_j': 7, 'common_samples': 1143, 'ari': 0.989518}
  - {'fold_i': 3, 'fold_j': 8, 'common_samples': 1142, 'ari': 0.975596}
  - {'fold_i': 3, 'fold_j': 9, 'common_samples': 1139, 'ari': 0.992979}
  - {'fold_i': 3, 'fold_j': 10, 'common_samples': 1155, 'ari': 0.993078}
  - {'fold_i': 4, 'fold_j': 5, 'common_samples': 1141, 'ari': 1.0}
  - {'fold_i': 4, 'fold_j': 6, 'common_samples': 1154, 'ari': 0.993072}
  - {'fold_i': 4, 'fold_j': 7, 'common_samples': 1146, 'ari': 1.0}
  - {'fold_i': 4, 'fold_j': 8, 'common_samples': 1148, 'ari': 0.986095}
  - {'fold_i': 4, 'fold_j': 9, 'common_samples': 1152, 'ari': 1.0}
  - {'fold_i': 4, 'fold_j': 10, 'common_samples': 1149, 'ari': 1.0}
  - {'fold_i': 5, 'fold_j': 6, 'common_samples': 1149, 'ari': 0.996518}
  - {'fold_i': 5, 'fold_j': 7, 'common_samples': 1155, 'ari': 0.996536}
  - {'fold_i': 5, 'fold_j': 8, 'common_samples': 1144, 'ari': 0.986046}
  - {'fold_i': 5, 'fold_j': 9, 'common_samples': 1151, 'ari': 1.0}
  - {'fold_i': 5, 'fold_j': 10, 'common_samples': 1147, 'ari': 0.996512}
  - {'fold_i': 6, 'fold_j': 7, 'common_samples': 1146, 'ari': 0.993024}
  - {'fold_i': 6, 'fold_j': 8, 'common_samples': 1147, 'ari': 0.979157}
  - {'fold_i': 6, 'fold_j': 9, 'common_samples': 1142, 'ari': 0.98602}
  - {'fold_i': 6, 'fold_j': 10, 'common_samples': 1141, 'ari': 0.992992}
  - {'fold_i': 7, 'fold_j': 8, 'common_samples': 1148, 'ari': 0.986093}
  - {'fold_i': 7, 'fold_j': 9, 'common_samples': 1144, 'ari': 0.996503}
  - {'fold_i': 7, 'fold_j': 10, 'common_samples': 1143, 'ari': 1.0}
  - {'fold_i': 8, 'fold_j': 9, 'common_samples': 1151, 'ari': 0.986125}
  - {'fold_i': 8, 'fold_j': 10, 'common_samples': 1131, 'ari': 0.989403}
  - {'fold_i': 9, 'fold_j': 10, 'common_samples': 1144, 'ari': 0.996502}

---

## 5. Conclusion (Kết luận)

Mean ARI = 0.9929, Std ARI = 0.0064. Verdict: EXCELLENT — clustering rất ổn định qua các subsamples.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Mean ARI 0.9929 cho thấy cluster assignment ổn định qua các subsamples.
- ARI range [0.9756, 1.0000] giúp nhìn worst-case và best-case agreement.
- Nếu mean ARI thấp hơn 0.50, kết quả clustering có thể phụ thuộc mạnh vào mẫu dữ liệu cụ thể và không nên dùng operational ngay.

---

**File log tương ứng JSON**: `phase_15_log.json`
