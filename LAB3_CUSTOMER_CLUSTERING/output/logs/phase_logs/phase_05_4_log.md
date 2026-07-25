# phase_05_4 — Nhật ký thực nghiệm

**Mã phase**: `phase_05_4`
**Thời điểm ghi log**: `2026-07-10T02:29:03.967450`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: augmented/external test may be distribution-shifted relative to train/validation, which can explain weak test-only clustering metrics without tuning on test.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **features_checked**:
  
  - Age
  - Income
  - Income_Log1p
  - Children
  - Family_Size
  - Is_Parent
  - Recency
  - Customer_Tenure_Days
  - Customer_Tenure_Days_Log1p
  - TotalSpent
  - TotalPurchases
  - AvgSpendPerPurchase
  - WebPurchaseRatio
  - StorePurchaseRatio
  - CatalogPurchaseRatio
  - DealsPurchaseRatio
  - NumWebVisitsMonth
  - TotalAcceptedCmp
- **comparisons**:
  
  - train_vs_augmented_test
  - train_vs_external_test
  - train_vs_internal_test
  - train_vs_validation
- **metrics**:
  
  - mean/median/std/min/max
  - missing_percent
  - outlier_percent_train_iqr
  - PSI
  - KS statistic
  - standardized mean difference
- **test_usage**: `Diagnostic only; no model selection or tuning is performed here.`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **train**: `1792`
- **validation**: `224`
- **internal_test**: `224`
- **external_test**: `4338`
- **augmented_test**: `4562`

---

## 4. Result (Kết quả)

- **shift_summary**:
  
  - {'comparison': 'train_vs_augmented_test', 'n_features': 18, 'mean_psi': 1.1579976802946736, 'max_psi': 4.481384040675523, 'mean_abs_smd': 0.8303794891651716, 'max_abs_smd': 3.789251277331171, 'major_shift_features': 15, 'moderate_shift_features': 1, 'drift_conclusion': 'major_shift_detected'}
  - {'comparison': 'train_vs_external_test', 'n_features': 18, 'mean_psi': 2.316258654434599, 'max_psi': 12.370500201318148, 'mean_abs_smd': 0.8715629984534488, 'max_abs_smd': 3.9842630658628257, 'major_shift_features': 15, 'moderate_shift_features': 1, 'drift_conclusion': 'major_shift_detected'}
  - {'comparison': 'train_vs_internal_test', 'n_features': 18, 'mean_psi': 0.033944674197488166, 'max_psi': 0.14406424545462473, 'mean_abs_smd': 0.07118669754160559, 'max_abs_smd': 0.2501807697922818, 'major_shift_features': 0, 'moderate_shift_features': 1, 'drift_conclusion': 'moderate_shift_detected'}
  - {'comparison': 'train_vs_validation', 'n_features': 18, 'mean_psi': 0.031488040956979046, 'max_psi': 0.0626281463281966, 'mean_abs_smd': 0.05667946044382049, 'max_abs_smd': 0.1433731609060172, 'major_shift_features': 0, 'moderate_shift_features': 0, 'drift_conclusion': 'low_shift'}
- **high_drift_feature_count**: `33`
- **scipy_ks_available**: `True`
- **plots_saved**:
  
  - phase5_4_distribution_shift_psi_heatmap.png
  - phase5_4_distribution_shift_boxplots.png

---

## 5. Conclusion (Kết luận)

Distribution shift diagnostics completed. Use this phase to decide whether low augmented-test silhouette is a model-quality issue or an external-data drift issue.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- PSI >= 0.25 is treated as major shift; 0.10-0.25 as moderate shift.
- |standardized mean difference| >= 1.0 is major; 0.5-1.0 is moderate.
- This phase must not tune K, features, or preprocessing directly from test metrics.

---

**File log tương ứng JSON**: `phase_05_4_log.json`
