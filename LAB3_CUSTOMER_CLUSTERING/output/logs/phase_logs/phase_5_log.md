# phase_5 — Nhật ký thực nghiệm

**Mã phase**: `phase_5`
**Thời điểm ghi log**: `2026-07-02T09:33:33.838717`

---

## 1. Hypothesis (Giả thuyết)

MarketingFeatureEngineer sẽ làm sạch + tạo 30+ feature mới. Outliers Income được đánh dấu bằng cờ Income_Outlier (KHÔNG cap tại Phase 5) — xử lý outlier sẽ được thực hiện ở Phase 5.5 bằng L1/L2 Elastic Net regularization. Tuổi phi lý (nhỏ hơn 18 hoặc lớn hơn 100) sẽ thành NaN. Education/Marital sẽ được gom nhóm (5 → 3 nhãn cho Education, 8 → 4 nhãn cho Marital). Sau khi engineering, 3 split phải có row count không đổi (chỉ transform).

---

## 2. Configuration (Thiết lập thực nghiệm)

- **engineer_class**: `MarketingFeatureEngineer`
- **fit_scope**: `Train only (transformation rules fitted on train, applied to all)`
- **outlier_strategy**: `Không cap tại Phase 5 — outlier sẽ được xử lý ở Phase 5.5 bằng Elastic Net (L1+L2) regularization`
- **cleaning_rules**:
  - **income_outlier_flag**: `Income_Outlier (boolean) — chỉ đánh dấu, KHÔNG cap`
- **age_outlier_filter**: `18–100 (tuổi hợp lệ, ngoài khoảng → NaN)`
- **tenure_negative_handling**: `Clip(-, 0) — tenure không âm`
- **dt_customer_format**: `%d/%m/%Y (dayfirst=True)`
- **engineered_features_count**: `31`
- **engineered_feature_examples**:
  
  - Age, Customer_Tenure_Days, TotalSpent, Family_Size, Children, Is_Parent
  - WebPurchaseRatio, StorePurchaseRatio, CatalogPurchaseRatio, DealsPurchaseRatio
  - TotalAcceptedCmp, AnyAcceptedCmp, Education_Group, Marital_Group

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **input_rows**:
  - **train**: `1792`
- **validation**: `224`
- **test**: `224`
- **full**: `2240`
- **row_count_preserved**:
  - **train**: `True`
- **validation**: `True`
- **test**: `True`
- **all_engineered_features_in_train**: `True`

---

## 4. Result (Kết quả)

- **cleaning_rules**:
  
  - reference_date = 2014-06-29
  - reference_year = 2014
  - age_valid_range = [18, 100]
  - income_lower_cap = 0.0
  - income_upper_cap = 118059.0
- **missing_stats_after_fe**:
  - **train_age_missing**: `1`
- **val_age_missing**: `1`
- **test_age_missing**: `1`
- **train_income_missing_after_cap**: `19`
- **val_income_missing_after_cap**: `2`
- **test_income_missing_after_cap**: `3`
- **mean_by_split**:
  - **train_mean_age**: `45.0056`
- **train_mean_income**: `51521.4191`
- **train_mean_total_spent**: `597.014`
- **critical_quality_ok**: `True`

---

## 5. Conclusion (Kết luận)

Tất cả cleaning rules đã fit trên TRAIN, sau đó apply đồng nhất cho train/val/test. IQR cận trên Income = 118059.0 (sẽ clip outlier). Các age invalid (ngoài 18–100) đã thành NaN, sẽ được impute ở Phase 7. Engineered features (TotalSpent, TotalPurchases, Family_Size, ratios…) tạo sẵn để Phase 6 chọn bộ feature cho clustering.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Income cap = 118,059 (computed từ train Q3 + 1.5×IQR).
- Age được tính dựa trên reference_year = 2014 (năm max(Dt_Customer_Parsed) trong train).
- Marital_Status gom từ 8 → 4 nhóm: Single / Partner / Previously_Married / Other.
- Education gom từ 5 → 4 nhóm: Basic / Undergraduate / Postgraduate / Other.
- Những ratio (Web/Store/Catalog/Deals purchase ratio) giúp relative comparison giữa các nhóm khách hàng.

---

**File log tương ứng JSON**: `phase_5_log.json`
