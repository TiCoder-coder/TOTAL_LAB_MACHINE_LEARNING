# phase_05 — Nhật ký thực nghiệm

**Mã phase**: `phase_05`
**Thời điểm ghi log**: `2026-07-10T02:29:01.453770`

---

## 1. Hypothesis (Giả thuyết)

MarketingFeatureEngineer sẽ làm sạch + tạo 30+ feature mới theo hướng outlier-aware. Income/Age/Tenure outliers được giữ nguyên để model có thể học, đồng thời được đánh dấu bằng cờ outlier và bổ sung biến signed log1p để giảm ảnh hưởng numeric cực trị. Education/Marital sẽ được gom nhóm (5 → 3 nhãn cho Education, 8 → 4 nhãn cho Marital). Sau khi engineering, 3 split phải có row count không đổi (chỉ transform).

---

## 2. Configuration (Thiết lập thực nghiệm)

- **engineer_class**: `MarketingFeatureEngineer`
- **fit_scope**: `Train only (transformation rules fitted on train, applied to all)`
- **outlier_strategy**: `Preserve + flag + signed log1p transform; không drop, không cap, không filter outlier tại Phase 5`
- **cleaning_rules**:
  - **income_outlier_flag**: `Income_Outlier (boolean) — chỉ đánh dấu, không cap`
- **income_log_transform**: `Income_Log1p = sign(x) * log1p(abs(x))`
- **age_outlier_flag**: `Age_Outlier (boolean) — ngoài 18–100 chỉ bị flag, không thành NaN`
- **age_log_transform**: `Age_Log1p = sign(x) * log1p(abs(x))`
- **tenure_negative_handling**: `Preserve signed tenure + Customer_Tenure_Negative flag`
- **tenure_log_transform**: `Customer_Tenure_Days_Log1p = sign(x) * log1p(abs(x))`
- **dt_customer_format**: `%d/%m/%Y (dayfirst=True)`
- **engineered_features_count**: `35`
- **engineered_feature_examples**:
  
  - Age, Age_Log1p, Customer_Tenure_Days, Customer_Tenure_Days_Log1p, TotalSpent, Family_Size, Children, Is_Parent
  - Income, Income_Outlier, Income_Log1p
  - WebPurchaseRatio, StorePurchaseRatio, CatalogPurchaseRatio, DealsPurchaseRatio
  - TotalAcceptedCmp, AnyAcceptedCmp, Education_Group, Marital_Group

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **input_rows**:
  - **train**: `1792`
- **validation**: `224`
- **test**: `4562`
- **full**: `6578`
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
  - age_flag_range = [18, 100]
  - income_lower_outlier_threshold = 0.0
  - income_upper_outlier_threshold = 118059.0
  - outliers_preserved = True
  - log1p_features_added = Income_Log1p, Age_Log1p, Customer_Tenure_Days_Log1p
- **missing_stats_after_fe**:
  - **train_age_missing**: `0`
- **val_age_missing**: `0`
- **test_age_missing**: `0`
- **train_income_missing_after_preserve**: `19`
- **val_income_missing_after_preserve**: `2`
- **test_income_missing_after_preserve**: `55`
- **mean_by_split**:
  - **train_mean_age**: `45.0446`
- **train_mean_income**: `51963.6221`
- **train_mean_total_spent**: `597.014`
- **critical_quality_ok**: `True`

---

## 5. Conclusion (Kết luận)

Tất cả cleaning rules đã fit trên TRAIN, sau đó apply đồng nhất cho train/val/test. IQR cận trên Income = 118059.0 chỉ dùng để flag outlier, không clip. Age ngoài 18–100 cũng được giữ lại và gắn cờ Age_Outlier, không chuyển thành NaN. Engineered features (TotalSpent, TotalPurchases, Family_Size, ratios, log1p signals…) tạo sẵn để Phase 11 chọn bộ feature cho clustering.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Income outlier threshold = 118,059 (computed từ train Q3 + 1.5×IQR, dùng để flag-only).
- Age được tính dựa trên reference_year = 2014 (năm max(Dt_Customer_Parsed) trong train).
- Outlier không bị xóa/cap: model vẫn nhìn thấy giá trị cực trị qua feature gốc và có thêm cờ outlier.
- Signed log1p giúp nén thang đo của giá trị rất lớn nhưng vẫn giữ thứ tự và hướng của outlier.
- Marital_Status gom từ 8 → 4 nhóm: Single / Partner / Previously_Married / Other.
- Education gom từ 5 → 4 nhóm: Basic / Undergraduate / Postgraduate / Other.
- Những ratio (Web/Store/Catalog/Deals purchase ratio) giúp relative comparison giữa các nhóm khách hàng.

---

**File log tương ứng JSON**: `phase_05_log.json`
