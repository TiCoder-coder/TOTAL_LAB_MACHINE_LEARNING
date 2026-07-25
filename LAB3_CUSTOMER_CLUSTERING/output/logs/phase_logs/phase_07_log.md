# phase_07 — Nhật ký thực nghiệm

**Mã phase**: `phase_07`
**Thời điểm ghi log**: `2026-07-10T02:29:07.205484`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: Chọn 4 numeric clustering features làm input cho K-Means. Tất cả features được chọn từ Phase 4 heatmap ranking và Phase 5 feature engineering. Cần loại bỏ: ID (identifier), raw date, raw duplicate, target-leakage (Response, Complain), constant fields (Z_CostContact, Z_Revenue).

---

## 2. Configuration (Thiết lập thực nghiệm)

- **numeric_clustering_features**:
  
  - NumWebVisitsMonth
  - Recency
  - Income
  - Age
- **categorical_clustering_features**: `[]`
- **profiling_only_features**:
  
  - ID
  - Split
  - Year_Birth
  - Education
  - Marital_Status
  - Education_Group
  - Marital_Group
  - Income
  - Income_Original
  - Income_Outlier
  - Age
  - Age_Raw
  - Age_Outlier
  - Dt_Customer
  - Dt_Customer_Parsed
  - Customer_Tenure_Days
  - Recency
  - Kidhome
  - Teenhome
  - Children
  - Family_Size
  - Is_Parent
  - Has_Partner
  - MntWines
  - MntFruits
  - MntMeatProducts
  - MntFishProducts
  - MntSweetProducts
  - MntGoldProds
  - TotalSpent
  - NumDealsPurchases
  - NumWebPurchases
  - NumCatalogPurchases
  - NumStorePurchases
  - NumWebVisitsMonth
  - TotalPurchases
  - AvgSpendPerPurchase
  - WebPurchaseRatio
  - StorePurchaseRatio
  - CatalogPurchaseRatio
  - DealsPurchaseRatio
  - AcceptedCmp1
  - AcceptedCmp2
  - AcceptedCmp3
  - AcceptedCmp4
  - AcceptedCmp5
  - TotalAcceptedCmp
  - AnyAcceptedCmp
  - Complain
  - Response
- **explicitly_excluded**:
  
  - ID
  - Split
  - Feature_Engineering_Split
  - Dt_Customer
  - Dt_Customer_Parsed
  - Year_Birth
  - Age_Raw
  - Age_Outlier
  - Income_Original
  - Income_Outlier
  - Income_Capped
  - Customer_Tenure_Days_Raw
  - Customer_Tenure_Negative
  - Education
  - Marital_Status
  - Kidhome
  - Teenhome
  - Has_Partner
  - Response
  - Complain
  - Z_CostContact
  - Z_Revenue
- **preprocessing_strategy**:
  - **numeric**: `SimpleImputer(median) + StandardScaler`
- **categorical**: `Not used in the current numeric-only clustering setup`
- **fit_scope**: `Train only, transform to all splits`
- **rationale_per_group**:
  - **keep_in_model_fit**: `Distance-based clustering (K-Means) đang dùng numeric-only features để giữ pipeline gọn và minh bạch`
- **profile_only**: `Marketing attributes (Education raw, Marital raw) chỉ dùng để report/sinh persona`
- **excluded**: `ID (identifier), Response (target leakage), Date raw fields, intermediate engineering outputs`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **input_train_rows**: `1792`
- **input_val_rows**: `224`
- **input_test_rows**: `4562`
- **total_clustering_feature_count**: `4`
- **numeric_count**: `4`
- **categorical_count**: `0`

---

## 4. Result (Kết quả)

- **feature_role_summary**:
  
  - {'group': 'Numeric clustering features', 'count': 4}
  - {'group': 'Categorical clustering features', 'count': 0}
  - {'group': 'Profiling/report features', 'count': 50}
  - {'group': 'Excluded/reference features', 'count': 22}
- **feature_matrix_shape**:
  - **train**:
  
  - 1792
  - 4
- **validation**:
  
  - 224
  - 4
- **test**:
  
  - 4562
  - 4
- **full**:
  
  - 6578
  - 4
- **missing_values_in_clustering_features**:
  - **Age**: `0`
- **Income**: `0`
- **NumWebVisitsMonth**: `0`
- **Recency**: `0`
- **critical_quality_ok**: `True`

---

## 5. Conclusion (Kết luận)

Đã chốt 4 numeric features cho mô hình. Tất cả quality checks pass. Phase 7 sẽ preprocess numeric-only input.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Numeric features: 4 — chọn tối đa 4 numeric features dựa trên Phase 4 heatmap ranking.
- Categorical features: 0 — Phase 7 hiện không sử dụng categorical features để giữ pipeline numeric-only.
- Không bao gồm raw Education và raw Marital_Status — chỉ lấy numeric features cho clustering.
- Response và Complain là TARGET LEAKAGE RISK trong bài marketing — không đưa vào clustering để tránh bias mô hình.
- Phase 8 sẽ chỉ preprocess numeric features bằng median imputation và StandardScaler.
- Heatmap-driven reference (Phase 4): Phase 4 EDA đã rank features theo composite score (avg|corr| + std).

---

**File log tương ứng JSON**: `phase_07_log.json`
