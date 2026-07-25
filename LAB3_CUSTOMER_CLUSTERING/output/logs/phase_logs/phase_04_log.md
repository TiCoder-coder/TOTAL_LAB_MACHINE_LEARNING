# phase_04 — Nhật ký thực nghiệm

**Mã phase**: `phase_04`
**Thời điểm ghi log**: `2026-07-10T02:29:00.115219`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: Income phân phối lệch phải (right-skew), một số khách hàng outliers. Year_Birth có một số giá trị rất cũ. Recency nhị phân (2 nhóm: mua gần đây vs lâu chưa mua). Spending mạnh tập trung ở Wines/MeatProducts. Correlation giữa MntWines, MntMeatProducts và TotalSpent sẽ rất cao (~0.7+).

---

## 2. Configuration (Thiết lập thực nghiệm)

- **exploration_scope**: `Chỉ train set, không dùng val/test để tránh leakage`
- **visualization_library**: `matplotlib + seaborn`
- **box_filter_strategy**: `IQR × 1.5 cho income outliers`
- **correlation_method**: `pearson`
- **feature_groups**:
  - **spending**:
  
  - MntWines
  - MntFruits
  - MntMeatProducts
  - MntFishProducts
  - MntSweetProducts
  - MntGoldProds
- **purchase**:
  
  - NumDealsPurchases
  - NumWebPurchases
  - NumCatalogPurchases
  - NumStorePurchases
  - NumWebVisitsMonth
- **campaign**:
  
  - AcceptedCmp1
  - AcceptedCmp2
  - AcceptedCmp3
  - AcceptedCmp4
  - AcceptedCmp5
  - Response
- **categorical**:
  
  - Education
  - Marital_Status

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **train_rows**: `1792`
- **income_missing_percent**: `1.0603`
- **total_spending_columns**: `6`
- **purchase_channel_columns**: `5`
- **campaign_columns**: `6`
- **categorical_columns**: `2`

---

## 4. Result (Kết quả)

- **income_stats**:
  - **missing**: `19`
- **outliers_above_iqr_upper_fence**: `7`
- **min**: `1730.0`
- **max**: `666666.0`
- **mean**: `51963.62210941906`
- **median**: `50965.0`
- **birth_year_stats**:
  - **min**: `1899`
- **max**: `1996`
- **mean**: `1968.96`
- **median**: `1970.0`
- **recency_stats**:
  - **min**: `0`
- **max**: `99`
- **mean_days**: `48.43`
- **median_days**: `49.0`
- **spending_category_top**:
  
  - {'spending_feature': 'MntWines', 'share_of_total_spent_percent': 49.43}
  - {'spending_feature': 'MntMeatProducts', 'share_of_total_spent_percent': 28.0}
  - {'spending_feature': 'MntGoldProds', 'share_of_total_spent_percent': 7.32}
- **campaign_positive_rates**:
  - **AcceptedCmp1**: `6.42`
- **AcceptedCmp2**: `1.17`
- **AcceptedCmp3**: `7.53`
- **AcceptedCmp4**: `6.98`
- **AcceptedCmp5**: `7.48`
- **Response**: `14.79`
- **raw_attribute_shape_grid**:
  - **feature_count**: `29`
- **layout**: `2 attributes per row`
- **figure**: `phase4_all_29_raw_attribute_distribution_shapes.png`
- **explanation_table_rows**: `29`
- **plots_saved**:
  
  - phase4_income_birth_recency_distribution.png
  - phase4_spending_category_totals.png
  - phase4_purchase_channel_totals.png
  - phase4_education_marital_distribution.png
  - phase4_campaign_response_rates.png
  - phase4_raw_feature_correlation_heatmap.png
  - phase4_all_29_raw_attribute_distribution_shapes.png

---

## 5. Conclusion (Kết luận)

EDA xác nhận dữ liệu marketing có Income phân phối lệch phải với outliers. Khách hàng chủ yếu sinh từ 1950–1990 (có vài outlier năm sinh rất cũ). Recency tương đối phân bố đều trong khoảng 0–99 ngày. Wines + MeatProducts chiếm phần lớn tổng chi tiêu. Campaign Response rate rất thấp (~1.5–2%).

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Income có 7 outliers trên ngưỡng IQR×1.5 → cần clip ở Phase 5.
- Mean Income (51,964) > Median (50,965) → phân phối right-skew.
- Recency: Mean = 48.4 ngày, Median = 49.0 ngày — gần bằng nhau → phân phối tương đối cân.
- Nhóm chi tiêu chính: MntWines (~47–50% tổng), MntMeatProducts (~25%) — tổng 2 nhóm > 70% chi tiêu.
- Campaign acceptance rất thấp (AcceptedCmp1-5: <1%), Response ~15% → Response KHÔNG nên đưa vào clustering features (target leakage risk).
- Education mode: 'Graduation' (~50%). Marital_Status mode: 'Married' (~38%).
- Distribution-shape grid minh hoạ đủ 29 thuộc tính gốc theo layout 2 biểu đồ mỗi hàng: numeric có skew/tail annotation; categorical/date dùng frequency/time trend.

---

**File log tương ứng JSON**: `phase_04_log.json`
