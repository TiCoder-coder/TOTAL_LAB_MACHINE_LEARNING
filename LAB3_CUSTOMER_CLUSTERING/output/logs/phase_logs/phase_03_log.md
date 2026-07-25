# phase_03 — Nhật ký thực nghiệm

**Mã phase**: `phase_03`
**Thời điểm ghi log**: `2026-07-10T02:28:44.606170`

---

## 1. Hypothesis (Giả thuyết)

Sau khi chia split, tập train phải đủ 29 cột như kỳ vọng (Xem `EXPECTED_COLUMNS`). Missing chủ yếu nằm ở `Income` (~1% hoặc ít hơn). Các cột categorical như `Education` và `Marital_Status` phải có một số giá trị unique hợp lý để có thể group/group sau.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **scope**: `ED-3 chỉ dùng TẬP TRAIN cho raw overview (val/test cất để đánh giá cuối)`
- **missing_handling_decision**: `Chưa xử lý – Phase 5 mới impute/clip`
- **stats_method**: `pandas describe + skew/kurt từ scipy/pandas`
- **categorical_top_value_logic**: `value_counts đầu tiên sau khi fillna('Missing')`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **train_rows**: `1792`
- **train_columns**: `29`
- **numeric_column_count**: `26`
- **categorical_column_count**: `3`
- **duplicate_rows_in_train**: `0`
- **missing_cells_in_train**: `19`
- **missing_cell_rate_percent**: `0.0366`

---

## 4. Result (Kết quả)

- **train_overview**:
  - **rows**: `1792`
- **columns**: `29`
- **duplicate_rows**: `0`
- **duplicate_ids**: `0`
- **missing_cells**: `19`
- **top_missing_columns**:
  
  - {'column': 'Income', 'missing_count': 19}
  - {'column': 'MntMeatProducts', 'missing_count': 0}
  - {'column': 'Z_CostContact', 'missing_count': 0}
- **numeric_summary_rows**: `26`
- **categorical_summary_rows**: `3`
- **critical_quality_ok**: `True`
- **failed_quality_check_count**: `0`

---

## 5. Conclusion (Kết luận)

Tập train có 1792 rows × 29 cột. Tất cả quality checks đều pass (critical_ok = True). Cột income còn missing và sẽ được xử lý ở Phase 5 (feature engineering).

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Numeric columns = 26, categorical = 3.
- Dùng train set cho mọi thống kê để tránh leakage validation/test sang quá trình train mô hình.
- Quality check tự động đảm bảo schema 29 cột khớp, ID unique, không duplicate rows.

---

**File log tương ứng JSON**: `phase_03_log.json`
