# phase_2 — Nhật ký thực nghiệm

**Mã phase**: `phase_2`
**Thời điểm ghi log**: `2026-07-02T09:33:20.063885`

---

## 1. Hypothesis (Giả thuyết)

Chia dataset 80% train / 10% validation / 10% test với random_state=42 sẽ tạo ra 3 tập tách rời (disjoint) và bao phủ toàn bộ dữ liệu gốc. ID khách hàng phải giữ unique trong từng split, không leak thông tin giữa train và val/test.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **split_algorithm**: `sklearn.model_selection.train_test_split (stratified=False, shuffle=True)`
- **first_split_test_size**: `0.2`
- **first_split_random_state**: `42`
- **second_split_test_size**: `0.5`
- **second_split_random_state**: `42`
- **input_file**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/data/marketing_campaign.xls`
- **expected_columns_count**: `29`
- **csv_separator**: `\t (tab-separated)`
- **stratified_split_used**: `False`
- **stratified_split_rationale**: `Unsupervised clustering — không có target label để stratify. Stratify với proxy label sẽ gây circular dependency + leakage.`
- **timeseries_split_used**: `False`
- **timeseries_split_rationale**: `Dataset là cross-sectional customer profile, không có temporal dependency. TimeSeriesSplit chỉ áp dụng khi dữ liệu có thứ tự thời gian.`
- **leakage_prevention**:
  
  - train_test_split trước mọi fit (imputer/scaler/encoder/PCA).
  - Tất cả preprocessor fit trên train, transform trên val/test.
  - Customer ID unique → row-level disjoint guaranteed.

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **raw_rows**: `2240`
- **raw_unique_id**: `True`
- **missing_expected_columns**: `0`
- **extra_columns**: `0`
- **train_rows**: `1792`
- **validation_rows**: `224`
- **test_rows**: `224`
- **splits_disjoint**:
  - **train_vs_val**: `True`
- **train_vs_test**: `True`
- **val_vs_test**: `True`
- **full_coverage**: `True`

---

## 4. Result (Kết quả)

- **train_rows**: `1792`
- **validation_rows**: `224`
- **test_rows**: `224`
- **total_rows**: `2240`
- **train_ratio_percent**: `80.00%`
- **validation_ratio_percent**: `10.00%`
- **test_ratio_percent**: `10.00%`

---

## 5. Conclusion (Kết luận)

Dataset đã được chia thành 3 tập KHÔNG overlap: train=1792 rows (80.0%), validation=224 rows (10.0%), test=224 rows (10.0%). Tổng 3 split bao phủ đủ 2240 rows gốc, ID unique được giữ trong từng tập.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Tỉ lệ 80/10/10 chuẩn cho clustering + unsupervised: train lớn để học cluster, val/test nhỏ để đánh giá stability nhưng vẫn đủ statistical power.
- Dùng cùng RANDOM_SEED cho cả 2 lần split để đảm bảo run-to-run reproducible.
- Sample 5–10 rows đầu tiên của từng tập nên kiểm tra bằng assert ở đầu Phase 3 trở đi (đã được code rồi).
- Không dùng stratification vì đây là bài toán clustering — không có label.
- Không dùng timeseries split vì dataset cross-sectional (không có temporal ordering).
- Stratified split CHỈ dùng khi có target label. TimeSeries split CHỈ dùng khi data có temporal dependency.

---

**File log tương ứng JSON**: `phase_2_log.json`
