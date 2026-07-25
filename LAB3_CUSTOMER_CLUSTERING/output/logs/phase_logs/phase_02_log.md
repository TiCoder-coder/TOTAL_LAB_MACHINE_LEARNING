# phase_02 — Nhật ký thực nghiệm

**Mã phase**: `phase_02`
**Thời điểm ghi log**: `2026-07-10T02:28:44.534745`

---

## 1. Hypothesis (Giả thuyết)

Chia dataset 80% train / 10% validation / 10% test với random_state=42 sẽ tạo ra 3 tập tách rời (disjoint) và bao phủ toàn bộ dữ liệu gốc. Sau đó append dữ liệu external schema-matched vào test set để kiểm tra khả năng generalize mà không cho external data tham gia bất kỳ bước fit nào.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **split_algorithm**: `sklearn.model_selection.train_test_split (stratified=False, shuffle=True)`
- **first_split_test_size**: `0.2`
- **first_split_random_state**: `42`
- **second_split_test_size**: `0.5`
- **second_split_random_state**: `42`
- **input_file**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/data/marketing_campaign.xls`
- **additional_test_file**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/data_adition_for_testing/OnlineRetail_MARKETING_CAMPAIGN_SCHEMA.csv`
- **expected_columns_count**: `29`
- **csv_separator**: `\t (tab-separated)`
- **stratified_split_used**: `False`
- **stratified_split_rationale**: `Unsupervised clustering — không có target label để stratify. Stratify với proxy label sẽ gây circular dependency + leakage.`
- **timeseries_split_used**: `False`
- **timeseries_split_rationale**: `Dataset là cross-sectional customer profile, không có temporal dependency. TimeSeriesSplit chỉ áp dụng khi dữ liệu có thứ tự thời gian.`
- **leakage_prevention**:
  
  - train_test_split trước mọi fit (imputer/scaler/encoder/PCA).
  - Tất cả preprocessor fit trên train, transform trên val/test.
  - External OnlineRetail data chỉ append vào test_raw sau split và chỉ dùng để evaluate.
  - Customer ID unique → row-level disjoint guaranteed.

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **main_raw_rows**: `2240`
- **raw_unique_id**: `True`
- **missing_expected_columns**: `0`
- **extra_columns**: `0`
- **train_rows**: `1792`
- **validation_rows**: `224`
- **internal_test_rows**: `224`
- **external_test_rows**: `4338`
- **final_test_rows**: `4562`
- **augmented_total_rows**: `6578`
- **external_schema_matched**: `True`
- **external_duplicate_id_count**: `0`
- **external_overlap_id_count**: `0`
- **splits_disjoint**:
  - **train_vs_val**: `True`
- **train_vs_test**: `True`
- **val_vs_test**: `True`
- **main_dataset_full_coverage_before_external_append**: `True`
- **augmented_coverage_after_external_append**: `True`

---

## 4. Result (Kết quả)

- **train_rows**: `1792`
- **validation_rows**: `224`
- **internal_test_rows**: `224`
- **external_test_rows_added**: `4338`
- **final_test_rows**: `4562`
- **main_raw_total_rows**: `2240`
- **augmented_total_rows**: `6578`
- **train_ratio_percent**: `80.00%`
- **validation_ratio_percent**: `10.00%`
- **internal_test_ratio_percent**: `10.00%`
- **external_share_of_final_test_percent**: `95.09%`

---

## 5. Conclusion (Kết luận)

Dataset đã được chia thành 3 tập KHÔNG overlap: train=1792 rows (80.0%), validation=224 rows (10.0%), internal test=224 rows (10.0%). Sau split, append thêm 4338 external rows vào test set, nên test_raw cuối cùng có 4562 rows. Train/validation không bị thay đổi.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Tỉ lệ 80/10/10 chuẩn cho clustering + unsupervised: train lớn để học cluster, val/test nhỏ để đánh giá stability nhưng vẫn đủ statistical power.
- Dùng cùng RANDOM_SEED cho cả 2 lần split để đảm bảo run-to-run reproducible.
- External test set được append sau split nên không ảnh hưởng fitted statistics của train.
- Schema external test được assert khớp 29 cột trước khi concat để các phase sau transform an toàn.
- Sample 5–10 rows đầu tiên của từng tập nên kiểm tra bằng assert ở đầu Phase 3 trở đi (đã được code rồi).
- Không dùng stratification vì đây là bài toán clustering — không có label.
- Không dùng timeseries split vì dataset cross-sectional (không có temporal ordering).
- Stratified split CHỈ dùng khi có target label. TimeSeries split CHỈ dùng khi data có temporal dependency.

---

**File log tương ứng JSON**: `phase_02_log.json`
