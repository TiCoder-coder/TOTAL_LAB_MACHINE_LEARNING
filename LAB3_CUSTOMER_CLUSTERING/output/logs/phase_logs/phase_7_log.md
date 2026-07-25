# phase_7 — Nhật ký thực nghiệm

**Mã phase**: `phase_7`
**Thời điểm ghi log**: `2026-07-02T09:33:34.774087`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: `ColumnTransformer` gồm numeric pipeline (median-imputer + StandardScaler) và categorical pipeline khi Phase 6 có categorical features. Khi fit trên TRAIN sẽ cho 4 ma trận (train/val/test/full) KHÔNG còn NaN/inf, có cùng số cột, và feature names khớp với shape. Mean ≈ 0, Std ≈ 1 cho numeric features sau khi scale.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **transformer**: `ColumnTransformer(remainder='drop', verbose_feature_names_out=True)`
- **numeric_pipeline**:
  
  - SimpleImputer(strategy='median')
  - StandardScaler()
- **categorical_pipeline**: `Skipped because CLUSTERING_CATEGORICAL_FEATURES is empty`
- **fit_scope**: `Train only`
- **transform_scope**: `Train + Validation + Test + Full`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **input_features**: `4`
- **numeric_count**: `4`
- **categorical_count**: `0`
- **rows_per_split**:
  - **train**: `1792`
- **val**: `224`
- **test**: `224`
- **full**: `2240`

---

## 4. Result (Kết quả)

- **processed_matrix_shape**:
  - **X_train_processed**:
  
  - 1792
  - 4
- **X_val_processed**:
  
  - 224
  - 4
- **X_test_processed**:
  
  - 224
  - 4
- **X_full_processed**:
  
  - 2240
  - 4
- **missing_after_preprocessing**:
  - **train**: `0`
- **val**: `0`
- **test**: `0`
- **full**: `0`
- **inf_after_preprocessing**:
  - **train**: `0`
- **val**: `0`
- **test**: `0`
- **full**: `0`
- **feature_count_after_preprocessing**: `4`
- **critical_quality_ok**: `True`
- **plots_saved**:
  
  - phase7_preprocessing_pipeline_summary.png

---

## 5. Conclusion (Kết luận)

Pipeline xử lý OK. Ma trận sau preprocess có 4 cột, 1792 rows (train). Không có NaN/inf còn lại. Preprocessor object được lưu lại trong globals() để Phase 12 tái sử dụng cho inference.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Numeric features qua median-impute (robust cho outlier từ Phase 5) → StandardScaler (mean=0, std=1).
- Phase 6 đang chọn numeric-only clustering features, nên categorical branch được bỏ qua có chủ đích.
- Imputer median + StandardScaler fit trên data đã L1/L2 regularized từ Phase 5.5 (Elastic Net). Val/test dùng cùng fitted imputer+scaler+encoder từ train (train-only fit) — đảm bảo không leak.
- Val/test dùng cùng fitted imputer+scaler+encoder từ train (train-only fit) — đảm bảo không leak.

---

**File log tương ứng JSON**: `phase_7_log.json`
