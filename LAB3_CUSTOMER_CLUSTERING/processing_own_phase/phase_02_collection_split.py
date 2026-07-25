required_phase1_objects = [
    "PROJECT_ROOT",
    "DATA_PATH",
    "RANDOM_SEED",
    "display_styled_table",
]

missing_phase1_objects = [
    name for name in required_phase1_objects
    if name not in globals()
]

assert len(missing_phase1_objects) == 0, (
    "Phase 2 requires Phase 1 to be loaded first. "
    f"Missing objects: {missing_phase1_objects}. "
    "Run Phase 1 first using exec(..., globals()) or use %run -i."
)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Data file not found: {DATA_PATH}")

EXPECTED_COLUMNS = [
    "ID", "Year_Birth", "Education", "Marital_Status", "Income", "Kidhome", "Teenhome",
    "Dt_Customer", "Recency", "MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts",
    "MntSweetProducts", "MntGoldProds", "NumDealsPurchases", "NumWebPurchases",
    "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth", "AcceptedCmp3",
    "AcceptedCmp4", "AcceptedCmp5", "AcceptedCmp1", "AcceptedCmp2", "Complain",
    "Z_CostContact", "Z_Revenue", "Response"
]

df_raw = pd.read_csv(DATA_PATH, sep="\t")
df_raw.columns = df_raw.columns.str.strip()

missing_expected_columns = [
    col for col in EXPECTED_COLUMNS
    if col not in df_raw.columns
]

extra_columns = [
    col for col in df_raw.columns
    if col not in EXPECTED_COLUMNS
]

assert not missing_expected_columns, f"Missing expected columns: {missing_expected_columns}"
assert len(df_raw) > 0, "Raw dataset is empty."
assert df_raw["ID"].is_unique, "Customer ID should be unique before splitting."

train_raw, temp_raw = train_test_split(
    df_raw,
    test_size=0.20,
    random_state=RANDOM_SEED,
    shuffle=True,
)

val_raw, test_raw = train_test_split(
    temp_raw,
    test_size=0.50,
    random_state=RANDOM_SEED,
    shuffle=True,
)

train_idx = set(train_raw.index)
val_idx = set(val_raw.index)
test_idx = set(test_raw.index)

assert train_idx.isdisjoint(val_idx), "Train and validation splits overlap."
assert train_idx.isdisjoint(test_idx), "Train and test splits overlap."
assert val_idx.isdisjoint(test_idx), "Validation and test splits overlap."
assert len(train_idx | val_idx | test_idx) == len(df_raw), "Split rows do not cover the full raw dataset."

train_raw = train_raw.reset_index(drop=True).copy()
val_raw = val_raw.reset_index(drop=True).copy()
test_raw = test_raw.reset_index(drop=True).copy()
internal_test_raw = test_raw.copy()

split_summary_df = pd.DataFrame(
    {
        "split": ["Train", "Validation", "Test", "Total"],
        "rows": [
            len(train_raw),
            len(val_raw),
            len(internal_test_raw),
            len(df_raw),
        ],
        "ratio": [
            len(train_raw) / len(df_raw),
            len(val_raw) / len(df_raw),
            len(internal_test_raw) / len(df_raw),
            1.0,
        ],
    }
)

split_summary_df["ratio_percent"] = split_summary_df["ratio"].map(
    lambda x: f"{x * 100:.2f}%"
)

display_styled_table(
    split_summary_df[["split", "rows", "ratio_percent"]],
    caption="Phase 2 — 80/10/10 Split Summary",
)

import phase_log
from IPython.display import Markdown, display


display(Markdown("""
## Chiến lược chia dữ liệu

### Data leakage prevention

- `train_test_split` trước mọi phép fit (imputer, scaler, encoder, PCA).
- Tất cả imputer/scaler/encoder/PCA đều `.fit(X_train)`, `.transform(X_*)`
  → val/test **không bao giờ** tham gia fit.
- Customer ID unique → đảm bảo row-level disjoint.
- Kết quả: split_ratio hợp lý + không leak stats từ val/test vào train.
"""))

TEST_ADDITION_PATH = (
    PROJECT_ROOT
    / "data_adition_for_testing"
    / "OnlineRetail_MARKETING_CAMPAIGN_SCHEMA.csv"
)

if not TEST_ADDITION_PATH.exists():
    raise FileNotFoundError(f"Additional test data file not found: {TEST_ADDITION_PATH}")

external_test_raw = pd.read_csv(TEST_ADDITION_PATH)
external_test_raw.columns = external_test_raw.columns.str.strip()

external_missing_expected_columns = [
    col for col in EXPECTED_COLUMNS
    if col not in external_test_raw.columns
]

external_extra_columns = [
    col for col in external_test_raw.columns
    if col not in EXPECTED_COLUMNS
]

external_schema_matched = (
    len(external_missing_expected_columns) == 0
    and len(external_extra_columns) == 0
)

assert external_schema_matched, (
    "Additional test data schema does not match marketing_campaign schema. "
    f"Missing: {external_missing_expected_columns}; Extra: {external_extra_columns}"
)

external_test_raw = external_test_raw[EXPECTED_COLUMNS].reset_index(drop=True).copy()

external_duplicate_id_count = (
    int(external_test_raw["ID"].duplicated().sum())
    if "ID" in external_test_raw.columns
    else 0
)
external_overlap_ids = (
    set(external_test_raw["ID"].dropna().astype(str))
    & set(df_raw["ID"].dropna().astype(str))
    if "ID" in external_test_raw.columns and "ID" in df_raw.columns
    else set()
)
external_overlap_id_count = len(external_overlap_ids)

test_raw = pd.concat(
    [internal_test_raw, external_test_raw],
    axis=0,
    ignore_index=True,
)

df_raw_with_external_test = pd.concat(
    [df_raw[EXPECTED_COLUMNS], external_test_raw],
    axis=0,
    ignore_index=True,
)

phase2_augmented_total_rows = len(train_raw) + len(val_raw) + len(test_raw)
phase2_expected_augmented_total_rows = len(df_raw) + len(external_test_raw)

assert list(test_raw.columns) == EXPECTED_COLUMNS, "Final test_raw schema changed after augmentation."
assert phase2_augmented_total_rows == phase2_expected_augmented_total_rows, (
    "Augmented split row count mismatch: "
    f"{phase2_augmented_total_rows} != {phase2_expected_augmented_total_rows}"
)

display(Markdown("""
## Bổ sung dữ liệu ngoài vào test set

Sau khi đã chia `train/validation/test` theo tỉ lệ 80/10/10 trên dữ liệu gốc,
notebook nạp thêm toàn bộ file `OnlineRetail_MARKETING_CAMPAIGN_SCHEMA.csv` vào
**test set cuối cùng**. Phần dữ liệu bổ sung này chỉ dùng để kiểm tra khả năng
generalize/stability của pipeline, không tham gia `.fit()` ở bất kỳ bước nào.
"""))

external_test_schema_check_df = pd.DataFrame(
    [
        {"item": "Additional test data path", "value": str(TEST_ADDITION_PATH)},
        {"item": "Additional test rows", "value": f"{len(external_test_raw):,}"},
        {"item": "Additional test columns", "value": f"{external_test_raw.shape[1]:,}"},
        {"item": "Schema matched expected 29 columns", "value": bool(external_schema_matched)},
        {
            "item": "Missing expected columns",
            "value": ", ".join(external_missing_expected_columns) if external_missing_expected_columns else "None",
        },
        {
            "item": "Extra columns",
            "value": ", ".join(external_extra_columns) if external_extra_columns else "None",
        },
        {"item": "Duplicate IDs inside external test file", "value": f"{external_duplicate_id_count:,}"},
        {"item": "External IDs overlapping original raw IDs", "value": f"{external_overlap_id_count:,}"},
        {"item": "Merge rule", "value": "Append external rows to test_raw after 80/10/10 split"},
    ]
)

test_source_summary_df = pd.DataFrame(
    {
        "test_source": [
            "Internal hold-out test from marketing_campaign.xls",
            "External OnlineRetail schema-matched test data",
            "Final augmented test set",
        ],
        "rows": [
            len(internal_test_raw),
            len(external_test_raw),
            len(test_raw),
        ],
    }
)
test_source_summary_df["percent_of_final_test"] = (
    test_source_summary_df["rows"] / len(test_raw) * 100
).map(lambda value: f"{value:.2f}%")

augmented_split_summary_df = pd.DataFrame(
    {
        "split_or_source": [
            "Train",
            "Validation",
            "Internal Test",
            "External Test Added",
            "Final Test",
            "Main Raw Dataset",
            "Train + Validation + Final Test",
        ],
        "rows": [
            len(train_raw),
            len(val_raw),
            len(internal_test_raw),
            len(external_test_raw),
            len(test_raw),
            len(df_raw),
            phase2_augmented_total_rows,
        ],
        "meaning": [
            "Fit preprocessing and K-Means-related learning steps",
            "Hold-out split for model/K stability checks",
            "Original 10% hold-out from marketing_campaign.xls",
            "Full schema-matched external test file appended after split",
            "Internal Test + External Test Added",
            "Original dataset before external test augmentation",
            "Operational row count after test augmentation",
        ],
    }
)

display_styled_table(
    external_test_schema_check_df,
    caption="Phase 2 — Additional Test Data Schema Check",
)
display_styled_table(
    test_source_summary_df,
    caption="Phase 2 — Final Test Set Source Breakdown",
)
display_styled_table(
    augmented_split_summary_df,
    caption="Phase 2 — Augmented Split Summary After External Test Merge",
)


phase2_log_md, phase2_log_json = phase_log.write_phase_log(
    phase_id="phase_02",
    hypothesis=(
        "Chia dataset 80% train / 10% validation / 10% test với random_state=42 sẽ "
        "tạo ra 3 tập tách rời (disjoint) và bao phủ toàn bộ dữ liệu gốc. Sau đó "
        "append dữ liệu external schema-matched vào test set để kiểm tra khả năng "
        "generalize mà không cho external data tham gia bất kỳ bước fit nào."
    ),
    configuration={
        "split_algorithm": "sklearn.model_selection.train_test_split (stratified=False, shuffle=True)",
        "first_split_test_size": 0.20,
        "first_split_random_state": RANDOM_SEED,
        "second_split_test_size": 0.50,
        "second_split_random_state": RANDOM_SEED,
        "input_file": str(DATA_PATH),
        "additional_test_file": str(TEST_ADDITION_PATH),
        "expected_columns_count": len(EXPECTED_COLUMNS),
        "csv_separator": "\\t (tab-separated)",
        "stratified_split_used": False,
        "stratified_split_rationale": "Unsupervised clustering — không có target label để stratify. Stratify với proxy label sẽ gây circular dependency + leakage.",
        "timeseries_split_used": False,
        "timeseries_split_rationale": "Dataset là cross-sectional customer profile, không có temporal dependency. TimeSeriesSplit chỉ áp dụng khi dữ liệu có thứ tự thời gian.",
        "leakage_prevention": [
            "train_test_split trước mọi fit (imputer/scaler/encoder/PCA).",
            "Tất cả preprocessor fit trên train, transform trên val/test.",
            "External OnlineRetail data chỉ append vào test_raw sau split và chỉ dùng để evaluate.",
            "Customer ID unique → row-level disjoint guaranteed.",
        ],
    },
    data_setup={
        "main_raw_rows": len(df_raw),
        "raw_unique_id": bool(df_raw["ID"].is_unique),
        "missing_expected_columns": len(missing_expected_columns),
        "extra_columns": len(extra_columns),
        "train_rows": len(train_raw),
        "validation_rows": len(val_raw),
        "internal_test_rows": len(internal_test_raw),
        "external_test_rows": len(external_test_raw),
        "final_test_rows": len(test_raw),
        "augmented_total_rows": phase2_augmented_total_rows,
        "external_schema_matched": bool(external_schema_matched),
        "external_duplicate_id_count": int(external_duplicate_id_count),
        "external_overlap_id_count": int(external_overlap_id_count),
        "splits_disjoint": {
            "train_vs_val": train_idx.isdisjoint(val_idx),
            "train_vs_test": train_idx.isdisjoint(test_idx),
            "val_vs_test": val_idx.isdisjoint(test_idx),
        },
        "main_dataset_full_coverage_before_external_append": len(train_idx | val_idx | test_idx) == len(df_raw),
        "augmented_coverage_after_external_append": phase2_augmented_total_rows == phase2_expected_augmented_total_rows,
    },
    result={
        "train_rows": len(train_raw),
        "validation_rows": len(val_raw),
        "internal_test_rows": len(internal_test_raw),
        "external_test_rows_added": len(external_test_raw),
        "final_test_rows": len(test_raw),
        "main_raw_total_rows": len(df_raw),
        "augmented_total_rows": phase2_augmented_total_rows,
        "train_ratio_percent": f"{len(train_raw) / len(df_raw) * 100:.2f}%",
        "validation_ratio_percent": f"{len(val_raw) / len(df_raw) * 100:.2f}%",
        "internal_test_ratio_percent": f"{len(internal_test_raw) / len(df_raw) * 100:.2f}%",
        "external_share_of_final_test_percent": f"{len(external_test_raw) / len(test_raw) * 100:.2f}%",
    },
    conclusion=(
        f"Dataset đã được chia thành 3 tập KHÔNG overlap: train={len(train_raw)} rows "
        f"({len(train_raw)/len(df_raw)*100:.1f}%), validation={len(val_raw)} rows "
        f"({len(val_raw)/len(df_raw)*100:.1f}%), internal test={len(internal_test_raw)} rows "
        f"({len(internal_test_raw)/len(df_raw)*100:.1f}%). Sau split, append thêm "
        f"{len(external_test_raw)} external rows vào test set, nên test_raw cuối cùng có "
        f"{len(test_raw)} rows. Train/validation không bị thay đổi."
    ),
    insights=[
        "Tỉ lệ 80/10/10 chuẩn cho clustering + unsupervised: train lớn để học cluster, "
        "val/test nhỏ để đánh giá stability nhưng vẫn đủ statistical power.",
        "Dùng cùng RANDOM_SEED cho cả 2 lần split để đảm bảo run-to-run reproducible.",
        "External test set được append sau split nên không ảnh hưởng fitted statistics của train.",
        "Schema external test được assert khớp 29 cột trước khi concat để các phase sau transform an toàn.",
        "Sample 5–10 rows đầu tiên của từng tập nên kiểm tra bằng assert ở đầu "
        "Phase 3 trở đi (đã được code rồi).",
        "Không dùng stratification vì đây là bài toán clustering — không có label.",
        "Không dùng timeseries split vì dataset cross-sectional (không có temporal ordering).",
        "Stratified split CHỈ dùng khi có target label. TimeSeries split CHỈ dùng khi data có temporal dependency.",
    ],
)

PHASE_2_COMPLETE = True
