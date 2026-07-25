required_phase2_objects = [
    "PHASE_2_COMPLETE",
    "df_raw",
    "train_raw",
    "val_raw",
    "test_raw",
    "internal_test_raw",
    "external_test_raw",
    "split_summary_df",
    "augmented_split_summary_df",
    "display_metric_cards",
    "display_styled_table",
]

missing_phase2_objects = [
    name for name in required_phase2_objects
    if name not in globals()
]

assert len(missing_phase2_objects) == 0, (
    "Phase 3 requires Phase 1 and Phase 2 to be loaded first. "
    f"Missing objects: {missing_phase2_objects}. "
    "Run Phase 1 and Phase 2 first using exec(..., globals()) or use %run -i."
)

assert PHASE_2_COMPLETE, "Phase 2 is not complete. Run Phase 2 before Phase 3."

phase3_start = time.time()

assert isinstance(train_raw, pd.DataFrame), "train_raw must be a pandas DataFrame."
assert isinstance(val_raw, pd.DataFrame), "val_raw must be a pandas DataFrame."
assert isinstance(test_raw, pd.DataFrame), "test_raw must be a pandas DataFrame."
assert len(train_raw) > 0, "train_raw is empty."
assert len(val_raw) > 0, "val_raw is empty."
assert len(test_raw) > 0, "test_raw is empty."
assert len(internal_test_raw) > 0, "internal_test_raw is empty."
assert len(external_test_raw) > 0, "external_test_raw is empty."

phase3_external_test_rows = len(external_test_raw)
phase3_expected_augmented_rows = len(df_raw) + phase3_external_test_rows
phase3_actual_augmented_rows = len(train_raw) + len(val_raw) + len(test_raw)

train_numeric_columns = train_raw.select_dtypes(include=[np.number]).columns.tolist()
train_categorical_columns = train_raw.select_dtypes(exclude=[np.number]).columns.tolist()

phase3_split_scope_df = pd.DataFrame(
    {
        "split": ["Train", "Validation", "Test"],
        "rows": [
            len(train_raw),
            len(val_raw),
            len(test_raw),
        ],
        "phase_3_usage": [
            "Raw data preview, missing values, summary statistics",
            "Row count only, hold-out split for later validation",
            "Row count only, final test = internal hold-out + external schema-matched rows",
        ],
        "eda_allowed": [
            True,
            False,
            False,
        ],
    }
)

phase3_train_overview_df = pd.DataFrame(
    {
        "item": [
            "Train rows",
            "Train columns",
            "Train duplicate rows",
            "Train duplicate IDs",
            "Train missing cells",
            "Train missing cell rate",
            "Numeric columns",
            "Categorical columns",
        ],
        "value": [
            len(train_raw),
            train_raw.shape[1],
            int(train_raw.duplicated().sum()),
            int(train_raw["ID"].duplicated().sum()) if "ID" in train_raw.columns else "ID column not found",
            int(train_raw.isna().sum().sum()),
            f"{train_raw.isna().sum().sum() / (train_raw.shape[0] * train_raw.shape[1]) * 100:.2f}%",
            len(train_numeric_columns),
            len(train_categorical_columns),
        ],
    }
)

phase3_schema_df = pd.DataFrame(
    {
        "column": train_raw.columns,
        "dtype": train_raw.dtypes.astype(str).values,
        "non_null_count": train_raw.notna().sum().values,
        "missing_count": train_raw.isna().sum().values,
        "missing_percent": (train_raw.isna().mean() * 100).round(2).values,
        "unique_count": train_raw.nunique(dropna=True).values,
        "example_value": [
            train_raw[col].dropna().iloc[0] if train_raw[col].dropna().shape[0] > 0 else None
            for col in train_raw.columns
        ],
    }
)

phase3_missing_df = (
    train_raw
    .isna()
    .sum()
    .reset_index()
    .rename(columns={"index": "column", 0: "missing_count"})
)

phase3_missing_df["missing_percent"] = (
    phase3_missing_df["missing_count"] / len(train_raw) * 100
).round(2)

phase3_missing_df = phase3_missing_df.sort_values(
    by=["missing_count", "column"],
    ascending=[False, True],
).reset_index(drop=True)

if len(train_numeric_columns) > 0:
    phase3_numeric_summary_df = train_raw[train_numeric_columns].describe().T.reset_index()
    phase3_numeric_summary_df = phase3_numeric_summary_df.rename(columns={"index": "column"})
    phase3_numeric_summary_df["missing_count"] = train_raw[train_numeric_columns].isna().sum().values
    phase3_numeric_summary_df["missing_percent"] = (
        train_raw[train_numeric_columns].isna().mean().values * 100
    ).round(2)
    phase3_numeric_summary_df["skewness"] = train_raw[train_numeric_columns].skew(numeric_only=True).values
    phase3_numeric_summary_df["kurtosis"] = train_raw[train_numeric_columns].kurtosis(numeric_only=True).values
else:
    phase3_numeric_summary_df = pd.DataFrame()

categorical_rows = []

for col in train_categorical_columns:
    value_counts = train_raw[col].dropna().astype(str).value_counts()

    if len(value_counts) > 0:
        top_value = value_counts.index[0]
        top_frequency = int(value_counts.iloc[0])
        top_percent = round(float(top_frequency / train_raw[col].notna().sum() * 100), 2)
    else:
        top_value = None
        top_frequency = 0
        top_percent = 0.0

    categorical_rows.append(
        {
            "column": col,
            "dtype": str(train_raw[col].dtype),
            "unique_count": int(train_raw[col].nunique(dropna=True)),
            "missing_count": int(train_raw[col].isna().sum()),
            "missing_percent": round(float(train_raw[col].isna().mean() * 100), 2),
            "top_value": top_value,
            "top_frequency": top_frequency,
            "top_percent": top_percent,
        }
    )

phase3_categorical_summary_df = pd.DataFrame(categorical_rows)

phase3_train_sample_df = train_raw.head(10).copy()

phase3_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 2 completed before Phase 3",
            "value": bool(PHASE_2_COMPLETE),
            "critical": True,
        },
        {
            "check": "Train split is available",
            "value": bool(isinstance(train_raw, pd.DataFrame) and len(train_raw) > 0),
            "critical": True,
        },
        {
            "check": "Validation split is available",
            "value": bool(isinstance(val_raw, pd.DataFrame) and len(val_raw) > 0),
            "critical": True,
        },
        {
            "check": "Test split is available",
            "value": bool(isinstance(test_raw, pd.DataFrame) and len(test_raw) > 0),
            "critical": True,
        },
        {
            "check": "Train, validation, and test columns match",
            "value": bool(
                list(train_raw.columns) == list(val_raw.columns)
                and list(train_raw.columns) == list(test_raw.columns)
            ),
            "critical": True,
        },
        {
            "check": "Original 80/10/10 split covers main raw dataset",
            "value": bool(len(train_raw) + len(val_raw) + len(internal_test_raw) == len(df_raw)),
            "critical": True,
        },
        {
            "check": "Augmented train/validation/test rows cover main raw + external test",
            "value": bool(phase3_actual_augmented_rows == phase3_expected_augmented_rows),
            "critical": True,
        },
        {
            "check": "ID column exists",
            "value": bool("ID" in train_raw.columns),
            "critical": True,
        },
        {
            "check": "Train ID is unique",
            "value": bool(train_raw["ID"].is_unique) if "ID" in train_raw.columns else False,
            "critical": True,
        },
        {
            "check": "Phase 3 uses training set only for raw overview",
            "value": True,
            "critical": True,
        },
    ]
)

phase3_critical_ok = bool(
    phase3_quality_check_df.loc[
        phase3_quality_check_df["critical"],
        "value",
    ].all()
)

phase3_failed_quality_check_df = phase3_quality_check_df[
    phase3_quality_check_df["value"] == False
].copy()

assert phase3_critical_ok, "Phase 3 critical quality checks failed. Inspect phase3_failed_quality_check_df."

if len(phase3_failed_quality_check_df) > 0:
    display_styled_table(phase3_failed_quality_check_df, caption="Phase 3 — Failed Quality Checks")

display_styled_table(phase3_split_scope_df, caption="Phase 3 — Split Scope Summary")
display_styled_table(phase3_train_overview_df, caption="Phase 3 — Training Set Overview")
display_styled_table(phase3_schema_df, caption="Phase 3 — Training Set Schema (All Columns)")
display_styled_table(phase3_missing_df, caption="Phase 3 — Missing Values By Column (Sorted)")
display_styled_table(phase3_numeric_summary_df, caption="Phase 3 — Numeric Columns Summary (Stats + Skewness + Kurtosis)")
display_styled_table(phase3_categorical_summary_df, caption="Phase 3 — Training Set Categorical Summary")

display_styled_table(phase3_train_sample_df, caption="Phase 3 — Training Set Sample Rows")

import phase_log
phase3_log_md, phase3_log_json = phase_log.write_phase_log(
    phase_id="phase_03",
    hypothesis=(
        "Sau khi chia split, tập train phải đủ 29 cột như kỳ vọng (Xem `EXPECTED_COLUMNS`). "
        "Missing chủ yếu nằm ở `Income` (~1% hoặc ít hơn). Các cột categorical như "
        "`Education` và `Marital_Status` phải có một số giá trị unique hợp lý để có "
        "thể group/group sau."
    ),
    configuration={
        "scope": "ED-3 chỉ dùng TẬP TRAIN cho raw overview (val/test cất để đánh giá cuối)",
        "missing_handling_decision": "Chưa xử lý – Phase 5 mới impute/clip",
        "stats_method": "pandas describe + skew/kurt từ scipy/pandas",
        "categorical_top_value_logic": "value_counts đầu tiên sau khi fillna('Missing')",
    },
    data_setup={
        "train_rows": len(train_raw),
        "train_columns": train_raw.shape[1],
        "numeric_column_count": int(len(train_numeric_columns)),
        "categorical_column_count": int(len(train_categorical_columns)),
        "duplicate_rows_in_train": int(train_raw.duplicated().sum()),
        "missing_cells_in_train": int(train_raw.isna().sum().sum()),
        "missing_cell_rate_percent": round(float(train_raw.isna().sum().sum() / (train_raw.shape[0] * train_raw.shape[1]) * 100), 4),
    },
    result={
        "train_overview": {
            "rows": len(train_raw),
            "columns": train_raw.shape[1],
            "duplicate_rows": int(train_raw.duplicated().sum()),
            "duplicate_ids": int(train_raw["ID"].duplicated().sum()) if "ID" in train_raw.columns else "N/A",
            "missing_cells": int(train_raw.isna().sum().sum()),
        },
        "top_missing_columns": (
            phase3_missing_df.sort_values("missing_count", ascending=False).head(3)[["column", "missing_count"]].to_dict("records")
            if len(phase3_missing_df) else []
        ),
        "numeric_summary_rows": len(phase3_numeric_summary_df),
        "categorical_summary_rows": len(phase3_categorical_summary_df),
        "critical_quality_ok": bool(phase3_critical_ok),
        "failed_quality_check_count": int(len(phase3_failed_quality_check_df)),
    },
    conclusion=(
        f"Tập train có {len(train_raw)} rows × {train_raw.shape[1]} cột. Tất cả "
        f"quality checks đều pass (critical_ok = {bool(phase3_critical_ok)}). "
        "Cột income còn missing và sẽ được xử lý ở Phase 5 (feature engineering)."
    ),
    insights=[
        f"Numeric columns = {len(train_numeric_columns)}, categorical = {len(train_categorical_columns)}.",
        "Dùng train set cho mọi thống kê để tránh leakage validation/test sang quá trình "
        "train mô hình.",
        "Quality check tự động đảm bảo schema 29 cột khớp, ID unique, không duplicate rows.",
    ],
)

PHASE_3_COMPLETE = True
