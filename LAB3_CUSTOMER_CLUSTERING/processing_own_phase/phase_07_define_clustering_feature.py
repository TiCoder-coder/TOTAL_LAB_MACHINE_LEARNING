required_phase5_objects = [
    "PHASE_5_COMPLETE",
    "train_fe",
    "val_fe",
    "test_fe",
    "full_fe",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
]

missing_phase5_objects = [
    name for name in required_phase5_objects
    if name not in globals()
]

assert len(missing_phase5_objects) == 0, (
    "Phase 7 requires Phase 1 to Phase 5 to be loaded first. "
    f"Missing objects: {missing_phase5_objects}. "
    "Run Phase 1 to Phase 5 first using exec(..., globals()) or use %run -i."
)

assert PHASE_5_COMPLETE, "Phase 5 is not complete. Run Phase 5 before Phase 7."


phase6_uses_l1_l2_regularization = (
    "train_fe_regularized" in globals()
    and "val_fe_regularized" in globals()
    and "test_fe_regularized" in globals()
    and "PHASE_5_5_COMPLETE" in globals()
    and bool(PHASE_5_5_COMPLETE)
)

if phase6_uses_l1_l2_regularization:
    train_fe = train_fe_regularized
    val_fe = val_fe_regularized
    test_fe = test_fe_regularized
    print("[Phase 7] Using L1/L2 regularized data from Phase 6 (Elastic Net)")
else:
    print("[Phase 7] Phase 6 not loaded — using original train_fe/val_fe/test_fe")

phase6_start = time.time()

assert isinstance(train_fe, pd.DataFrame), "train_fe must be a pandas DataFrame."
assert isinstance(val_fe, pd.DataFrame), "val_fe must be a pandas DataFrame."
assert isinstance(test_fe, pd.DataFrame), "test_fe must be a pandas DataFrame."
assert isinstance(full_fe, pd.DataFrame), "full_fe must be a pandas DataFrame."

assert len(train_fe) > 0, "train_fe is empty."
assert len(val_fe) > 0, "val_fe is empty."
assert len(test_fe) > 0, "test_fe is empty."

available_numeric_candidates = [
    "Age",
    "Income",
    "Children",
    "Family_Size",
    "Is_Parent",
    "Recency",
    "Customer_Tenure_Days",
    "TotalSpent",
    "TotalPurchases",
    "AvgSpendPerPurchase",
    "WebPurchaseRatio",
    "NumWebVisitsMonth",
    "TotalAcceptedCmp",
]

if "phase4_top4_clustering_features" in globals():
    CLUSTERING_NUMERIC_FEATURES = [
        feature for feature in phase4_top4_clustering_features
        if feature in train_fe.columns
    ][:4]
    if len(CLUSTERING_NUMERIC_FEATURES) == 4:
        CLUSTERING_CATEGORICAL_FEATURES = []
        print("[Phase 7] Using top 4 numeric clustering features from Phase 4 heatmap.")
    else:
        print("[Phase 7] Phase 4 top 4 list exists but some columns are unavailable in train_fe.")
else:
    CLUSTERING_NUMERIC_FEATURES = []
    print("[Phase 7] Phase 4 top 4 not available.")

if len(CLUSTERING_NUMERIC_FEATURES) < 4:
    fallback_features = [
        feature for feature in available_numeric_candidates
        if feature in train_fe.columns and feature not in CLUSTERING_NUMERIC_FEATURES
    ]
    CLUSTERING_NUMERIC_FEATURES.extend(fallback_features[: 4 - len(CLUSTERING_NUMERIC_FEATURES)])
    CLUSTERING_CATEGORICAL_FEATURES = []
    print("[Phase 7] Using available fallback numeric features to reach 4 clustering features.")

assert len(CLUSTERING_NUMERIC_FEATURES) == 4, (
    "Phase 7 must select exactly 4 numeric clustering features. "
    f"Selected: {CLUSTERING_NUMERIC_FEATURES}"
)

CLUSTERING_CATEGORICAL_FEATURES = []
CLUSTERING_FEATURES = CLUSTERING_NUMERIC_FEATURES + CLUSTERING_CATEGORICAL_FEATURES

PROFILING_FEATURES = [
    "ID",
    "Split",
    "Year_Birth",
    "Education",
    "Marital_Status",
    "Education_Group",
    "Marital_Group",
    "Income",
    "Income_Original",
    "Income_Outlier",
    "Age",
    "Age_Raw",
    "Age_Outlier",
    "Dt_Customer",
    "Dt_Customer_Parsed",
    "Customer_Tenure_Days",
    "Recency",
    "Kidhome",
    "Teenhome",
    "Children",
    "Family_Size",
    "Is_Parent",
    "Has_Partner",
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
    "TotalSpent",
    "NumDealsPurchases",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "TotalPurchases",
    "AvgSpendPerPurchase",
    "WebPurchaseRatio",
    "StorePurchaseRatio",
    "CatalogPurchaseRatio",
    "DealsPurchaseRatio",
    "AcceptedCmp1",
    "AcceptedCmp2",
    "AcceptedCmp3",
    "AcceptedCmp4",
    "AcceptedCmp5",
    "TotalAcceptedCmp",
    "AnyAcceptedCmp",
    "Complain",
    "Response",
]

EXCLUDED_FROM_CLUSTERING_FEATURES = [
    "ID",
    "Split",
    "Feature_Engineering_Split",
    "Dt_Customer",
    "Dt_Customer_Parsed",
    "Year_Birth",
    "Age_Raw",
    "Age_Outlier",
    "Income_Original",
    "Income_Outlier",
    "Income_Capped",
    "Customer_Tenure_Days_Raw",
    "Customer_Tenure_Negative",
    "Education",
    "Marital_Status",
    "Kidhome",
    "Teenhome",
    "Has_Partner",
    "Response",
    "Complain",
    "Z_CostContact",
    "Z_Revenue",
]

phase6_required_features = CLUSTERING_FEATURES.copy()

phase6_missing_train_features = [
    col for col in phase6_required_features
    if col not in train_fe.columns
]

phase6_missing_val_features = [
    col for col in phase6_required_features
    if col not in val_fe.columns
]

phase6_missing_test_features = [
    col for col in phase6_required_features
    if col not in test_fe.columns
]

assert len(phase6_missing_train_features) == 0, f"Missing clustering features in train_fe: {phase6_missing_train_features}"
assert len(phase6_missing_val_features) == 0, f"Missing clustering features in val_fe: {phase6_missing_val_features}"
assert len(phase6_missing_test_features) == 0, f"Missing clustering features in test_fe: {phase6_missing_test_features}"

phase6_feature_role_rows = []

for feature in CLUSTERING_NUMERIC_FEATURES:
    phase6_feature_role_rows.append(
        {
            "feature": feature,
            "feature_type": "numeric",
            "role": "clustering_feature",
            "used_for_model_fit": True,
            "used_for_profiling": True,
            "reason": "Numeric customer behavior or demographic feature for distance-based clustering.",
        }
    )

for feature in CLUSTERING_CATEGORICAL_FEATURES:
    phase6_feature_role_rows.append(
        {
            "feature": feature,
            "feature_type": "categorical",
            "role": "clustering_feature",
            "used_for_model_fit": True,
            "used_for_profiling": True,
            "reason": "Grouped categorical customer attribute for segmentation.",
        }
    )

for feature in PROFILING_FEATURES:
    if feature not in CLUSTERING_FEATURES:
        phase6_feature_role_rows.append(
            {
                "feature": feature,
                "feature_type": "profiling_or_report",
                "role": "profiling_feature",
                "used_for_model_fit": False,
                "used_for_profiling": True,
                "reason": "Kept for interpretation, reporting, persona building, and marketing explanation.",
            }
        )

for feature in EXCLUDED_FROM_CLUSTERING_FEATURES:
    if feature not in CLUSTERING_FEATURES and feature not in PROFILING_FEATURES:
        phase6_feature_role_rows.append(
            {
                "feature": feature,
                "feature_type": "excluded",
                "role": "excluded_feature",
                "used_for_model_fit": False,
                "used_for_profiling": False,
                "reason": "Identifier, raw duplicate, leakage-risk field, constant field, or technical intermediate feature.",
            }
        )

phase6_feature_roles_df = (
    pd.DataFrame(phase6_feature_role_rows)
    .drop_duplicates(subset=["feature", "role"])
    .sort_values(by=["used_for_model_fit", "role", "feature"], ascending=[False, True, True])
    .reset_index(drop=True)
)

phase6_clustering_feature_availability_rows = []

for feature in CLUSTERING_FEATURES:
    if feature in CLUSTERING_NUMERIC_FEATURES:
        feature_type = "numeric"
    else:
        feature_type = "categorical"

    phase6_clustering_feature_availability_rows.append(
        {
            "feature": feature,
            "feature_type": feature_type,
            "in_train": bool(feature in train_fe.columns),
            "in_validation": bool(feature in val_fe.columns),
            "in_test": bool(feature in test_fe.columns),
            "train_dtype": str(train_fe[feature].dtype) if feature in train_fe.columns else None,
            "validation_dtype": str(val_fe[feature].dtype) if feature in val_fe.columns else None,
            "test_dtype": str(test_fe[feature].dtype) if feature in test_fe.columns else None,
            "unique_train_values": int(train_fe[feature].nunique(dropna=True)) if feature in train_fe.columns else 0,
        }
    )

phase6_clustering_feature_availability_df = pd.DataFrame(phase6_clustering_feature_availability_rows)

phase6_missing_rows = []

for split_name, split_df in [
    ("Train", train_fe),
    ("Validation", val_fe),
    ("Test", test_fe),
]:
    for feature in CLUSTERING_FEATURES:
        phase6_missing_rows.append(
            {
                "split": split_name,
                "feature": feature,
                "missing_count": int(split_df[feature].isna().sum()),
                "missing_percent": round(float(split_df[feature].isna().mean() * 100), 2),
            }
        )

phase6_clustering_missing_df = pd.DataFrame(phase6_missing_rows)

phase6_numeric_summary_df = (
    train_fe[CLUSTERING_NUMERIC_FEATURES]
    .describe()
    .T
    .reset_index()
    .rename(columns={"index": "feature"})
)

phase6_numeric_summary_df["missing_count"] = train_fe[CLUSTERING_NUMERIC_FEATURES].isna().sum().values
phase6_numeric_summary_df["missing_percent"] = (
    train_fe[CLUSTERING_NUMERIC_FEATURES].isna().mean().values * 100
).round(2)
phase6_numeric_summary_df["skewness"] = train_fe[CLUSTERING_NUMERIC_FEATURES].skew(numeric_only=True).values
phase6_numeric_summary_df["kurtosis"] = train_fe[CLUSTERING_NUMERIC_FEATURES].kurtosis(numeric_only=True).values

phase6_categorical_summary_rows = []

for feature in CLUSTERING_CATEGORICAL_FEATURES:
    value_counts = train_fe[feature].fillna("Missing").astype(str).value_counts()

    if len(value_counts) > 0:
        top_value = value_counts.index[0]
        top_frequency = int(value_counts.iloc[0])
        top_percent = round(float(top_frequency / len(train_fe) * 100), 2)
    else:
        top_value = None
        top_frequency = 0
        top_percent = 0.0

    phase6_categorical_summary_rows.append(
        {
            "feature": feature,
            "missing_count": int(train_fe[feature].isna().sum()),
            "missing_percent": round(float(train_fe[feature].isna().mean() * 100), 2),
            "unique_count": int(train_fe[feature].nunique(dropna=True)),
            "top_value": top_value,
            "top_frequency": top_frequency,
            "top_percent": top_percent,
        }
    )

phase6_categorical_summary_df = pd.DataFrame(phase6_categorical_summary_rows)

phase6_feature_type_summary_df = pd.DataFrame(
    {
        "feature_group": [
            "Numeric clustering features",
            "Categorical clustering features",
            "Total clustering features",
            "Profiling/report features",
            "Excluded/reference features",
        ],
        "feature_count": [
            len(CLUSTERING_NUMERIC_FEATURES),
            len(CLUSTERING_CATEGORICAL_FEATURES),
            len(CLUSTERING_FEATURES),
            len(PROFILING_FEATURES),
            len(EXCLUDED_FROM_CLUSTERING_FEATURES),
        ],
        "usage": [
            "Passed to numeric preprocessing pipeline",
            "Passed to categorical preprocessing pipeline",
            "Used by clustering model after preprocessing",
            "Used after prediction for interpretation and reporting",
            "Not used directly to fit clustering model",
        ],
    }
)

phase6_feature_matrix_shape_df = pd.DataFrame(
    {
        "split": ["Train", "Validation", "Test", "Full"],
        "rows": [
            len(train_fe),
            len(val_fe),
            len(test_fe),
            len(full_fe),
        ],
        "selected_clustering_features": [
            len(CLUSTERING_FEATURES),
            len(CLUSTERING_FEATURES),
            len(CLUSTERING_FEATURES),
            len(CLUSTERING_FEATURES),
        ],
        "numeric_features": [
            len(CLUSTERING_NUMERIC_FEATURES),
            len(CLUSTERING_NUMERIC_FEATURES),
            len(CLUSTERING_NUMERIC_FEATURES),
            len(CLUSTERING_NUMERIC_FEATURES),
        ],
        "categorical_features": [
            len(CLUSTERING_CATEGORICAL_FEATURES),
            len(CLUSTERING_CATEGORICAL_FEATURES),
            len(CLUSTERING_CATEGORICAL_FEATURES),
            len(CLUSTERING_CATEGORICAL_FEATURES),
        ],
    }
)

phase6_train_clustering_preview_df = train_fe[
    ["ID"] + CLUSTERING_FEATURES
].head(10).copy()

phase6_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 5 completed before Phase 7",
            "value": bool(PHASE_5_COMPLETE),
            "critical": True,
        },
        {
            "check": "Exactly 4 numeric clustering features selected",
            "value": bool(len(CLUSTERING_NUMERIC_FEATURES) == 4),
            "critical": True,
        },
        {
            "check": "No categorical clustering features selected in Phase 7",
            "value": bool(len(CLUSTERING_CATEGORICAL_FEATURES) == 0),
            "critical": False,
        },
        {
            "check": "All clustering features exist in train",
            "value": bool(all(col in train_fe.columns for col in CLUSTERING_FEATURES)),
            "critical": True,
        },
        {
            "check": "All clustering features exist in validation",
            "value": bool(all(col in val_fe.columns for col in CLUSTERING_FEATURES)),
            "critical": True,
        },
        {
            "check": "All clustering features exist in test",
            "value": bool(all(col in test_fe.columns for col in CLUSTERING_FEATURES)),
            "critical": True,
        },
        {
            "check": "Numeric and categorical feature lists do not overlap",
            "value": bool(set(CLUSTERING_NUMERIC_FEATURES).isdisjoint(set(CLUSTERING_CATEGORICAL_FEATURES))),
            "critical": True,
        },
        {
            "check": "Clustering feature list has no duplicates",
            "value": bool(len(CLUSTERING_FEATURES) == len(set(CLUSTERING_FEATURES))),
            "critical": True,
        },
        {
            "check": "ID is excluded from clustering features",
            "value": bool("ID" not in CLUSTERING_FEATURES),
            "critical": True,
        },
        {
            "check": "Response is excluded from clustering features",
            "value": bool("Response" not in CLUSTERING_FEATURES),
            "critical": True,
        },
        {
            "check": "Raw date column is excluded from clustering features",
            "value": bool("Dt_Customer" not in CLUSTERING_FEATURES),
            "critical": True,
        },
        {
            "check": "Phase 7 does not fit preprocessing or clustering model",
            "value": True,
            "critical": True,
        },
    ]
)

phase6_critical_ok = bool(
    phase6_quality_check_df.loc[
        phase6_quality_check_df["critical"],
        "value",
    ].all()
)

phase6_failed_quality_check_df = phase6_quality_check_df[
    phase6_quality_check_df["value"] == False
].copy()

assert phase6_critical_ok, "Phase 7 critical quality checks failed. Inspect phase6_failed_quality_check_df."

if len(phase6_failed_quality_check_df) > 0:
    display_styled_table(phase6_failed_quality_check_df, caption="Phase 7 — Failed Quality Checks")

phase6_selected_clustering_features_df = pd.DataFrame(
    [
        {
            "feature": feature,
            "feature_type": "numeric" if feature in CLUSTERING_NUMERIC_FEATURES else "categorical",
        }
        for feature in CLUSTERING_FEATURES
    ]
)

display(Markdown(f"""
### Phase 7 — Official selected clustering feature set
"""))

display_styled_table(phase6_selected_clustering_features_df, caption="Phase 7 — Selected Clustering Features")

display_styled_table(phase6_feature_type_summary_df, caption="Phase 7 — Feature Group Summary")
display_styled_table(phase6_clustering_feature_availability_df, caption="Phase 7 — Clustering Feature Availability")
display_styled_table(phase6_feature_roles_df, caption="Phase 7 — Feature Role Dictionary")
display_styled_table(phase6_feature_matrix_shape_df, caption="Phase 7 — Selected Feature Matrix Shape Before Preprocessing")
display_styled_table(phase6_clustering_missing_df, caption="Phase 7 — Missing Values In Selected Clustering Features")
display_styled_table(phase6_numeric_summary_df, caption="Phase 7 — Numeric Clustering Feature Summary On Train")
display_styled_table(phase6_categorical_summary_df, caption="Phase 7 — Categorical Clustering Feature Summary On Train")
display_styled_table(phase6_train_clustering_preview_df, caption="Phase 7 — Training Clustering Feature Preview")


fig, axes = plt.subplots(2, 1, figsize=(12, 12))

feature_counts = pd.Series(
    {
        "Numeric": len(CLUSTERING_NUMERIC_FEATURES),
        "Categorical": len(CLUSTERING_CATEGORICAL_FEATURES),
    }
)

axes[0].bar(
    feature_counts.index,
    feature_counts.values,
    color=[
        STYLE["blue"],
        STYLE["green"],
    ],
    alpha=0.86,
)

axes[0].set_title("Selected Clustering Feature Types", fontweight="bold")
axes[0].set_xlabel("Feature type")
axes[0].set_ylabel("Number of features")
axes[0].grid(axis="y", alpha=0.25)

for idx, value in enumerate(feature_counts.values):
    axes[0].text(
        idx,
        value,
        f"{int(value)}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

missing_by_feature = (
    phase6_clustering_missing_df
    .groupby("feature", as_index=False)["missing_count"]
    .sum()
    .sort_values("missing_count", ascending=False)
)

axes[1].bar(
    missing_by_feature["feature"],
    missing_by_feature["missing_count"],
    color=STYLE["red"],
    alpha=0.86,
)

axes[1].set_title("Missing Count By Selected Clustering Feature Across Splits", fontweight="bold")
axes[1].set_xlabel("Clustering feature")
axes[1].set_ylabel("Missing count")
axes[1].grid(axis="y", alpha=0.25)

for idx, value in enumerate(missing_by_feature["missing_count"].values):
    axes[1].text(
        idx,
        value,
        f"{int(value)}",
        ha="center",
        va="bottom",
        fontsize=8,
    )

plt.setp(axes[1].get_xticklabels(), rotation=35, ha="right")

plt.tight_layout()
save_current_figure("phase6_clustering_feature_definition_summary.png")
plt.show()

import phase_log
phase6_log_md, phase6_log_json = phase_log.write_phase_log(
    phase_id="phase_07",
    hypothesis=(
        "Hypothesis: Chọn 4 numeric clustering features làm input cho K-Means. "
        "Tất cả features được chọn từ Phase 4 heatmap ranking và Phase 5 feature engineering. "
        "Cần loại bỏ: ID (identifier), raw date, raw duplicate, target-leakage (Response, "
        "Complain), constant fields (Z_CostContact, Z_Revenue)."
    ),
    configuration={
        "numeric_clustering_features": CLUSTERING_NUMERIC_FEATURES,
        "categorical_clustering_features": CLUSTERING_CATEGORICAL_FEATURES,
        "profiling_only_features": PROFILING_FEATURES,
        "explicitly_excluded": EXCLUDED_FROM_CLUSTERING_FEATURES,
        "preprocessing_strategy": {
            "numeric": "SimpleImputer(median) + StandardScaler",
            "categorical": "Not used in the current numeric-only clustering setup",
            "fit_scope": "Train only, transform to all splits",
        },
        "rationale_per_group": {
            "keep_in_model_fit": "Distance-based clustering (K-Means) đang dùng numeric-only features để giữ pipeline gọn và minh bạch",
            "profile_only": "Marketing attributes (Education raw, Marital raw) chỉ dùng để report/sinh persona",
            "excluded": "ID (identifier), Response (target leakage), Date raw fields, intermediate engineering outputs",
        },
    },
    data_setup={
        "input_train_rows": len(train_fe),
        "input_val_rows": len(val_fe),
        "input_test_rows": len(test_fe),
        "total_clustering_feature_count": len(CLUSTERING_FEATURES),
        "numeric_count": len(CLUSTERING_NUMERIC_FEATURES),
        "categorical_count": len(CLUSTERING_CATEGORICAL_FEATURES),
    },
    result={
        "feature_role_summary": [
            {"group": "Numeric clustering features", "count": len(CLUSTERING_NUMERIC_FEATURES)},
            {"group": "Categorical clustering features", "count": len(CLUSTERING_CATEGORICAL_FEATURES)},
            {"group": "Profiling/report features", "count": len(PROFILING_FEATURES)},
            {"group": "Excluded/reference features", "count": len(EXCLUDED_FROM_CLUSTERING_FEATURES)},
        ],
        "feature_matrix_shape": {
            "train": (len(train_fe), len(CLUSTERING_FEATURES)),
            "validation": (len(val_fe), len(CLUSTERING_FEATURES)),
            "test": (len(test_fe), len(CLUSTERING_FEATURES)),
            "full": (len(full_fe), len(CLUSTERING_FEATURES)),
        },
        "missing_values_in_clustering_features": (
            phase6_clustering_missing_df.groupby("feature")["missing_count"].sum().to_dict()
        ),
        "critical_quality_ok": bool(phase6_critical_ok),
    },
    conclusion=(
        f"Đã chốt {len(CLUSTERING_FEATURES)} numeric features cho mô hình. "
        "Tất cả quality checks pass. Phase 7 sẽ preprocess numeric-only input."
    ),
    insights=[
        f"Numeric features: {len(CLUSTERING_NUMERIC_FEATURES)} — chọn tối đa 4 numeric features dựa trên Phase 4 heatmap ranking.",
        "Categorical features: 0 — Phase 7 hiện không sử dụng categorical features để giữ pipeline numeric-only.",
        "Không bao gồm raw Education và raw Marital_Status — chỉ lấy numeric features cho clustering.",
        "Response và Complain là TARGET LEAKAGE RISK trong bài marketing — không đưa vào clustering để tránh bias mô hình.",
        "Phase 8 sẽ chỉ preprocess numeric features bằng median imputation và StandardScaler.",
        "Heatmap-driven reference (Phase 4): Phase 4 EDA đã rank features theo composite score (avg|corr| + std).",
    ],
)


# ============================================================================
# HEATMAP-DRIVEN SELECTION REFERENCE (Phase 4 -> Phase 7)
# ============================================================================

if (
    "phase4_clustering_feature_ranking_df" in globals()
    and isinstance(phase4_clustering_feature_ranking_df, pd.DataFrame)
    and len(phase4_clustering_feature_ranking_df) > 0
):
    phase6_heatmap_driven_top_df = phase4_clustering_feature_ranking_df.copy()
    phase6_heatmap_driven_top_df["in_phase6_selected"] = (
        phase6_heatmap_driven_top_df["feature"].isin(CLUSTERING_NUMERIC_FEATURES)
    )
    phase6_heatmap_driven_top_df["selection_match"] = (
        phase6_heatmap_driven_top_df["in_phase6_selected"].map(
            {True: "kept", False: "excluded"}
        )
    )

    display_styled_table(
        phase6_heatmap_driven_top_df,
        caption=(
            "Phase 7 — Heatmap-driven ranking vs Phase 7 selection "
            "(verify which features are kept/excluded)"
        ),
    )

    phase6_top2_heatmap = phase6_heatmap_driven_top_df.head(2)["feature"].tolist()
    phase6_top3_heatmap = phase6_heatmap_driven_top_df.head(3)["feature"].tolist()

    display(Markdown(f"""
### Heatmap-driven feature selection

**Top-2 features by heatmap composite score**:
{', '.join(f'`{f}`' for f in phase6_top2_heatmap)}

**Top-3 features by heatmap composite score**:
{', '.join(f'`{f}`' for f in phase6_top3_heatmap)}
"""))
else:
    print("[Phase 7] NOTE: Phase 4 heatmap ranking not available - skip reference.")


PHASE_6_COMPLETE = True
