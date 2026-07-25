required = [
    "PHASE_4_COMPLETE",
    "HousingFeatureEngineer",
    "X_train",
    "X_valid",
    "X_test",
    "phase4_correlation_selection_df",
    "phase4_selected_direct_features",
    "phase4_feature_engineering_base_features",
]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 5 requires previous objects first. Missing: {missing}"

try:
    import seaborn as sns
    SNS_AVAILABLE = True
except Exception:
    sns = None
    SNS_AVAILABLE = False


display_section(
    "Phase 5.0 - EDA-to-feature-engineering handoff",
    "Reuse the train-only correlation/meaning audit from Phase 4 as the documented feature-engineering base.",
)
phase5_eda_handoff_df = phase4_correlation_selection_df[
    phase4_correlation_selection_df["selection_status"].isin([
        "selected_direct_seed",
        "feature_engineering_source",
        "context_for_nonlinear_model",
    ])
][
    [
        "feature",
        "correlation_with_target",
        "correlation_direction",
        "selection_status",
        "business_or_engineering_meaning",
        "selection_reason",
    ]
].copy()
display_styled_table(
    phase5_eda_handoff_df,
    caption="Phase 5.0 - Features Carried Forward From Phase 4 EDA",
    max_rows=None,
)

phase5_required_ratio_sources = {
    "median_income",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
}
phase5_missing_ratio_sources = sorted(
    phase5_required_ratio_sources - set(phase4_feature_engineering_base_features)
)
assert not phase5_missing_ratio_sources, (
    "Phase 4 feature-engineering base is missing required ratio sources: "
    f"{phase5_missing_ratio_sources}"
)


display_section(
    "Phase 5.A - Data Cleaning Diagnostics",
    "Phan hien cac van de cua data tren tap train truoc khi them feature moi.",
)

dq_rows = []
for col in X_train.columns:
    s = X_train[col]
    n_missing = int(s.isna().sum())
    pct_missing = float(n_missing / len(X_train) * 100)
    n_unique = int(s.nunique(dropna=True))
    if pd.api.types.is_numeric_dtype(s):
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_outliers = int(((s < lower) | (s > upper)).sum())
        pct_outliers = float(n_outliers / len(s) * 100)
        skewness = float(s.skew()) if s.notna().any() else float("nan")
        dtype_kind = "numeric"
    else:
        n_outliers = 0
        pct_outliers = 0.0
        skewness = float("nan")
        dtype_kind = "categorical"
    dq_rows.append({
        "column": col,
        "dtype": str(s.dtype),
        "kind": dtype_kind,
        "missing_count": n_missing,
        "missing_pct": round(pct_missing, 3),
        "unique_values": n_unique,
        "outliers_count": n_outliers,
        "outliers_pct": round(pct_outliers, 3),
        "skewness": round(skewness, 3) if not np.isnan(skewness) else "-",
    })
dq_df = pd.DataFrame(dq_rows)
display_styled_table(dq_df, caption="Phase 5.A - Data Quality Report (Training Set, Before Clean)", max_rows=None)

total_missing = int(X_train.isna().sum().sum())
total_duplicates = int(X_train.duplicated().sum())
total_outliers = int(dq_df["outliers_count"].sum())
highly_skewed = dq_df[
    dq_df["skewness"].apply(lambda x: isinstance(x, (int, float)) and abs(x) > 1)
]["column"].tolist()

dq_metric_cards_df = pd.DataFrame([
    {"metric": "Total missing cells", "value": f"{total_missing:,}"},
    {"metric": "Duplicate rows", "value": f"{total_duplicates:,}"},
    {"metric": "Total outliers (IQR rule)", "value": f"{total_outliers:,}"},
    {"metric": "Highly skewed cols |skew|>1", "value": f"{len(highly_skewed):,}"},
    {"metric": "Original columns", "value": f"{X_train.shape[1]:,}"},
    {"metric": "Rows", "value": f"{X_train.shape[0]:,}"},
])
display_styled_table(
    dq_metric_cards_df,
    caption="Phase 5.A - Training Set Quality Snapshot",
    max_rows=None,
)

issues = []
if total_missing > 0:
    issues.append(
        f"- {total_missing} missing cells can xu ly boi SimpleImputer (median) o Phase 7."
    )
if total_duplicates > 0:
    issues.append(
        f"- {total_duplicates} dong trung lap (se khong anh huong vi dropna trong pipeline)."
    )
if highly_skewed:
    issues.append(
        f"- Cac cot bi lech manh (skewness > 1): {highly_skewed}. "
        "Se duoc chuan hoa khi clean + feature engineering."
    )
if total_outliers > 0:
    issues.append(
        f"- {total_outliers} outliers phat hien theo IQR rule. "
        "Rat nhieu se duoc giam bang clip trong HousingFeatureEngineer."
    )
if not issues:
    issues.append("- Khong phat hien van de nghiem trong tren tap train.")

display_section(
    "Phase 5.B - Feature Engineering baseline",
    "Ap dung HousingFeatureEngineer: tao 5 ratio features moi va clip outliers "
    "cho cac feature ti le.",
)

feature_engineer = HousingFeatureEngineer()
X_train_fe = feature_engineer.fit_transform(X_train)
X_valid_fe = feature_engineer.transform(X_valid)
X_test_fe = feature_engineer.transform(X_test)

numeric_cols_fe = X_train_fe.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols_fe = X_train_fe.select_dtypes(exclude=[np.number]).columns.tolist()

numeric_imputer = SimpleImputer(strategy="median")
categorical_imputer = SimpleImputer(strategy="most_frequent") if categorical_cols_fe else None

if numeric_cols_fe:
    X_train_fe_num = pd.DataFrame(
        numeric_imputer.fit_transform(X_train_fe[numeric_cols_fe]),
        columns=numeric_cols_fe, index=X_train_fe.index,
    )
    X_valid_fe_num = pd.DataFrame(
        numeric_imputer.transform(X_valid_fe[numeric_cols_fe]),
        columns=numeric_cols_fe, index=X_valid_fe.index,
    )
    X_test_fe_num = pd.DataFrame(
        numeric_imputer.transform(X_test_fe[numeric_cols_fe]),
        columns=numeric_cols_fe, index=X_test_fe.index,
    )
else:
    X_train_fe_num = pd.DataFrame(index=X_train_fe.index)
    X_valid_fe_num = pd.DataFrame(index=X_valid_fe.index)
    X_test_fe_num = pd.DataFrame(index=X_test_fe.index)

if categorical_cols_fe and categorical_imputer is not None:
    X_train_fe_cat = pd.DataFrame(
        categorical_imputer.fit_transform(X_train_fe[categorical_cols_fe]),
        columns=categorical_cols_fe, index=X_train_fe.index,
    )
    X_valid_fe_cat = pd.DataFrame(
        categorical_imputer.transform(X_valid_fe[categorical_cols_fe]),
        columns=categorical_cols_fe, index=X_valid_fe.index,
    )
    X_test_fe_cat = pd.DataFrame(
        categorical_imputer.transform(X_test_fe[categorical_cols_fe]),
        columns=categorical_cols_fe, index=X_test_fe.index,
    )
else:
    X_train_fe_cat = pd.DataFrame(index=X_train_fe.index)
    X_valid_fe_cat = pd.DataFrame(index=X_valid_fe.index)
    X_test_fe_cat = pd.DataFrame(index=X_test_fe.index)

X_train_fe_imputed = pd.concat([X_train_fe_num, X_train_fe_cat], axis=1)
X_valid_fe_imputed = pd.concat([X_valid_fe_num, X_valid_fe_cat], axis=1)
X_test_fe_imputed = pd.concat([X_test_fe_num, X_test_fe_cat], axis=1)

engineered_features = [col for col in X_train_fe.columns if col not in X_train.columns]
feature_dictionary_df = pd.DataFrame([
    {"feature": "rooms_per_household", "source": "total_rooms / households", "purpose": "Housing density and home size signal."},
    {"feature": "bedrooms_per_room", "source": "total_bedrooms / total_rooms", "purpose": "Room composition signal; often useful for house quality."},
    {"feature": "population_per_household", "source": "population / households", "purpose": "Crowding signal for neighborhood-level housing."},
    {"feature": "bedrooms_per_household", "source": "total_bedrooms / households", "purpose": "Bedroom capacity per household, capped to reduce extreme outliers."},
    {"feature": "income_per_room", "source": "median_income / rooms_per_household", "purpose": "Income normalized by approximate home size."},
])
display_styled_table(feature_dictionary_df, caption="Phase 5.B - Engineered Feature Baseline Dictionary", max_rows=None)

feature_summary_df = pd.DataFrame([
    {"item": "Original feature columns", "value": X_train.shape[1]},
    {"item": "Engineered feature columns", "value": len(engineered_features)},
    {"item": "Total columns after feature engineering", "value": X_train_fe.shape[1]},
    {"item": "Train shape after feature engineering", "value": str(X_train_fe.shape)},
    {"item": "Validation shape after feature engineering", "value": str(X_valid_fe.shape)},
    {"item": "Test shape after feature engineering", "value": str(X_test_fe.shape)},
])
display_styled_table(feature_summary_df, caption="Phase 5.B - Feature Engineering Baseline Output Check")

display_styled_table(
    X_train_fe.head(8),
    caption="Phase 5.B - Training Features Baseline Preview After Engineering",
    max_rows=8,
)

display_section(
    "Phase 5.C - Before vs After Comparison",
    "So sanh data truoc va sau clean/feature engineering bang bang + bieu do.",
)

before_desc = (
    X_train.select_dtypes(include=[np.number]).describe().T.reset_index()
    .rename(columns={"index": "feature"})
)
before_desc["stage"] = "Before"
after_desc = (
    X_train_fe.select_dtypes(include=[np.number]).describe().T.reset_index()
    .rename(columns={"index": "feature"})
)
after_desc["stage"] = "After"
combined_desc = pd.concat([before_desc, after_desc], ignore_index=True)
display_styled_table(
    combined_desc,
    caption="Phase 5.C - Numeric describe(): Before vs After",
    max_rows=None,
)

missing_before = X_train.isna().sum()
missing_after_fe = X_train_fe.isna().sum()
missing_after_imp = X_train_fe_imputed.isna().sum()

missing_compare = pd.DataFrame({
    "column": (
        list(missing_before.index)
        + list(missing_after_fe.index)
        + list(missing_after_imp.index)
    ),
    "missing_count": (
        list(missing_before.values)
        + list(missing_after_fe.values)
        + list(missing_after_imp.values)
    ),
    "stage": (
        ["1. Raw"] * len(missing_before)
        + ["2. After FE"] * len(missing_after_fe)
        + ["3. After Impute"] * len(missing_after_imp)
    ),
})
pivot_missing = (
    missing_compare.pivot(index="column", columns="stage", values="missing_count")
    .fillna(0)
)
stages = [c for c in ["1. Raw", "2. After FE", "3. After Impute"] if c in pivot_missing.columns]
stage_colors = ["#D95F02", "#7570B3", "#1B9E77"]

fig, ax = plt.subplots(figsize=(12, 5.5))
x = np.arange(len(pivot_missing.index))
n_stages = len(stages)
width = 0.8 / max(n_stages, 1)
for i, stage in enumerate(stages):
    ax.bar(
        x + (i - (n_stages - 1) / 2) * width,
        pivot_missing[stage],
        width,
        label=stage,
        color=stage_colors[i],
        alpha=0.85,
    )
ax.set_xticks(x)
ax.set_xticklabels(pivot_missing.index, rotation=35, ha="right")
ax.set_ylabel("Missing cell count")
ax.set_title("Phase 5.C - Missing Values: Raw vs After FE vs After Impute", fontweight="bold")
ax.legend()
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
save_current_figure("phase5_missing_before_vs_after.png", FIGURE_DIR)
plt.show()


def iqr_outlier_count(series: pd.Series) -> int:
    s = series.dropna()
    if s.empty or not pd.api.types.is_numeric_dtype(s):
        return 0
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())


out_before_rows = [
    (c, iqr_outlier_count(X_train[c]))
    for c in X_train.select_dtypes(include=[np.number]).columns
]
out_after_rows = [
    (c, iqr_outlier_count(X_train_fe[c]))
    for c in X_train_fe.select_dtypes(include=[np.number]).columns
]
out_compare = pd.DataFrame({
    "column": [c for c, _ in out_before_rows],
    "outliers_before": [n for _, n in out_before_rows],
})
after_map = dict(out_after_rows)
out_compare["outliers_after"] = (
    out_compare["column"].map(after_map).fillna(0).astype(int)
)
display_styled_table(
    out_compare,
    caption="Phase 5.C - Outliers Count (IQR 1.5x rule): Before vs After",
    max_rows=None,
)

fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(out_compare))
width = 0.38
ax.bar(
    x - width / 2,
    out_compare["outliers_before"],
    width,
    label="Before clean",
    color="#D95F02",
    alpha=0.85,
)
ax.bar(
    x + width / 2,
    out_compare["outliers_after"],
    width,
    label="After clean",
    color="#1B9E77",
    alpha=0.85,
)
ax.set_xticks(x)
ax.set_xticklabels(out_compare["column"], rotation=35, ha="right")
ax.set_ylabel("Outlier count (IQR 1.5x)")
ax.set_title("Phase 5.C - Outliers Count: Before vs After Clean", fontweight="bold")
ax.legend()
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
save_current_figure("phase5_outliers_before_vs_after.png", FIGURE_DIR)
plt.show()


overlay_features = []
if "median_income" in X_train.columns and "median_income" in X_train_fe.columns:
    overlay_features.append("median_income")
if any(c.startswith("rooms_per_household") for c in X_train_fe.columns):
    rph_col = [c for c in X_train_fe.columns if c.startswith("rooms_per_household")][0]
    overlay_features.append(rph_col)

for feat in overlay_features:
    fig, ax = plt.subplots(figsize=(10, 5))
    if feat in X_train.columns:
        before_vals = X_train[feat].dropna()
        ax.hist(
            before_vals,
            bins=40,
            alpha=0.45,
            color="#D95F02",
            label=f"Before (n={len(before_vals):,}, mean={before_vals.mean():.3f})",
            density=True,
            edgecolor="white",
        )
    after_vals = X_train_fe[feat].dropna()
    ax.hist(
        after_vals,
        bins=40,
        alpha=0.45,
        color="#1B9E77",
        label=f"After (n={len(after_vals):,}, mean={after_vals.mean():.3f})",
        density=True,
        edgecolor="white",
    )
    ax.set_title(f"Phase 5.C - Distribution Overlay: {feat}", fontweight="bold")
    ax.set_xlabel(feat)
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    save_current_figure(f"phase5_dist_overlay_{feat}.png", FIGURE_DIR)
    plt.show()


# ----- Cleanup effectiveness summary -----
cleanup_summary_df = pd.DataFrame([
    {
        "item": "Missing cells: raw -> after FE -> after impute",
        "value": (
            f"{int(X_train.isna().sum().sum()):,} -> "
            f"{int(X_train_fe.isna().sum().sum()):,} -> "
            f"{int(X_train_fe_imputed.isna().sum().sum()):,}"
        ),
    },
    {
        "item": "Total outliers (IQR 1.5x): raw -> after FE + clip",
        "value": f"{int(out_compare['outliers_before'].sum()):,} -> {int(out_compare['outliers_after'].sum()):,}",
    },
    {
        "item": "Numeric columns: raw -> after FE",
        "value": f"{X_train.select_dtypes(include=[np.number]).shape[1]} -> {X_train_fe.select_dtypes(include=[np.number]).shape[1]}",
    },
    {
        "item": "Total columns: raw -> after FE",
        "value": f"{X_train.shape[1]} -> {X_train_fe.shape[1]}",
    },
    {"item": "Engineered feature count", "value": len(engineered_features)},
    {
        "item": "Numeric / categorical columns after FE",
        "value": f"{len(numeric_cols_fe)} / {len(categorical_cols_fe)}",
    },
    {
        "item": "Impute strategy (numeric / categorical)",
        "value": "median / most_frequent",
    },
])
display_styled_table(
    cleanup_summary_df,
    caption="Phase 5.C - Cleanup Effectiveness Summary",
    max_rows=None,
)


PHASE_5_COMPLETE = True
