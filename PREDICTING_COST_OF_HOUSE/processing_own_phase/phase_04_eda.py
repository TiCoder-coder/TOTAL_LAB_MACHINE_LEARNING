required = [
    "PHASE_3_COMPLETE",
    "train_df",
    "X_train",
    "TARGET",
    "RANDOM_STATE",
    "FIGURE_DIR",
    "STYLE",
    "display_section",
    "display_info_box",
    "display_styled_table",
    "save_current_figure",
    "plot_hist",
    "plot_correlation_heatmap_with_distributions",
]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 4 requires previous objects first. Missing: {missing}"

numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()


display_section(
    "Phase 4.A - Training-only descriptive analysis",
    "Quartiles, dtypes and semantic feature types are computed on train only.",
)

eda_quality_df = pd.DataFrame([
    {"item": "Training rows", "value": len(train_df)},
    {"item": "Training columns", "value": train_df.shape[1]},
    {"item": "Numeric feature columns", "value": len(numeric_cols)},
    {"item": "Categorical feature columns", "value": len(categorical_cols)},
    {"item": "Total missing cells", "value": int(train_df.isna().sum().sum())},
    {"item": "Duplicated rows", "value": int(train_df.duplicated().sum())},
])
display_styled_table(
    eda_quality_df,
    caption="Phase 4 - Training Set Data Quality Snapshot",
    max_rows=None,
)

missing_df = train_df.isna().sum().reset_index()
missing_df.columns = ["column", "missing_count"]
missing_df["missing_pct"] = (missing_df["missing_count"] / len(train_df) * 100).round(3)
missing_df = missing_df[missing_df["missing_count"] > 0].sort_values("missing_count", ascending=False)
if missing_df.empty:
    missing_df = pd.DataFrame([
        {"column": "No missing values", "missing_count": 0, "missing_pct": 0.0}
    ])
display_styled_table(
    missing_df,
    caption="Phase 4 - Missing Values On Training Set",
    max_rows=None,
)


phase4_semantic_type_overrides = {
    "longitude": ("continuous", "Geographic coordinate; continuous location signal."),
    "latitude": ("continuous", "Geographic coordinate; continuous location signal."),
    "housing_median_age": ("discrete", "Median age recorded in whole-year steps."),
    "total_rooms": ("discrete", "Count of rooms in a census block."),
    "total_bedrooms": ("discrete", "Count of bedrooms in a census block."),
    "population": ("discrete", "Count of residents in a census block."),
    "households": ("discrete", "Count of households in a census block."),
    "median_income": ("continuous", "Continuous socioeconomic signal."),
    TARGET: ("continuous", "Continuous regression target with a visible upper cap."),
}


def phase4_infer_semantic_type(column_name, series):
    if column_name in phase4_semantic_type_overrides:
        return phase4_semantic_type_overrides[column_name]

    if not pd.api.types.is_numeric_dtype(series):
        return "categorical", "Non-numeric labels represented as categories."

    numeric_values = pd.to_numeric(series, errors="coerce").dropna()
    n_unique = int(numeric_values.nunique())
    if n_unique <= 2:
        return "categorical", "Binary numeric code treated as a category."

    is_integer_like = bool(
        len(numeric_values) > 0
        and np.allclose(numeric_values.to_numpy(), np.round(numeric_values.to_numpy()))
    )
    if is_integer_like and n_unique <= max(60, int(np.sqrt(max(len(series), 1)))):
        return "discrete", "Integer-valued measurement with a limited number of levels."

    return "continuous", "Numeric measurement modeled on a continuous scale."


phase4_feature_type_rows = []
for column in train_df.columns:
    series = train_df[column]
    semantic_type, type_reason = phase4_infer_semantic_type(column, series)
    phase4_feature_type_rows.append({
        "column": column,
        "pandas_dtype": str(series.dtype),
        "semantic_type": semantic_type,
        "model_role": "target" if column == TARGET else "feature",
        "non_null_count": int(series.notna().sum()),
        "missing_count": int(series.isna().sum()),
        "unique_values": int(series.nunique(dropna=True)),
        "type_reason": type_reason,
    })

phase4_feature_type_df = pd.DataFrame(phase4_feature_type_rows)
display_styled_table(
    phase4_feature_type_df,
    caption="Phase 4 - Dtype And Semantic Feature Type Classification",
    max_rows=None,
)

numeric_description_source = train_df.select_dtypes(include=[np.number])
phase4_numeric_description_df = (
    numeric_description_source
    .describe(percentiles=[0.25, 0.50, 0.75])
    .T
    .reset_index()
    .rename(columns={
        "index": "feature",
        "25%": "q1_25_percent",
        "50%": "median_50_percent",
        "75%": "q3_75_percent",
    })
)
phase4_numeric_description_df["iqr"] = (
    phase4_numeric_description_df["q3_75_percent"]
    - phase4_numeric_description_df["q1_25_percent"]
)
phase4_numeric_description_df["missing_count"] = phase4_numeric_description_df["feature"].map(
    train_df.isna().sum().to_dict()
)
phase4_numeric_description_df["unique_values"] = phase4_numeric_description_df["feature"].map(
    train_df.nunique(dropna=True).to_dict()
)
phase4_numeric_description_df["skewness"] = phase4_numeric_description_df["feature"].map(
    numeric_description_source.skew(numeric_only=True).to_dict()
)
phase4_numeric_description_df = phase4_numeric_description_df[
    [
        "feature",
        "count",
        "mean",
        "std",
        "min",
        "q1_25_percent",
        "median_50_percent",
        "q3_75_percent",
        "max",
        "iqr",
        "skewness",
        "missing_count",
        "unique_values",
    ]
]
display_styled_table(
    phase4_numeric_description_df,
    caption="Phase 4 - Numeric Description And Quartile Table (Train Only)",
    max_rows=None,
)

phase4_categorical_description_rows = []
for column in categorical_cols:
    counts = train_df[column].value_counts(dropna=False)
    phase4_categorical_description_rows.append({
        "feature": column,
        "count": int(train_df[column].notna().sum()),
        "missing_count": int(train_df[column].isna().sum()),
        "unique_values": int(train_df[column].nunique(dropna=True)),
        "top_category": counts.index[0] if len(counts) else None,
        "top_frequency": int(counts.iloc[0]) if len(counts) else 0,
        "top_percent": float(counts.iloc[0] / len(train_df) * 100) if len(counts) else np.nan,
    })
phase4_categorical_description_df = pd.DataFrame(phase4_categorical_description_rows)
if not phase4_categorical_description_df.empty:
    display_styled_table(
        phase4_categorical_description_df,
        caption="Phase 4 - Categorical Description Table (Train Only)",
        max_rows=None,
    )

target_stats_df = (
    train_df[TARGET]
    .describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    .reset_index()
)
target_stats_df.columns = ["statistic", "value"]
display_styled_table(
    target_stats_df,
    caption="Phase 4 - Target Distribution Statistics",
    max_rows=None,
)

plot_hist(
    train_df[TARGET],
    "Phase 4 - Target Distribution: median_house_value",
    TARGET,
    color=STYLE["blue"],
    figure_dir=FIGURE_DIR,
    save_name="phase4_target_distribution.png",
)
plot_hist(
    np.log1p(train_df[TARGET]),
    "Phase 4 - Log Target Distribution: log1p(median_house_value)",
    f"log1p({TARGET})",
    color="#2a9d8f",
    figure_dir=FIGURE_DIR,
    save_name="phase4_log_target_distribution.png",
)

for column in categorical_cols:
    category_df = train_df[column].value_counts(dropna=False).reset_index()
    category_df.columns = [column, "count"]
    category_df["percent"] = (category_df["count"] / len(train_df) * 100).round(3)
    display_styled_table(
        category_df,
        caption=f"Phase 4 - Category Distribution: {column}",
        max_rows=None,
    )


display_section(
    "Phase 4.B - Correlation diagnostics and feature-engineering seeds",
    "Select meaningful positive/negative signals while avoiding near-duplicate raw features.",
)

corr_columns = numeric_cols + [TARGET]
correlation_matrix = plot_correlation_heatmap_with_distributions(
    train_df,
    corr_columns,
    title="Phase 4 - Training Set Correlation Heatmap For Raw Housing Features",
    figure_dir=FIGURE_DIR,
    heatmap_save_name="phase4_correlation_heatmap_annotated.png",
    distribution_save_name="phase4_correlation_hist_kde_grid.png",
    distribution_ncols=2,
)

phase4_corr_with_target_df = (
    correlation_matrix[TARGET]
    .drop(TARGET)
    .sort_values(key=lambda series: series.abs(), ascending=False)
    .reset_index()
)
phase4_corr_with_target_df.columns = ["feature", "correlation_with_target"]
phase4_corr_with_target_df["abs_correlation"] = phase4_corr_with_target_df[
    "correlation_with_target"
].abs()
phase4_corr_with_target_df["correlation_direction"] = np.where(
    phase4_corr_with_target_df["correlation_with_target"] >= 0,
    "positive",
    "negative",
)
corr_with_target_df = phase4_corr_with_target_df.copy()
display_styled_table(
    phase4_corr_with_target_df,
    caption="Phase 4 - Raw Numeric Correlation With Target",
    max_rows=None,
)

phase4_feature_meaning = {
    "median_income": "Purchasing-power signal; also numerator for income-per-room engineering.",
    "housing_median_age": "Neighborhood maturity and housing-stock age.",
    "total_rooms": "Block-scale housing supply; numerator for rooms-per-household.",
    "total_bedrooms": "Room composition; source for bedroom ratios.",
    "population": "Crowding source for population-per-household.",
    "households": "Exposure/denominator for household-normalized ratio features.",
    "latitude": "North-south geospatial signal for California market structure.",
    "longitude": "East-west/coastal geospatial signal; strongly paired with latitude.",
}
phase4_ratio_source_features = {
    "median_income",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
}
phase4_context_features = {"latitude", "longitude", "housing_median_age"}

PHASE4_MIN_ABS_TARGET_CORRELATION = 0.03
PHASE4_MAX_ABS_TARGET_CORRELATION = 0.85
PHASE4_MAX_PAIRWISE_REDUNDANCY = 0.90
PHASE4_MAX_DIRECT_SEEDS = 6

phase4_selected_direct_features = []
phase4_correlation_selection_rows = []
feature_corr_matrix = correlation_matrix.loc[numeric_cols, numeric_cols]

for row in phase4_corr_with_target_df.itertuples(index=False):
    feature = str(row.feature)
    correlation = float(row.correlation_with_target)
    abs_correlation = abs(correlation)
    meaning = phase4_feature_meaning.get(
        feature,
        "No project-specific business meaning documented.",
    )
    is_meaningful = feature in phase4_feature_meaning
    within_target_band = bool(
        PHASE4_MIN_ABS_TARGET_CORRELATION
        <= abs_correlation
        <= PHASE4_MAX_ABS_TARGET_CORRELATION
    )

    if phase4_selected_direct_features:
        selected_correlations = feature_corr_matrix.loc[
            feature,
            phase4_selected_direct_features,
        ].abs()
        max_pairwise_corr = float(selected_correlations.max())
        most_redundant_with = str(selected_correlations.idxmax())
    else:
        max_pairwise_corr = 0.0
        most_redundant_with = "None"

    passes_redundancy = max_pairwise_corr <= PHASE4_MAX_PAIRWISE_REDUNDANCY
    can_select_directly = bool(
        is_meaningful
        and within_target_band
        and passes_redundancy
        and len(phase4_selected_direct_features) < PHASE4_MAX_DIRECT_SEEDS
    )

    if can_select_directly:
        phase4_selected_direct_features.append(feature)
        selection_status = "selected_direct_seed"
        selection_reason = (
            "Meaningful target signal inside the accepted correlation band and "
            "not near-duplicate of a stronger selected feature."
        )
    elif feature in phase4_ratio_source_features:
        selection_status = "feature_engineering_source"
        if not within_target_band:
            selection_reason = (
                "Weak marginal target correlation, but retained as a meaningful numerator/denominator "
                "for ratio engineering."
            )
        else:
            selection_reason = (
                f"Not used as an additional direct seed because |corr|={max_pairwise_corr:.3f} "
                f"with {most_redundant_with}; retained as a ratio source."
            )
    elif feature in phase4_context_features:
        selection_status = "context_for_nonlinear_model"
        selection_reason = (
            f"Meaningful context retained for nonlinear modeling; direct linear-style seed avoided "
            f"because maximum pairwise |corr|={max_pairwise_corr:.3f}."
        )
    else:
        selection_status = "not_selected"
        selection_reason = "Does not pass the target-correlation and documented-meaning criteria."

    semantic_match = phase4_feature_type_df.loc[
        phase4_feature_type_df["column"] == feature,
        "semantic_type",
    ]
    semantic_type = semantic_match.iloc[0] if len(semantic_match) else "unknown"

    phase4_correlation_selection_rows.append({
        "feature": feature,
        "semantic_type": semantic_type,
        "correlation_with_target": correlation,
        "correlation_direction": "positive" if correlation >= 0 else "negative",
        "abs_correlation": abs_correlation,
        "max_abs_corr_with_selected": max_pairwise_corr,
        "most_redundant_with": most_redundant_with,
        "selection_status": selection_status,
        "business_or_engineering_meaning": meaning,
        "selection_reason": selection_reason,
    })

phase4_correlation_selection_df = pd.DataFrame(phase4_correlation_selection_rows)
phase4_feature_engineering_source_features = [
    feature
    for feature in numeric_cols
    if feature in phase4_ratio_source_features
]
phase4_feature_engineering_base_features = list(dict.fromkeys(
    phase4_selected_direct_features
    + phase4_feature_engineering_source_features
    + [feature for feature in numeric_cols if feature in phase4_context_features]
))

assert phase4_selected_direct_features, "Phase 4 did not select any direct correlation seed."
assert any(
    phase4_correlation_selection_df["correlation_direction"] == "positive"
), "Phase 4 correlation table has no positive feature."
assert any(
    phase4_correlation_selection_df["correlation_direction"] == "negative"
), "Phase 4 correlation table has no negative feature."

display_styled_table(
    phase4_correlation_selection_df,
    caption="Phase 4 - Correlation-Aware Feature Engineering Base Selection",
    max_rows=None,
)

phase4_selected_feature_summary_df = pd.DataFrame([
    {
        "selection_group": "Direct EDA seeds",
        "features": ", ".join(phase4_selected_direct_features),
        "purpose": "Meaningful non-extreme target signal with pairwise redundancy control.",
    },
    {
        "selection_group": "Ratio source features",
        "features": ", ".join(phase4_feature_engineering_source_features),
        "purpose": "Raw counts retained to build normalized household/room/crowding features.",
    },
    {
        "selection_group": "Full FE base contract",
        "features": ", ".join(phase4_feature_engineering_base_features),
        "purpose": "Auditable train-only handoff from Phase 4 to Phase 5.",
    },
])
display_styled_table(
    phase4_selected_feature_summary_df,
    caption="Phase 4 - Selected Feature Groups For Phase 5",
    max_rows=None,
)
display_info_box(
    "Phase 4 feature-selection interpretation",
    [
        f"Direct seeds: {', '.join(phase4_selected_direct_features)}.",
        "Highly correlated count features are not all promoted as direct seeds; they remain available for ratios.",
        "Correlation is a screening diagnostic, not proof of causality and not the final Phase 6 model selection.",
    ],
    color="green",
)


display_section(
    "Phase 4.C - Top-correlation pair diagnostics",
    "Scatter fits, 2D density and a normalized target-cap-aware quadratic overlay.",
)

phase4_top_correlation_feature = str(phase4_corr_with_target_df.iloc[0]["feature"])
phase4_top_pair_df = train_df[[phase4_top_correlation_feature, TARGET]].copy()
phase4_top_pair_df[phase4_top_correlation_feature] = pd.to_numeric(
    phase4_top_pair_df[phase4_top_correlation_feature],
    errors="coerce",
)
phase4_top_pair_df[TARGET] = pd.to_numeric(phase4_top_pair_df[TARGET], errors="coerce")
phase4_top_pair_df = phase4_top_pair_df.replace([np.inf, -np.inf], np.nan).dropna()

assert len(phase4_top_pair_df) >= 100, "Not enough finite rows for top-correlation pair plots."
assert phase4_top_pair_df[phase4_top_correlation_feature].nunique() >= 3, (
    "Top-correlation feature needs at least three unique values for a quadratic fit."
)

phase4_top_x = phase4_top_pair_df[phase4_top_correlation_feature].to_numpy(dtype=float)
phase4_top_y = phase4_top_pair_df[TARGET].to_numpy(dtype=float)
phase4_linear_coefficients = np.polyfit(phase4_top_x, phase4_top_y, deg=1)
phase4_quadratic_coefficients = np.polyfit(phase4_top_x, phase4_top_y, deg=2)

phase4_x_grid = np.linspace(
    float(np.quantile(phase4_top_x, 0.01)),
    float(np.quantile(phase4_top_x, 0.99)),
    300,
)
phase4_linear_grid_prediction = np.polyval(phase4_linear_coefficients, phase4_x_grid)
phase4_quadratic_grid_prediction = np.polyval(phase4_quadratic_coefficients, phase4_x_grid)


def phase4_curve_r2(y_true, y_pred):
    residual_sum = float(np.sum((y_true - y_pred) ** 2))
    total_sum = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1 - residual_sum / total_sum) if total_sum > 0 else np.nan


phase4_linear_fitted = np.polyval(phase4_linear_coefficients, phase4_top_x)
phase4_quadratic_fitted = np.polyval(phase4_quadratic_coefficients, phase4_top_x)
phase4_linear_r2 = phase4_curve_r2(phase4_top_y, phase4_linear_fitted)
phase4_quadratic_r2 = phase4_curve_r2(phase4_top_y, phase4_quadratic_fitted)

phase4_plot_sample = phase4_top_pair_df.sample(
    n=min(5000, len(phase4_top_pair_df)),
    random_state=RANDOM_STATE,
)

fig, ax = plt.subplots(figsize=(11, 6.5))
ax.scatter(
    phase4_plot_sample[phase4_top_correlation_feature],
    phase4_plot_sample[TARGET],
    s=16,
    alpha=0.18,
    color=STYLE["blue"],
    edgecolors="none",
    label="Training observations",
)
ax.plot(
    phase4_x_grid,
    phase4_linear_grid_prediction,
    color=STYLE["red"],
    linewidth=2.4,
    label=f"Linear fit (R2={phase4_linear_r2:.3f})",
)
ax.plot(
    phase4_x_grid,
    phase4_quadratic_grid_prediction,
    color=STYLE["green"],
    linewidth=2.4,
    label=f"Quadratic fit (R2={phase4_quadratic_r2:.3f})",
)
ax.set_title(
    f"Phase 4 - Top Correlation Pair: {phase4_top_correlation_feature} vs {TARGET}",
    fontweight="bold",
)
ax.set_xlabel(phase4_top_correlation_feature)
ax.set_ylabel(TARGET)
ax.legend()
ax.grid(alpha=0.25)
plt.tight_layout()
phase4_top_pair_scatter_path = save_current_figure(
    "phase4_top_correlation_scatter_linear_quadratic.png",
    FIGURE_DIR,
)
plt.show()

fig, ax = plt.subplots(figsize=(11, 6.5))
hexbin = ax.hexbin(
    phase4_top_pair_df[phase4_top_correlation_feature],
    phase4_top_pair_df[TARGET],
    gridsize=55,
    mincnt=1,
    bins="log",
    cmap="viridis",
)
ax.plot(
    phase4_x_grid,
    phase4_quadratic_grid_prediction,
    color="white",
    linewidth=2.2,
    label="Quadratic trend",
)
colorbar = fig.colorbar(hexbin, ax=ax)
colorbar.set_label("log10(count + 1) per hexagon")
ax.set_title(
    f"Phase 4 - Hexbin 2D Density: {phase4_top_correlation_feature} vs {TARGET}",
    fontweight="bold",
)
ax.set_xlabel(phase4_top_correlation_feature)
ax.set_ylabel(TARGET)
ax.legend()
ax.grid(alpha=0.18)
plt.tight_layout()
phase4_top_pair_hexbin_path = save_current_figure(
    "phase4_top_correlation_hexbin_density.png",
    FIGURE_DIR,
)
plt.show()

phase4_target_cap = float(np.nanmax(phase4_top_y))
phase4_target_cap_tolerance = max(abs(phase4_target_cap) * 1e-9, 1e-9)
phase4_cap_mask = np.isclose(
    phase4_top_y,
    phase4_target_cap,
    rtol=0.0,
    atol=phase4_target_cap_tolerance,
)
phase4_uncapped_mask = ~phase4_cap_mask
phase4_cap_count = int(phase4_cap_mask.sum())
phase4_cap_percent = float(phase4_cap_count / len(phase4_top_y) * 100)

phase4_x_norm_low = float(np.quantile(phase4_top_x, 0.01))
phase4_x_norm_high = float(np.quantile(phase4_top_x, 0.99))
phase4_y_norm_low = float(np.nanmin(phase4_top_y))
phase4_x_norm_scale = max(phase4_x_norm_high - phase4_x_norm_low, 1e-12)
phase4_y_norm_scale = max(phase4_target_cap - phase4_y_norm_low, 1e-12)
phase4_top_x_normalized = np.clip(
    (phase4_top_x - phase4_x_norm_low) / phase4_x_norm_scale,
    0.0,
    1.0,
)
phase4_top_y_normalized = np.clip(
    (phase4_top_y - phase4_y_norm_low) / phase4_y_norm_scale,
    0.0,
    1.0,
)

phase4_normalized_quadratic_all = np.polyfit(
    phase4_top_x_normalized,
    phase4_top_y_normalized,
    deg=2,
)
if int(phase4_uncapped_mask.sum()) >= 3:
    phase4_normalized_quadratic_uncapped = np.polyfit(
        phase4_top_x_normalized[phase4_uncapped_mask],
        phase4_top_y_normalized[phase4_uncapped_mask],
        deg=2,
    )
else:
    phase4_normalized_quadratic_uncapped = phase4_normalized_quadratic_all.copy()

phase4_normalized_grid = np.linspace(0.0, 1.0, 300)
phase4_normalized_prediction_all = np.polyval(
    phase4_normalized_quadratic_all,
    phase4_normalized_grid,
)
phase4_normalized_prediction_uncapped = np.polyval(
    phase4_normalized_quadratic_uncapped,
    phase4_normalized_grid,
)

phase4_normalized_sample_rng = np.random.default_rng(RANDOM_STATE)
phase4_normalized_sample_indices = phase4_normalized_sample_rng.choice(
    len(phase4_top_x_normalized),
    size=min(5000, len(phase4_top_x_normalized)),
    replace=False,
)

fig, ax = plt.subplots(figsize=(11, 6.5))
ax.scatter(
    phase4_top_x_normalized[phase4_normalized_sample_indices],
    phase4_top_y_normalized[phase4_normalized_sample_indices],
    s=15,
    alpha=0.16,
    color=STYLE["blue"],
    edgecolors="none",
    label="Normalized training observations",
)
if phase4_cap_count > 0:
    cap_sample_indices = np.flatnonzero(phase4_cap_mask)
    if len(cap_sample_indices) > 600:
        cap_sample_indices = phase4_normalized_sample_rng.choice(
            cap_sample_indices,
            size=600,
            replace=False,
        )
    ax.scatter(
        phase4_top_x_normalized[cap_sample_indices],
        phase4_top_y_normalized[cap_sample_indices],
        s=20,
        alpha=0.55,
        marker="^",
        color=STYLE["red"],
        edgecolors="white",
        linewidths=0.25,
        label=f"Target-cap rows ({phase4_cap_percent:.2f}%)",
    )
ax.plot(
    phase4_normalized_grid,
    phase4_normalized_prediction_all,
    color=STYLE["purple"],
    linewidth=2.5,
    linestyle="--",
    label="Quadratic fit: all rows",
)
ax.plot(
    phase4_normalized_grid,
    phase4_normalized_prediction_uncapped,
    color=STYLE["green"],
    linewidth=2.5,
    label="Quadratic fit: target-cap rows excluded",
)
ax.axhline(1.0, color=STYLE["red"], linewidth=1.2, linestyle=":", label="Normalized target cap")
ax.set_xlim(0.0, 1.0)
ax.set_ylim(-0.03, 1.05)
ax.set_title(
    "Phase 4 - Normalized Quadratic Overlay For Top Pair (Target-Cap Aware)",
    fontweight="bold",
)
ax.set_xlabel(f"Normalized {phase4_top_correlation_feature} (1st-99th percentile scale)")
ax.set_ylabel(f"Normalized {TARGET}")
ax.legend(loc="best")
ax.grid(alpha=0.25)
plt.tight_layout()
phase4_top_pair_normalized_path = save_current_figure(
    "phase4_top_correlation_normalized_quadratic_cap_overlay.png",
    FIGURE_DIR,
)
plt.show()

phase4_top_correlation_fit_df = pd.DataFrame([
    {
        "top_feature": phase4_top_correlation_feature,
        "target": TARGET,
        "pearson_correlation": float(
            phase4_top_pair_df[phase4_top_correlation_feature].corr(phase4_top_pair_df[TARGET])
        ),
        "linear_r2_in_sample": phase4_linear_r2,
        "quadratic_r2_in_sample": phase4_quadratic_r2,
        "quadratic_r2_gain": phase4_quadratic_r2 - phase4_linear_r2,
        "target_cap_value": phase4_target_cap,
        "target_cap_rows": phase4_cap_count,
        "target_cap_percent": phase4_cap_percent,
        "interpretation": (
            "Quadratic-vs-linear gain describes visible curvature only; capped target rows can flatten "
            "the upper-price trend."
        ),
    }
])
display_styled_table(
    phase4_top_correlation_fit_df,
    caption="Phase 4 - Top Correlation Pair Fit And Target-Cap Diagnostics",
    max_rows=None,
)


if categorical_cols:
    for column in categorical_cols:
        target_by_category_df = (
            train_df.groupby(column, dropna=False)[TARGET]
            .agg(["count", "mean", "median", "std"])
            .sort_values("mean", ascending=False)
            .reset_index()
        )
        display_styled_table(
            target_by_category_df,
            caption=f"Phase 4 - Target Statistics By {column}",
            max_rows=None,
        )

phase4_eda_plot_paths = {
    "target_distribution": FIGURE_DIR / "phase4_target_distribution.png",
    "log_target_distribution": FIGURE_DIR / "phase4_log_target_distribution.png",
    "correlation_heatmap": FIGURE_DIR / "phase4_correlation_heatmap_annotated.png",
    "correlation_hist_kde": FIGURE_DIR / "phase4_correlation_hist_kde_grid.png",
    "top_pair_scatter_fits": phase4_top_pair_scatter_path,
    "top_pair_hexbin_density": phase4_top_pair_hexbin_path,
    "top_pair_normalized_cap_overlay": phase4_top_pair_normalized_path,
}

phase4_quality_check_df = pd.DataFrame([
    {"check": "EDA uses training rows only", "value": len(train_df) == len(X_train), "critical": True},
    {"check": "Numeric quartile table available", "value": len(phase4_numeric_description_df) > 0, "critical": True},
    {"check": "Dtype/semantic type table covers all columns", "value": len(phase4_feature_type_df) == train_df.shape[1], "critical": True},
    {"check": "Direct correlation seeds selected", "value": len(phase4_selected_direct_features) > 0, "critical": True},
    {"check": "Top pair plots saved", "value": all(path.exists() for path in [phase4_top_pair_scatter_path, phase4_top_pair_hexbin_path, phase4_top_pair_normalized_path]), "critical": True},
    {"check": "Target cap quantified", "value": phase4_cap_count >= 0, "critical": False},
])
display_styled_table(
    phase4_quality_check_df,
    caption="Phase 4 - EDA Quality Checks",
    max_rows=None,
)

assert bool(
    phase4_quality_check_df.loc[phase4_quality_check_df["critical"], "value"].all()
), "Phase 4 critical EDA quality checks failed."

PHASE_4_COMPLETE = True
