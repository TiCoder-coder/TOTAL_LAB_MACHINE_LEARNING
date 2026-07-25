required_phase5_4_objects = [
    "PHASE_5_COMPLETE",
    "train_fe",
    "val_fe",
    "test_fe",
    "internal_test_fe",
    "external_test_fe",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
    "LOG_DIR",
]

missing_phase5_4_objects = [
    name for name in required_phase5_4_objects
    if name not in globals()
]

assert len(missing_phase5_4_objects) == 0, (
    "Phase 5.4 requires Phase 5 feature engineering outputs. "
    f"Missing objects: {missing_phase5_4_objects}."
)

assert PHASE_5_COMPLETE, "Phase 5 must complete before Phase 5.4 distribution shift diagnostics."

import time

from IPython.display import Markdown, display

try:
    from scipy.stats import ks_2samp as _phase5_4_ks_2samp
    phase5_4_scipy_available = True
except Exception:
    _phase5_4_ks_2samp = None
    phase5_4_scipy_available = False


phase5_4_start = time.time()

print("=" * 70)
print("PHASE 5.4 - TRAIN/VALIDATION/TEST DISTRIBUTION SHIFT DIAGNOSTICS")
print("=" * 70)

phase5_4_candidate_features = [
    "Age",
    "Income",
    "Income_Log1p",
    "Children",
    "Family_Size",
    "Is_Parent",
    "Recency",
    "Customer_Tenure_Days",
    "Customer_Tenure_Days_Log1p",
    "TotalSpent",
    "TotalPurchases",
    "AvgSpendPerPurchase",
    "WebPurchaseRatio",
    "StorePurchaseRatio",
    "CatalogPurchaseRatio",
    "DealsPurchaseRatio",
    "NumWebVisitsMonth",
    "TotalAcceptedCmp",
]

phase5_4_features = [
    feature for feature in phase5_4_candidate_features
    if feature in train_fe.columns
]

assert len(phase5_4_features) >= 2, "Phase 5.4 needs at least 2 numeric features to diagnose drift."

phase5_4_split_frames = {
    "train": train_fe,
    "validation": val_fe,
    "internal_test": internal_test_fe,
    "external_test": external_test_fe,
    "augmented_test": test_fe,
}

phase5_4_split_frames = {
    name: frame.copy()
    for name, frame in phase5_4_split_frames.items()
    if isinstance(frame, pd.DataFrame) and len(frame) > 0
}

assert "train" in phase5_4_split_frames, "Train split is required for drift diagnostics."


def phase5_4_numeric_series(df, feature):
    return pd.to_numeric(df[feature], errors="coerce").astype(float)


def phase5_4_ks_statistic(train_values, compare_values):
    train_values = np.sort(np.asarray(train_values, dtype=float))
    compare_values = np.sort(np.asarray(compare_values, dtype=float))

    train_values = train_values[np.isfinite(train_values)]
    compare_values = compare_values[np.isfinite(compare_values)]

    if len(train_values) == 0 or len(compare_values) == 0:
        return np.nan, np.nan

    if phase5_4_scipy_available:
        result = _phase5_4_ks_2samp(train_values, compare_values)
        return float(result.statistic), float(result.pvalue)

    all_values = np.sort(np.unique(np.concatenate([train_values, compare_values])))
    train_ecdf = np.searchsorted(train_values, all_values, side="right") / len(train_values)
    compare_ecdf = np.searchsorted(compare_values, all_values, side="right") / len(compare_values)

    return float(np.max(np.abs(train_ecdf - compare_ecdf))), np.nan


def phase5_4_psi(train_values, compare_values, n_bins=10):
    train_values = np.asarray(train_values, dtype=float)
    compare_values = np.asarray(compare_values, dtype=float)

    train_values = train_values[np.isfinite(train_values)]
    compare_values = compare_values[np.isfinite(compare_values)]

    if len(train_values) == 0 or len(compare_values) == 0:
        return np.nan

    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.unique(np.nanquantile(train_values, quantiles))

    if len(bin_edges) < 3:
        bin_edges = np.linspace(np.nanmin(train_values), np.nanmax(train_values), n_bins + 1)
        bin_edges = np.unique(bin_edges)

    if len(bin_edges) < 3:
        return 0.0

    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    train_counts, _ = np.histogram(train_values, bins=bin_edges)
    compare_counts, _ = np.histogram(compare_values, bins=bin_edges)

    train_pct = train_counts / max(train_counts.sum(), 1)
    compare_pct = compare_counts / max(compare_counts.sum(), 1)

    epsilon = 1e-6
    train_pct = np.clip(train_pct, epsilon, None)
    compare_pct = np.clip(compare_pct, epsilon, None)

    return float(np.sum((compare_pct - train_pct) * np.log(compare_pct / train_pct)))


def phase5_4_psi_level(psi):
    if pd.isna(psi):
        return "unknown"
    if psi >= 0.25:
        return "major_shift"
    if psi >= 0.10:
        return "moderate_shift"
    return "low_shift"


def phase5_4_smd_level(smd_abs):
    if pd.isna(smd_abs):
        return "unknown"
    if smd_abs >= 1.00:
        return "major_shift"
    if smd_abs >= 0.50:
        return "moderate_shift"
    return "low_shift"


def phase5_4_overall_level(row):
    levels = {
        str(row.get("psi_level", "")),
        str(row.get("smd_level", "")),
    }

    if "major_shift" in levels:
        return "major_shift"
    if "moderate_shift" in levels:
        return "moderate_shift"
    return "low_shift"


train_reference = phase5_4_split_frames["train"]
phase5_4_stats_rows = []
phase5_4_metric_rows = []

for feature in phase5_4_features:
    train_values = phase5_4_numeric_series(train_reference, feature)
    train_clean = train_values.dropna()

    train_mean = float(train_clean.mean()) if len(train_clean) else np.nan
    train_std = float(train_clean.std(ddof=0)) if len(train_clean) else np.nan

    q1 = float(train_clean.quantile(0.25)) if len(train_clean) else np.nan
    q3 = float(train_clean.quantile(0.75)) if len(train_clean) else np.nan
    iqr = q3 - q1 if pd.notna(q1) and pd.notna(q3) else np.nan

    lower_iqr = q1 - 1.5 * iqr if pd.notna(iqr) else np.nan
    upper_iqr = q3 + 1.5 * iqr if pd.notna(iqr) else np.nan

    for split_name, split_df in phase5_4_split_frames.items():
        values = phase5_4_numeric_series(split_df, feature)
        clean_values = values.dropna()

        missing_percent = float(values.isna().mean() * 100)
        if pd.notna(lower_iqr) and pd.notna(upper_iqr):
            outlier_percent = float(((values < lower_iqr) | (values > upper_iqr)).mean() * 100)
        else:
            outlier_percent = np.nan

        split_mean = float(clean_values.mean()) if len(clean_values) else np.nan
        split_median = float(clean_values.median()) if len(clean_values) else np.nan
        split_std = float(clean_values.std(ddof=0)) if len(clean_values) else np.nan

        phase5_4_stats_rows.append(
            {
                "split": split_name,
                "feature": feature,
                "rows": int(len(split_df)),
                "missing_percent": round(missing_percent, 4),
                "outlier_percent_train_iqr": round(outlier_percent, 4) if pd.notna(outlier_percent) else np.nan,
                "mean": split_mean,
                "median": split_median,
                "std": split_std,
                "min": float(clean_values.min()) if len(clean_values) else np.nan,
                "max": float(clean_values.max()) if len(clean_values) else np.nan,
            }
        )

        if split_name == "train":
            continue

        ks_stat, ks_pvalue = phase5_4_ks_statistic(train_clean.values, clean_values.values)
        psi = phase5_4_psi(train_clean.values, clean_values.values)
        smd = (
            (split_mean - train_mean) / train_std
            if pd.notna(split_mean) and pd.notna(train_mean) and pd.notna(train_std) and train_std > 0
            else np.nan
        )

        phase5_4_metric_rows.append(
            {
                "comparison": f"train_vs_{split_name}",
                "feature": feature,
                "train_rows": int(len(train_reference)),
                "comparison_rows": int(len(split_df)),
                "train_mean": train_mean,
                "comparison_mean": split_mean,
                "mean_diff": split_mean - train_mean if pd.notna(split_mean) and pd.notna(train_mean) else np.nan,
                "standardized_mean_diff": smd,
                "abs_standardized_mean_diff": abs(smd) if pd.notna(smd) else np.nan,
                "ks_statistic": ks_stat,
                "ks_pvalue": ks_pvalue,
                "psi": psi,
                "psi_level": phase5_4_psi_level(psi),
                "smd_level": phase5_4_smd_level(abs(smd) if pd.notna(smd) else np.nan),
            }
        )

phase5_4_distribution_stats_df = pd.DataFrame(phase5_4_stats_rows)
phase5_4_distribution_shift_metric_df = pd.DataFrame(phase5_4_metric_rows)

phase5_4_distribution_shift_metric_df["overall_shift_level"] = (
    phase5_4_distribution_shift_metric_df.apply(phase5_4_overall_level, axis=1)
)

phase5_4_shift_summary_df = (
    phase5_4_distribution_shift_metric_df
    .groupby("comparison", as_index=False)
    .agg(
        n_features=("feature", "nunique"),
        mean_psi=("psi", "mean"),
        max_psi=("psi", "max"),
        mean_abs_smd=("abs_standardized_mean_diff", "mean"),
        max_abs_smd=("abs_standardized_mean_diff", "max"),
        major_shift_features=("overall_shift_level", lambda x: int((x == "major_shift").sum())),
        moderate_shift_features=("overall_shift_level", lambda x: int((x == "moderate_shift").sum())),
    )
)

phase5_4_shift_summary_df["drift_conclusion"] = np.where(
    phase5_4_shift_summary_df["major_shift_features"] > 0,
    "major_shift_detected",
    np.where(
        phase5_4_shift_summary_df["moderate_shift_features"] > 0,
        "moderate_shift_detected",
        "low_shift",
    ),
)

phase5_4_high_drift_features_df = (
    phase5_4_distribution_shift_metric_df[
        phase5_4_distribution_shift_metric_df["overall_shift_level"].isin(
            ["major_shift", "moderate_shift"]
        )
    ]
    .sort_values(
        ["comparison", "overall_shift_level", "psi", "abs_standardized_mean_diff"],
        ascending=[True, True, False, False],
    )
    .reset_index(drop=True)
)

display_styled_table(
    phase5_4_shift_summary_df,
    caption="Phase 5.4 - Distribution Shift Summary",
)

display_styled_table(
    phase5_4_distribution_shift_metric_df.sort_values(
        ["comparison", "psi", "abs_standardized_mean_diff"],
        ascending=[True, False, False],
    ).head(40),
    caption="Phase 5.4 - Top Train-vs-Holdout Drift Metrics",
)

if len(phase5_4_high_drift_features_df) > 0:
    display_styled_table(
        phase5_4_high_drift_features_df.head(40),
        caption="Phase 5.4 - Features With Moderate/Major Drift",
    )

phase5_4_psi_pivot_df = (
    phase5_4_distribution_shift_metric_df
    .pivot_table(
        index="feature",
        columns="comparison",
        values="psi",
        aggfunc="mean",
    )
    .fillna(0)
)

fig, ax = plt.subplots(figsize=(12, max(6, 0.35 * len(phase5_4_psi_pivot_df))))
sns.heatmap(
    phase5_4_psi_pivot_df,
    annot=True,
    fmt=".3f",
    cmap="YlOrRd",
    linewidths=0.4,
    ax=ax,
)
ax.set_title("Phase 5.4 - PSI Heatmap vs Train (higher = more drift)", fontweight="bold")
ax.set_xlabel("Comparison")
ax.set_ylabel("Feature")
plt.tight_layout()
save_current_figure("phase5_4_distribution_shift_psi_heatmap.png")
plt.show()

phase5_4_boxplot_features = (
    phase5_4_distribution_shift_metric_df
    .sort_values(["psi", "abs_standardized_mean_diff"], ascending=[False, False])
    ["feature"]
    .drop_duplicates()
    .head(6)
    .tolist()
)

if len(phase5_4_boxplot_features) > 0:
    boxplot_frames = []

    for split_name, split_df in phase5_4_split_frames.items():
        temp_df = split_df[phase5_4_boxplot_features].copy()
        temp_df["split"] = split_name
        boxplot_frames.append(temp_df)

    phase5_4_boxplot_df = pd.concat(boxplot_frames, axis=0, ignore_index=True)
    phase5_4_boxplot_long_df = phase5_4_boxplot_df.melt(
        id_vars="split",
        value_vars=phase5_4_boxplot_features,
        var_name="feature",
        value_name="value",
    )

    fig, axes = plt.subplots(
        len(phase5_4_boxplot_features),
        1,
        figsize=(14, max(4, 3.0 * len(phase5_4_boxplot_features))),
    )

    if len(phase5_4_boxplot_features) == 1:
        axes = [axes]

    for ax, feature in zip(axes, phase5_4_boxplot_features):
        feature_df = phase5_4_boxplot_long_df[
            phase5_4_boxplot_long_df["feature"] == feature
        ].copy()

        sns.boxplot(
            data=feature_df,
            x="split",
            y="value",
            ax=ax,
            color=STYLE.get("soft_blue", "#EAF2FF"),
        )
        ax.set_title(f"{feature} distribution by split/source", fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(feature)
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    save_current_figure("phase5_4_distribution_shift_boxplots.png")
    plt.show()

phase5_4_logs_dir = LOG_DIR / "phase_logs"
phase5_4_logs_dir.mkdir(parents=True, exist_ok=True)

phase5_4_distribution_stats_df.to_csv(
    phase5_4_logs_dir / "phase5_4_distribution_stats.csv",
    index=False,
)
phase5_4_distribution_shift_metric_df.to_csv(
    phase5_4_logs_dir / "phase5_4_distribution_shift_metrics.csv",
    index=False,
)
phase5_4_shift_summary_df.to_csv(
    phase5_4_logs_dir / "phase5_4_distribution_shift_summary.csv",
    index=False,
)
phase5_4_high_drift_features_df.to_csv(
    phase5_4_logs_dir / "phase5_4_high_drift_features.csv",
    index=False,
)

try:
    import phase_log

    phase5_4_log_md, phase5_4_log_json = phase_log.write_phase_log(
        phase_id="phase_05_4",
        hypothesis=(
            "Hypothesis: augmented/external test may be distribution-shifted relative to train/validation, "
            "which can explain weak test-only clustering metrics without tuning on test."
        ),
        configuration={
            "features_checked": phase5_4_features,
            "comparisons": phase5_4_shift_summary_df["comparison"].tolist(),
            "metrics": [
                "mean/median/std/min/max",
                "missing_percent",
                "outlier_percent_train_iqr",
                "PSI",
                "KS statistic",
                "standardized mean difference",
            ],
            "test_usage": "Diagnostic only; no model selection or tuning is performed here.",
        },
        data_setup={
            name: int(len(frame))
            for name, frame in phase5_4_split_frames.items()
        },
        result={
            "shift_summary": phase5_4_shift_summary_df.to_dict(orient="records"),
            "high_drift_feature_count": int(len(phase5_4_high_drift_features_df)),
            "scipy_ks_available": bool(phase5_4_scipy_available),
            "plots_saved": [
                "phase5_4_distribution_shift_psi_heatmap.png",
                "phase5_4_distribution_shift_boxplots.png",
            ],
        },
        conclusion=(
            "Distribution shift diagnostics completed. Use this phase to decide whether low augmented-test "
            "silhouette is a model-quality issue or an external-data drift issue."
        ),
        insights=[
            "PSI >= 0.25 is treated as major shift; 0.10-0.25 as moderate shift.",
            "|standardized mean difference| >= 1.0 is major; 0.5-1.0 is moderate.",
            "This phase must not tune K, features, or preprocessing directly from test metrics.",
        ],
    )
except Exception as exc:
    phase5_4_log_md = None
    phase5_4_log_json = None
    print(f"[Phase 5.4] Logging skipped: {exc}")

display(Markdown("""
### Phase 5.4 conclusion

Phase này chỉ dùng để **chẩn đoán distribution shift**, không chọn model.
Nếu `external_test` hoặc `augmented_test` lệch mạnh so với train/validation,
thì test silhouette thấp cần được giải thích như một vấn đề drift/stress-test,
không nên tune trực tiếp trên test.
"""))

PHASE_5_4_COMPLETE = True
phase5_4_runtime = time.time() - phase5_4_start

print(f"Phase 5.4 completed in {phase5_4_runtime:.2f}s.")
print(f"PHASE_5_4_COMPLETE = {PHASE_5_4_COMPLETE}")
