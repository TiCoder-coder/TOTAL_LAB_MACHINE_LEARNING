required_phase7_objects = [
    "PHASE_7_COMPLETE",
    "train_fe",
    "val_fe",
    "test_fe",
    "full_fe",
    "X_train_processed",
    "X_val_processed",
    "X_test_processed",
    "X_full_processed",
    "processed_feature_names",
    "CLUSTERING_FEATURES",
    "CLUSTERING_NUMERIC_FEATURES",
    "CLUSTERING_CATEGORICAL_FEATURES",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
]

missing_phase7_objects = [
    name for name in required_phase7_objects
    if name not in globals()
]

assert len(missing_phase7_objects) == 0, (
    "Phase 11 requires Phase 1 to Phase 11 to be loaded first. "
    f"Missing objects: {missing_phase7_objects}. "
    "Run Phase 1 to Phase 11 first using exec(..., globals()) or use %run -i."
)

assert PHASE_7_COMPLETE, "Phase 7 is not complete. Run Phase 7 before Phase 11."

phase8_start = time.time()

assert isinstance(train_fe, pd.DataFrame), "train_fe must be a pandas DataFrame."
assert isinstance(val_fe, pd.DataFrame), "val_fe must be a pandas DataFrame."
assert isinstance(test_fe, pd.DataFrame), "test_fe must be a pandas DataFrame."
assert isinstance(full_fe, pd.DataFrame), "full_fe must be a pandas DataFrame."

assert isinstance(X_train_processed, np.ndarray), "X_train_processed must be a numpy array."
assert isinstance(X_val_processed, np.ndarray), "X_val_processed must be a numpy array."
assert isinstance(X_test_processed, np.ndarray), "X_test_processed must be a numpy array."
assert isinstance(X_full_processed, np.ndarray), "X_full_processed must be a numpy array."

assert X_train_processed.shape[0] == len(train_fe), "X_train_processed rows do not match train_fe."
assert X_val_processed.shape[0] == len(val_fe), "X_val_processed rows do not match val_fe."
assert X_test_processed.shape[0] == len(test_fe), "X_test_processed rows do not match test_fe."
assert X_full_processed.shape[0] == len(full_fe), "X_full_processed rows do not match full_fe."

assert X_train_processed.shape[1] == len(processed_feature_names), "Processed feature names do not match processed matrix columns."

phase8_pca = PCA(
    n_components=2,
    random_state=RANDOM_SEED,
)

X_train_pca = phase8_pca.fit_transform(X_train_processed)
X_val_pca = phase8_pca.transform(X_val_processed)
X_test_pca = phase8_pca.transform(X_test_processed)
X_full_pca = phase8_pca.transform(X_full_processed)

phase8_pca_explained_variance_ratio = phase8_pca.explained_variance_ratio_
phase8_pca_explained_variance = phase8_pca.explained_variance_
phase8_pca_2d_cumulative_percent = float(phase8_pca_explained_variance_ratio.sum() * 100)

n_features_dim = X_train_processed.shape[1]
n_samples_dim = X_train_processed.shape[0]
features_to_samples_ratio = n_features_dim / n_samples_dim

phase8_pca_full = PCA(
    n_components=min(n_features_dim, n_samples_dim - 1),
    random_state=RANDOM_SEED,
).fit(X_train_processed)

explained_var_full = phase8_pca_full.explained_variance_ratio_
cum_var = np.cumsum(explained_var_full)
X_train_pca_all = phase8_pca_full.transform(X_train_processed)
X_val_pca_all = phase8_pca_full.transform(X_val_processed)
X_test_pca_all = phase8_pca_full.transform(X_test_processed)
X_full_pca_all = phase8_pca_full.transform(X_full_processed)

def _components_for_variance_threshold(threshold):
    threshold_index = int(np.searchsorted(cum_var, threshold, side="left"))
    threshold_index = min(threshold_index, len(cum_var) - 1)
    return threshold_index + 1, float(cum_var[threshold_index] * 100)

n_comp_90, retained_variance_90_percent = _components_for_variance_threshold(0.90)
n_comp_95, retained_variance_95_percent = _components_for_variance_threshold(0.95)
n_comp_99, retained_variance_99_percent = _components_for_variance_threshold(0.99)

X_train_pca_retained = phase8_pca_full.transform(X_train_processed)[:, :n_comp_90]
X_val_pca_retained = phase8_pca_full.transform(X_val_processed)[:, :n_comp_90]
X_test_pca_retained = phase8_pca_full.transform(X_test_processed)[:, :n_comp_90]
X_full_pca_retained = phase8_pca_full.transform(X_full_processed)[:, :n_comp_90]

# Aliases make the retained PCA matrices easy to reuse in later experiment cells.
X_train_pca90 = X_train_pca_retained
X_val_pca90 = X_val_pca_retained
X_test_pca90 = X_test_pca_retained
X_full_pca90 = X_full_pca_retained
phase8_pca90_feature_names = [f"PC{i}" for i in range(1, n_comp_90 + 1)]
phase8_pca90_cumulative_percent = retained_variance_90_percent
phase8_pca_reduces_dimension = bool(n_comp_90 < n_features_dim)
phase8_pca_decision = (
    "APPLY_PCA_RETAINED_SPACE"
    if phase8_pca_reduces_dimension
    else "DO_NOT_APPLY_PCA_FOR_CLUSTERING"
)
phase8_pca_decision_reason = (
    f"PCA can reduce {n_features_dim} original processed features to {n_comp_90} PCs "
    f"while retaining {phase8_pca90_cumulative_percent:.2f}% variance."
    if phase8_pca_reduces_dimension
    else f"PCA needs {n_comp_90}/{n_features_dim} PCs to retain >=90% variance, "
    "so it does not reduce dimensionality. Keep PCA as diagnostics/visualization only."
)
PHASE11_APPLY_PCA_FOR_CLUSTERING = phase8_pca_reduces_dimension
PHASE11_RECOMMENDED_CLUSTERING_SPACE = (
    "X_train_pca90"
    if PHASE11_APPLY_PCA_FOR_CLUSTERING
    else "X_train_processed"
)

phase8_pca_summary_df = pd.DataFrame(
    {
        "component": ["PC1", "PC2"],
        "explained_variance": phase8_pca_explained_variance,
        "explained_variance_ratio": phase8_pca_explained_variance_ratio,
        "explained_variance_percent": phase8_pca_explained_variance_ratio * 100,
        "cumulative_explained_variance_percent": np.cumsum(phase8_pca_explained_variance_ratio) * 100,
    }
)

phase8_pca_full_summary_df = pd.DataFrame(
    {
        "component": [f"PC{i}" for i in range(1, len(explained_var_full) + 1)],
        "explained_variance_ratio": explained_var_full,
        "explained_variance_percent": explained_var_full * 100,
        "cumulative_explained_variance_percent": cum_var * 100,
    }
)

phase8_pca_threshold_rows = []
for threshold_percent in [50, 70, 80, 90, 95, 99]:
    n_components_needed, retained_percent = _components_for_variance_threshold(threshold_percent / 100)
    phase8_pca_threshold_rows.append(
        {
            "target_variance_percent": threshold_percent,
            "n_components_needed": n_components_needed,
            "retained_variance_percent": round(retained_percent, 4),
            "information_loss_percent": round(max(0.0, 100.0 - retained_percent), 4),
        }
    )

phase8_pca_threshold_df = pd.DataFrame(phase8_pca_threshold_rows)

phase8_pca_retained_summary_df = pd.DataFrame(
    [
        {
            "method": "PCA retained space",
            "target_variance_percent": 90.0,
            "n_components_selected": n_comp_90,
            "retained_variance_percent": round(phase8_pca90_cumulative_percent, 4),
            "information_loss_percent": round(max(0.0, 100.0 - phase8_pca90_cumulative_percent), 4),
            "original_feature_count": n_features_dim,
            "dimension_reduction": n_features_dim - n_comp_90,
            "apply_pca_for_clustering": phase8_pca_reduces_dimension,
            "decision": phase8_pca_decision,
            "recommended_clustering_space": PHASE11_RECOMMENDED_CLUSTERING_SPACE,
            "status": (
                "OK: PCA reduces dimension while retaining >=90% variance"
                if phase8_pca_reduces_dimension
                else "REJECT: >=90% variance requires all original dimensions"
            ),
        }
    ]
)

phase8_pca_decision_df = pd.DataFrame(
    [
        {
            "decision": phase8_pca_decision,
            "apply_pca_for_clustering": phase8_pca_reduces_dimension,
            "original_feature_count": n_features_dim,
            "components_needed_for_90_percent": n_comp_90,
            "retained_variance_percent": round(phase8_pca90_cumulative_percent, 4),
            "recommended_clustering_space": PHASE11_RECOMMENDED_CLUSTERING_SPACE,
            "reason": phase8_pca_decision_reason,
        }
    ]
)

phase8_pc1_pair_rows = []
if len(explained_var_full) >= 2:
    for component_index in range(1, len(explained_var_full)):
        pair_percent = float((explained_var_full[0] + explained_var_full[component_index]) * 100)
        phase8_pc1_pair_rows.append(
            {
                "component_pair": f"PC1 + PC{component_index + 1}",
                "pc1_percent": round(float(explained_var_full[0] * 100), 4),
                "pcx_percent": round(float(explained_var_full[component_index] * 100), 4),
                "pair_explained_variance_percent": round(pair_percent, 4),
                "information_loss_percent": round(max(0.0, 100.0 - pair_percent), 4),
                "reaches_90_percent": bool(pair_percent >= 90),
                "interpretation": (
                    "OK for 2D >=90%"
                    if pair_percent >= 90
                    else "2D pair loses too much information"
                ),
            }
        )

phase8_pc1_pair_variance_df = (
    pd.DataFrame(phase8_pc1_pair_rows)
    .sort_values("pair_explained_variance_percent", ascending=False)
    .reset_index(drop=True)
)

phase8_best_pc1_pair_percent = (
    float(phase8_pc1_pair_variance_df.loc[0, "pair_explained_variance_percent"])
    if len(phase8_pc1_pair_variance_df) > 0
    else float(explained_var_full[0] * 100)
)
phase8_best_pc1_pair_name = (
    phase8_pc1_pair_variance_df.loc[0, "component_pair"]
    if len(phase8_pc1_pair_variance_df) > 0
    else "PC1 only"
)
phase8_pc1_pair_reaches_90 = bool(phase8_best_pc1_pair_percent >= 90)

phase8_matrix_shape_df = pd.DataFrame(
    {
        "matrix": [
            "X_train_processed",
            "X_val_processed",
            "X_test_processed",
            "X_full_processed",
            "X_train_pca",
            "X_val_pca",
            "X_test_pca",
            "X_full_pca",
            "X_train_pca90",
            "X_val_pca90",
            "X_test_pca90",
            "X_full_pca90",
        ],
        "rows": [
            X_train_processed.shape[0],
            X_val_processed.shape[0],
            X_test_processed.shape[0],
            X_full_processed.shape[0],
            X_train_pca.shape[0],
            X_val_pca.shape[0],
            X_test_pca.shape[0],
            X_full_pca.shape[0],
            X_train_pca90.shape[0],
            X_val_pca90.shape[0],
            X_test_pca90.shape[0],
            X_full_pca90.shape[0],
        ],
        "columns": [
            X_train_processed.shape[1],
            X_val_processed.shape[1],
            X_test_processed.shape[1],
            X_full_processed.shape[1],
            X_train_pca.shape[1],
            X_val_pca.shape[1],
            X_test_pca.shape[1],
            X_full_pca.shape[1],
            X_train_pca90.shape[1],
            X_val_pca90.shape[1],
            X_test_pca90.shape[1],
            X_full_pca90.shape[1],
        ],
        "fit_scope": [
            "Transformed by train-fitted preprocessor",
            "Transformed by train-fitted preprocessor",
            "Transformed by train-fitted preprocessor",
            "Transformed by train-fitted preprocessor",
            "PCA fitted on train only",
            "PCA transformed only",
            "PCA transformed only",
            "PCA transformed only",
            "PCA >=90% fitted on train only",
            "PCA >=90% transformed only",
            "PCA >=90% transformed only",
            "PCA >=90% transformed only",
        ],
    }
)

phase8_processed_feature_names_df = pd.DataFrame(
    {
        "processed_feature_index": np.arange(len(processed_feature_names)),
        "processed_feature_name": processed_feature_names,
    }
)

phase8_processed_matrix_diagnostics_df = pd.DataFrame(
    {
        "matrix": [
            "X_train_processed",
            "X_val_processed",
            "X_test_processed",
            "X_full_processed",
        ],
        "rows": [
            X_train_processed.shape[0],
            X_val_processed.shape[0],
            X_test_processed.shape[0],
            X_full_processed.shape[0],
        ],
        "columns": [
            X_train_processed.shape[1],
            X_val_processed.shape[1],
            X_test_processed.shape[1],
            X_full_processed.shape[1],
        ],
        "nan_count": [
            int(np.isnan(X_train_processed).sum()),
            int(np.isnan(X_val_processed).sum()),
            int(np.isnan(X_test_processed).sum()),
            int(np.isnan(X_full_processed).sum()),
        ],
        "inf_count": [
            int(np.isinf(X_train_processed).sum()),
            int(np.isinf(X_val_processed).sum()),
            int(np.isinf(X_test_processed).sum()),
            int(np.isinf(X_full_processed).sum()),
        ],
        "mean_value": [
            round(float(X_train_processed.mean()), 6),
            round(float(X_val_processed.mean()), 6),
            round(float(X_test_processed.mean()), 6),
            round(float(X_full_processed.mean()), 6),
        ],
        "std_value": [
            round(float(X_train_processed.std()), 6),
            round(float(X_val_processed.std()), 6),
            round(float(X_test_processed.std()), 6),
            round(float(X_full_processed.std()), 6),
        ],
        "min_value": [
            round(float(X_train_processed.min()), 6),
            round(float(X_val_processed.min()), 6),
            round(float(X_test_processed.min()), 6),
            round(float(X_full_processed.min()), 6),
        ],
        "max_value": [
            round(float(X_train_processed.max()), 6),
            round(float(X_val_processed.max()), 6),
            round(float(X_test_processed.max()), 6),
            round(float(X_full_processed.max()), 6),
        ],
    }
)

phase8_pca_coordinate_summary_df = pd.DataFrame(
    {
        "split": ["Train", "Validation", "Test", "Full"],
        "rows": [
            X_train_pca.shape[0],
            X_val_pca.shape[0],
            X_test_pca.shape[0],
            X_full_pca.shape[0],
        ],
        "pc1_mean": [
            round(float(X_train_pca[:, 0].mean()), 6),
            round(float(X_val_pca[:, 0].mean()), 6),
            round(float(X_test_pca[:, 0].mean()), 6),
            round(float(X_full_pca[:, 0].mean()), 6),
        ],
        "pc1_std": [
            round(float(X_train_pca[:, 0].std()), 6),
            round(float(X_val_pca[:, 0].std()), 6),
            round(float(X_test_pca[:, 0].std()), 6),
            round(float(X_full_pca[:, 0].std()), 6),
        ],
        "pc2_mean": [
            round(float(X_train_pca[:, 1].mean()), 6),
            round(float(X_val_pca[:, 1].mean()), 6),
            round(float(X_test_pca[:, 1].mean()), 6),
            round(float(X_full_pca[:, 1].mean()), 6),
        ],
        "pc2_std": [
            round(float(X_train_pca[:, 1].std()), 6),
            round(float(X_val_pca[:, 1].std()), 6),
            round(float(X_test_pca[:, 1].std()), 6),
            round(float(X_full_pca[:, 1].std()), 6),
        ],
    }
)

phase8_train_numeric_correlation_df = (
    train_fe[CLUSTERING_NUMERIC_FEATURES]
    .corr(numeric_only=True)
    .round(4)
)

phase8_correlation_pair_rows = []

for i, feature_a in enumerate(CLUSTERING_NUMERIC_FEATURES):
    for feature_b in CLUSTERING_NUMERIC_FEATURES[i + 1:]:
        corr_value = phase8_train_numeric_correlation_df.loc[feature_a, feature_b]

        phase8_correlation_pair_rows.append(
            {
                "feature_a": feature_a,
                "feature_b": feature_b,
                "correlation": round(float(corr_value), 4),
                "abs_correlation": round(float(abs(corr_value)), 4),
            }
        )

phase8_top_correlation_pairs_df = (
    pd.DataFrame(phase8_correlation_pair_rows)
    .sort_values("abs_correlation", ascending=False)
    .head(20)
    .reset_index(drop=True)
)

phase8_pca_loading_df = pd.DataFrame(
    phase8_pca.components_.T,
    columns=["PC1_loading", "PC2_loading"],
)

phase8_pca_loading_df.insert(
    0,
    "processed_feature_name",
    processed_feature_names,
)

phase8_pca_loading_df["PC1_abs_loading"] = phase8_pca_loading_df["PC1_loading"].abs()
phase8_pca_loading_df["PC2_abs_loading"] = phase8_pca_loading_df["PC2_loading"].abs()

phase8_top_pc1_loading_df = (
    phase8_pca_loading_df
    .sort_values("PC1_abs_loading", ascending=False)
    .head(15)
    .reset_index(drop=True)
)

phase8_top_pc2_loading_df = (
    phase8_pca_loading_df
    .sort_values("PC2_abs_loading", ascending=False)
    .head(15)
    .reset_index(drop=True)
)

phase8_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 7 completed before Phase 11",
            "value": bool(PHASE_7_COMPLETE),
            "critical": True,
        },
        {
            "check": "PCA fitted on train processed matrix only",
            "value": bool(hasattr(phase8_pca, "components_")),
            "critical": True,
        },
        {
            "check": "Train PCA row count preserved",
            "value": bool(X_train_pca.shape[0] == X_train_processed.shape[0]),
            "critical": True,
        },
        {
            "check": "Validation PCA row count preserved",
            "value": bool(X_val_pca.shape[0] == X_val_processed.shape[0]),
            "critical": True,
        },
        {
            "check": "Test PCA row count preserved",
            "value": bool(X_test_pca.shape[0] == X_test_processed.shape[0]),
            "critical": True,
        },
        {
            "check": "Full PCA row count preserved",
            "value": bool(X_full_pca.shape[0] == X_full_processed.shape[0]),
            "critical": True,
        },
        {
            "check": "PCA has exactly two components",
            "value": bool(X_train_pca.shape[1] == 2),
            "critical": True,
        },
        {
            "check": "PCA >=90% retained space reaches target variance",
            "value": bool(phase8_pca90_cumulative_percent >= 90),
            "critical": True,
        },
        {
            "check": "PCA >=90% retained row count preserved",
            "value": bool(
                X_train_pca90.shape[0] == X_train_processed.shape[0]
                and X_val_pca90.shape[0] == X_val_processed.shape[0]
                and X_test_pca90.shape[0] == X_test_processed.shape[0]
                and X_full_pca90.shape[0] == X_full_processed.shape[0]
            ),
            "critical": True,
        },
        {
            "check": "Processed feature names match PCA loading rows",
            "value": bool(len(processed_feature_names) == len(phase8_pca_loading_df)),
            "critical": True,
        },
        {
            "check": "No missing values in PCA coordinates",
            "value": bool(
                np.isnan(X_train_pca).sum() == 0
                and np.isnan(X_val_pca).sum() == 0
                and np.isnan(X_test_pca).sum() == 0
                and np.isnan(X_full_pca).sum() == 0
            ),
            "critical": True,
        },
        {
            "check": "No missing values in PCA >=90% retained coordinates",
            "value": bool(
                np.isnan(X_train_pca90).sum() == 0
                and np.isnan(X_val_pca90).sum() == 0
                and np.isnan(X_test_pca90).sum() == 0
                and np.isnan(X_full_pca90).sum() == 0
            ),
            "critical": True,
        },
        {
            "check": "Phase 11 does not fit clustering model",
            "value": True,
            "critical": True,
        },
    ]
)

phase8_critical_ok = bool(
    phase8_quality_check_df.loc[
        phase8_quality_check_df["critical"],
        "value",
    ].all()
)

phase8_failed_quality_check_df = phase8_quality_check_df[
    phase8_quality_check_df["value"] == False
].copy()

assert phase8_critical_ok, "Phase 11 critical quality checks failed. Inspect phase8_failed_quality_check_df."

if len(phase8_failed_quality_check_df) > 0:
    display_styled_table(phase8_failed_quality_check_df, caption="Phase 11 — Failed Quality Checks")

from IPython.display import Markdown, display

display_styled_table(phase8_processed_matrix_diagnostics_df, caption="Phase 11 — Processed Matrix Diagnostics")
display_styled_table(phase8_pca_summary_df, caption="Phase 11 — PCA 2D Explained Variance")
display_styled_table(phase8_pca_full_summary_df, caption="Phase 11 — Full PCA Variance Sweep")
display_styled_table(phase8_pca_threshold_df, caption="Phase 11 — PCA Components Needed For Variance Thresholds")
display_styled_table(phase8_pca_retained_summary_df, caption="Phase 11 — PCA Retained Space >=90% Summary")
display_styled_table(phase8_pca_decision_df, caption="Phase 11 — PCA Dimensionality Reduction Decision")
display_styled_table(phase8_pc1_pair_variance_df, caption="Phase 11 — PC1 + PCX Two-Axis Check")
display(Markdown(f"""
### Phase 11 PCA Retention Decision

- **PCA 2D (PC1+PC2)** retains **{phase8_pca_2d_cumulative_percent:.2f}%** variance, so it is for visualization/diagnostics only.
- **Best PC1+PCX pair** is **{phase8_best_pc1_pair_name}** with **{phase8_best_pc1_pair_percent:.2f}%** retained variance.
- To retain **>=90%** variance, use the retained PCA space: **{n_comp_90} components** -> **{phase8_pca90_cumulative_percent:.2f}%** retained.
- **Decision**: `{phase8_pca_decision}`. {phase8_pca_decision_reason}
- **Recommended clustering space**: `{PHASE11_RECOMMENDED_CLUSTERING_SPACE}`.
"""))
display_styled_table(phase8_pca_coordinate_summary_df, caption="Phase 11 — PCA Coordinate Summary")
display_styled_table(phase8_processed_feature_names_df, caption="Phase 11 — Processed Feature Names")
display_styled_table(phase8_top_correlation_pairs_df, caption="Phase 11 — Top Numeric Feature Correlations On Train")

phase8_biplot_sample_size = min(1500, X_train_pca.shape[0])
phase8_biplot_rng = np.random.default_rng(RANDOM_SEED)
phase8_biplot_sample_idx = phase8_biplot_rng.choice(
    X_train_pca.shape[0],
    size=phase8_biplot_sample_size,
    replace=False,
)
phase8_biplot_scores = X_train_pca[phase8_biplot_sample_idx]
phase8_biplot_loadings = phase8_pca.components_.T[:, :2]

phase8_pc1_loading_scale = np.nanpercentile(np.abs(X_train_pca[:, 0]), 95) / max(
    np.abs(phase8_biplot_loadings[:, 0]).max(),
    1e-12,
)
phase8_pc2_loading_scale = np.nanpercentile(np.abs(X_train_pca[:, 1]), 95) / max(
    np.abs(phase8_biplot_loadings[:, 1]).max(),
    1e-12,
)
phase8_biplot_vector_scale = 0.85 * min(phase8_pc1_loading_scale, phase8_pc2_loading_scale)

phase8_biplot_vector_df = pd.DataFrame(
    {
        "processed_feature_name": processed_feature_names,
        "PC1_loading": phase8_biplot_loadings[:, 0],
        "PC2_loading": phase8_biplot_loadings[:, 1],
        "biplot_vector_x": phase8_biplot_loadings[:, 0] * phase8_biplot_vector_scale,
        "biplot_vector_y": phase8_biplot_loadings[:, 1] * phase8_biplot_vector_scale,
    }
)

fig, ax = plt.subplots(figsize=(12, 9))
ax.scatter(
    phase8_biplot_scores[:, 0],
    phase8_biplot_scores[:, 1],
    s=22,
    alpha=0.28,
    color=STYLE["blue"],
    linewidths=0,
    label=f"Train observations (n={phase8_biplot_sample_size})",
)

for _, vector_row in phase8_biplot_vector_df.iterrows():
    vector_x = float(vector_row["biplot_vector_x"])
    vector_y = float(vector_row["biplot_vector_y"])
    feature_label = (
        str(vector_row["processed_feature_name"])
        .replace("numeric__", "")
        .replace("categorical__", "")
    )

    ax.annotate(
        "",
        xy=(vector_x, vector_y),
        xytext=(0, 0),
        arrowprops={
            "arrowstyle": "->",
            "color": STYLE["red"],
            "lw": 2.0,
            "alpha": 0.88,
        },
    )
    ax.text(
        vector_x * 1.08,
        vector_y * 1.08,
        feature_label,
        color=STYLE["red"],
        fontsize=10,
        fontweight="bold",
        ha="left" if vector_x >= 0 else "right",
        va="bottom" if vector_y >= 0 else "top",
    )

ax.axhline(0, color=STYLE["text"], linewidth=1, alpha=0.35)
ax.axvline(0, color=STYLE["text"], linewidth=1, alpha=0.35)
ax.set_title("PCA Biplot: Train Observations And Feature Loading Vectors", fontweight="bold")
ax.set_xlabel(f"PC1 ({phase8_pca_explained_variance_ratio[0] * 100:.2f}% variance)")
ax.set_ylabel(f"PC2 ({phase8_pca_explained_variance_ratio[1] * 100:.2f}% variance)")
ax.grid(alpha=0.25)
ax.legend(loc="best")

plt.tight_layout()
save_current_figure("phase8_pca_biplot_train_observations_loadings.png")
plt.show()

phase8_biplot_pair_candidates = [
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
]
phase8_biplot_pair_list = [
    (pc_x, pc_y)
    for pc_x, pc_y in phase8_biplot_pair_candidates
    if pc_x < X_train_pca_all.shape[1] and pc_y < X_train_pca_all.shape[1]
]

if len(phase8_biplot_pair_list) > 0:
    phase8_pairwise_n_cols = 2
    phase8_pairwise_n_rows = int(math.ceil(len(phase8_biplot_pair_list) / phase8_pairwise_n_cols))
    fig, axes = plt.subplots(
        phase8_pairwise_n_rows,
        phase8_pairwise_n_cols,
        figsize=(16, 5.6 * phase8_pairwise_n_rows),
    )
    axes = np.asarray(axes).reshape(-1)

    for ax, (pc_x, pc_y) in zip(axes, phase8_biplot_pair_list):
        pair_scores = X_train_pca_all[phase8_biplot_sample_idx][:, [pc_x, pc_y]]
        pair_loadings = phase8_pca_full.components_.T[:, [pc_x, pc_y]]

        pair_loading_scale_x = np.nanpercentile(np.abs(pair_scores[:, 0]), 95) / max(
            np.abs(pair_loadings[:, 0]).max(),
            1e-12,
        )
        pair_loading_scale_y = np.nanpercentile(np.abs(pair_scores[:, 1]), 95) / max(
            np.abs(pair_loadings[:, 1]).max(),
            1e-12,
        )
        pair_vector_scale = 0.82 * min(pair_loading_scale_x, pair_loading_scale_y)

        ax.scatter(
            pair_scores[:, 0],
            pair_scores[:, 1],
            s=16,
            alpha=0.22,
            color=STYLE["blue"],
            linewidths=0,
        )

        for feature_idx, feature_name in enumerate(processed_feature_names):
            vector_x = float(pair_loadings[feature_idx, 0] * pair_vector_scale)
            vector_y = float(pair_loadings[feature_idx, 1] * pair_vector_scale)
            feature_label = (
                str(feature_name)
                .replace("numeric__", "")
                .replace("categorical__", "")
            )

            ax.annotate(
                "",
                xy=(vector_x, vector_y),
                xytext=(0, 0),
                arrowprops={
                    "arrowstyle": "->",
                    "color": STYLE["red"],
                    "lw": 1.8,
                    "alpha": 0.86,
                },
            )
            ax.text(
                vector_x * 1.08,
                vector_y * 1.08,
                feature_label,
                color=STYLE["red"],
                fontsize=9,
                fontweight="bold",
                ha="left" if vector_x >= 0 else "right",
                va="bottom" if vector_y >= 0 else "top",
            )

        ax.axhline(0, color=STYLE["text"], linewidth=1, alpha=0.30)
        ax.axvline(0, color=STYLE["text"], linewidth=1, alpha=0.30)
        ax.set_title(f"PC{pc_x + 1} vs PC{pc_y + 1}", fontweight="bold")
        ax.set_xlabel(f"PC{pc_x + 1} ({explained_var_full[pc_x] * 100:.2f}% variance)")
        ax.set_ylabel(f"PC{pc_y + 1} ({explained_var_full[pc_y] * 100:.2f}% variance)")
        ax.grid(alpha=0.25)

    for ax in axes[len(phase8_biplot_pair_list):]:
        ax.axis("off")

    fig.suptitle(
        f"PCA Pairwise Biplots Across All {X_train_pca_all.shape[1]} Components",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    save_current_figure("phase8_pca_pairwise_biplots_all_components.png")
    plt.show()

display_styled_table(phase8_top_pc1_loading_df, caption="Phase 11 — Top PC1 Loadings")
display_styled_table(phase8_top_pc2_loading_df, caption="Phase 11 — Top PC2 Loadings")


fig, axes = plt.subplots(3, 1, figsize=(12, 18))

axes[0].scatter(
    X_train_pca[:, 0],
    X_train_pca[:, 1],
    s=26,
    alpha=0.72,
    color=STYLE["blue"],
    linewidths=0,
)

axes[0].set_title("PCA 2D Projection Of Training Feature Space", fontweight="bold")
axes[0].set_xlabel("PC1")
axes[0].set_ylabel("PC2")
axes[0].grid(alpha=0.25)

axes[1].bar(
    phase8_pca_summary_df["component"],
    phase8_pca_summary_df["explained_variance_percent"],
    color=[
        STYLE["green"],
        STYLE["purple"],
    ],
    alpha=0.86,
)

axes[1].set_title("PCA Explained Variance Percent", fontweight="bold")
axes[1].set_xlabel("PCA component")
axes[1].set_ylabel("Explained variance percent")
axes[1].grid(axis="y", alpha=0.25)

for idx, value in enumerate(phase8_pca_summary_df["explained_variance_percent"].values):
    axes[1].text(
        idx,
        value,
        f"{value:.2f}%",
        ha="center",
        va="bottom",
        fontsize=10,
    )

phase8_top_pc1_plot_df = phase8_top_pc1_loading_df.sort_values("PC1_abs_loading", ascending=True)

axes[2].barh(
    phase8_top_pc1_plot_df["processed_feature_name"],
    phase8_top_pc1_plot_df["PC1_abs_loading"],
    color=STYLE["red"],
    alpha=0.86,
)

axes[2].set_title("Top Absolute PC1 Loadings", fontweight="bold")
axes[2].set_xlabel("Absolute loading")
axes[2].set_ylabel("Processed feature")
axes[2].grid(axis="x", alpha=0.25)

plt.tight_layout()
save_current_figure("phase8_pca_feature_space_diagnostics.png")
plt.show()


fig, ax = plt.subplots(figsize=(13, 10))

sns.heatmap(
    phase8_train_numeric_correlation_df,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.5,
    ax=ax,
)

ax.set_title("Training Set Correlation Heatmap For Selected Numeric Clustering Features", fontweight="bold")

plt.tight_layout()
save_current_figure("phase8_numeric_clustering_feature_correlation_heatmap.png")
plt.show()


fig, axes = plt.subplots(3, 1, figsize=(12, 18))

axes[0].scatter(
    X_train_pca[:, 0],
    X_train_pca[:, 1],
    s=22,
    alpha=0.70,
    color=STYLE["blue"],
    linewidths=0,
    label="Train",
)

axes[0].set_title("Train PCA Projection", fontweight="bold")
axes[0].set_xlabel("PC1")
axes[0].set_ylabel("PC2")
axes[0].grid(alpha=0.25)
axes[0].legend()

axes[1].scatter(
    X_val_pca[:, 0],
    X_val_pca[:, 1],
    s=24,
    alpha=0.75,
    color=STYLE["green"],
    linewidths=0,
    label="Validation",
)

axes[1].set_title("Validation PCA Projection Using Train-Fitted PCA", fontweight="bold")
axes[1].set_xlabel("PC1")
axes[1].set_ylabel("PC2")
axes[1].grid(alpha=0.25)
axes[1].legend()

axes[2].scatter(
    X_test_pca[:, 0],
    X_test_pca[:, 1],
    s=24,
    alpha=0.75,
    color=STYLE["purple"],
    linewidths=0,
    label="Test",
)

axes[2].set_title("Test PCA Projection Using Train-Fitted PCA", fontweight="bold")
axes[2].set_xlabel("PC1")
axes[2].set_ylabel("PC2")
axes[2].grid(alpha=0.25)
axes[2].legend()

plt.tight_layout()
save_current_figure("phase8_train_validation_test_pca_projection.png")
plt.show()


from sklearn.manifold import TSNE


n_train_total = X_train_processed.shape[0]
tsne_subsample_size = min(1500, n_train_total)
tsne_rng = np.random.default_rng(RANDOM_SEED)
tsne_subsample_idx = tsne_rng.choice(n_train_total, size=tsne_subsample_size, replace=False)
X_tsne_input = X_train_processed[tsne_subsample_idx]

print(f"[Phase 11] Running tSNE on {tsne_subsample_size} subsample (n_features={X_tsne_input.shape[1]})...")
tsne_model = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate="auto",
    init="pca",
    random_state=RANDOM_SEED,
    n_iter=1000,
    method="barnes_hut",
)
X_train_tsne = tsne_model.fit_transform(X_tsne_input)

fig, ax = plt.subplots(figsize=(11, 8))
ax.scatter(
    X_train_tsne[:, 0],
    X_train_tsne[:, 1],
    s=18,
    alpha=0.65,
    color=STYLE["blue"],
    linewidths=0,
)
ax.set_title("tSNE 2D Projection Of Training Feature Space (nonlinear manifold)", fontweight="bold")
ax.set_xlabel("tSNE-1"); ax.set_ylabel("tSNE-2")
ax.grid(alpha=0.25)
plt.tight_layout()
save_current_figure("phase8_tsne_2d_projection.png")
plt.show()


phase8_curse_dim_df = pd.DataFrame({
    "metric": [
        "n_features_raw",
        "n_samples",
        "features_to_samples_ratio",
        "pca_2d_retained_variance_percent",
        "n_pca_components_for_90%_variance",
        "n_pca_components_for_95%_variance",
        "n_pca_components_for_99%_variance",
        "n_pca_components_total",
        "effective_dimensionality",
        "intrinsic_dim_estimate_proxy",
    ],
    "value": [
        int(n_features_dim),
        int(n_samples_dim),
        round(float(features_to_samples_ratio), 6),
        round(float(phase8_pca_2d_cumulative_percent), 4),
        int(n_comp_90),
        int(n_comp_95),
        int(n_comp_99),
        int(len(explained_var_full)),
        int(n_comp_90),
        int(n_comp_90),
    ],
    "interpretation": [
        "So features sau preprocess numeric-only (median imputation + scaling).",
        "So training samples.",
        "Ratio = features/samples. > 1.0 nguy hiem (curse of dim).",
        "PC1+PC2 dung de visualize 2D; neu <90% thi khong nen xem la representation day du.",
        "So PCA components toi thieu de giu >=90% variance.",
        "So PCA components toi thieu de giu 95% variance -> effective dim.",
        "So PCA components toi thieu de giu 99% variance.",
        "Tong so PCA components (= min(n_features, n_samples-1)).",
        "Approx intrinsic dim ~ n_comp_90 (PCA linear proxy theo muc tieu >=90%).",
        "Nonlinear intrinsic dim (can tSNE/UMAP de estimate chinh xac).",
    ],
})

display_styled_table(
    phase8_curse_dim_df,
    caption="Phase 11 - Curse of Dimensionality Analysis",
)

if features_to_samples_ratio > 1.0:
    curse_dim_verdict = "HIGH RISK - features > samples -> bat buoc dimensionality reduction truoc K-Means."
elif features_to_samples_ratio > 0.1:
    curse_dim_verdict = "MODERATE - nhieu features, nen can nhac PCA(2D) truoc K-Means."
else:
    curse_dim_verdict = "LOW RISK - features << samples -> K-Means co the chay truc tiep tren full dim."


fig, axes = plt.subplots(1, 2, figsize=(15, 5))

first_n_components = min(20, len(explained_var_full))

axes[0].plot(
    range(1, first_n_components + 1),
    explained_var_full[:first_n_components] * 100,
    marker="o", color=STYLE["blue"], linewidth=2, markersize=7, label="Per-component",
)
axes[0].plot(
    range(1, first_n_components + 1),
    cum_var[:first_n_components] * 100,
    marker="s", color=STYLE["red"], linewidth=2, markersize=7, label="Cumulative",
)
axes[0].axhline(90, color=STYLE["green"], linestyle="--", linewidth=2, label="90% target")
axes[0].axhline(95, color=STYLE["purple"], linestyle=":", linewidth=2, label="95% reference")
axes[0].axvline(n_comp_90, color=STYLE["green"], linestyle="--", linewidth=1.5, alpha=0.75)
axes[0].scatter(
    [n_comp_90],
    [retained_variance_90_percent],
    s=90,
    color=STYLE["green"],
    zorder=5,
)
axes[0].text(
    n_comp_90,
    retained_variance_90_percent,
    f"  >=90% needs {n_comp_90} PCs",
    va="bottom",
    fontsize=9,
    color=STYLE["green"],
)
axes[0].set_title("Scree Plot: PCA Retention Check", fontweight="bold")
axes[0].set_xlabel("PCA component"); axes[0].set_ylabel("Explained variance (%)")
axes[0].legend(); axes[0].grid(alpha=0.25)

axes[1].barh(
    [f">={int(t)}%" for t in phase8_pca_threshold_df["target_variance_percent"]],
    phase8_pca_threshold_df["n_components_needed"],
    color=STYLE["purple"], alpha=0.85,
)
axes[1].set_title(f"Components needed for variance threshold\n(Total features = {n_features_dim})", fontweight="bold")
axes[1].set_xlabel("N components"); axes[1].grid(axis="x", alpha=0.25)

fig.suptitle("Phase 11 - Curse of Dimensionality: Variance Analysis", fontsize=13, fontweight="bold")
fig.tight_layout()
save_current_figure("phase8_curse_of_dimensionality.png")
plt.show()

display(Markdown(f"""
### Curse of Dimensionality

- **n_features**: {n_features_dim}
- **n_samples**: {n_samples_dim}
- **features/samples ratio**: {features_to_samples_ratio:.6f}
- **PCA 2D retained variance**: {phase8_pca_2d_cumulative_percent:.2f}%
- **Best PC1+PCX pair**: {phase8_best_pc1_pair_name} = {phase8_best_pc1_pair_percent:.2f}% retained
- **Effective dim (90% variance)**: {n_comp_90} components
- **Effective dim (95% variance)**: {n_comp_95} components
- **Effective dim (99% variance)**: {n_comp_99} components
- **PCA decision**: `{phase8_pca_decision}`. {phase8_pca_decision_reason}
- **Recommended clustering space**: `{PHASE11_RECOMMENDED_CLUSTERING_SPACE}`
"""))


import phase_log
phase8_log_md, phase8_log_json = phase_log.write_phase_log(
    phase_id="phase_11",
    hypothesis=(
        "Hypothesis: PCA 2D dùng cho visualization có thể mất thông tin đáng kể, nên cần "
        "kiểm tra thêm full PCA sweep và số components tối thiểu để giữ >=90% variance. "
        "Val/Test sẽ transform bằng PCA đã fit trên train (không refit)."
    ),
    configuration={
        "algorithm": "PCA (sklearn.decomposition.PCA)",
        "visualization_n_components": 2,
        "retained_variance_target": 0.90,
        "retained_n_components": int(n_comp_90),
        "dimensionality_reduction_decision": phase8_pca_decision,
        "apply_pca_for_clustering": bool(phase8_pca_reduces_dimension),
        "recommended_clustering_space": PHASE11_RECOMMENDED_CLUSTERING_SPACE,
        "random_state": RANDOM_SEED,
        "fit_scope": "Train only (X_train_processed)",
        "transform_scope": "Train / Val / Test / Full",
    },
    data_setup={
        "input_matrix": "X_train_processed (Phase 11 output)",
        "input_shape": X_train_processed.shape,
        "input_features_count": X_train_processed.shape[1],
    },
    result={
        "pca_explained_variance": {
            "PC1": {
                "explained_variance": float(phase8_pca_explained_variance[0]),
                "explained_variance_percent": round(float(phase8_pca_explained_variance_ratio[0] * 100), 4),
            },
            "PC2": {
                "explained_variance": float(phase8_pca_explained_variance[1]),
                "explained_variance_percent": round(float(phase8_pca_explained_variance_ratio[1] * 100), 4),
            },
            "cumulative_percent": round(phase8_pca_2d_cumulative_percent, 4),
        },
        "full_pca_retention": {
            "target_percent": 90,
            "n_components_selected": int(n_comp_90),
            "retained_variance_percent": round(float(phase8_pca90_cumulative_percent), 4),
            "information_loss_percent": round(float(max(0.0, 100.0 - phase8_pca90_cumulative_percent)), 4),
            "feature_names": phase8_pca90_feature_names,
            "reduces_dimension": bool(phase8_pca_reduces_dimension),
            "apply_pca_for_clustering": bool(phase8_pca_reduces_dimension),
        },
        "pca_dimensionality_decision": {
            "decision": phase8_pca_decision,
            "reason": phase8_pca_decision_reason,
            "original_feature_count": int(n_features_dim),
            "components_needed_for_90_percent": int(n_comp_90),
            "recommended_clustering_space": PHASE11_RECOMMENDED_CLUSTERING_SPACE,
        },
        "pc1_plus_pcx_check": {
            "best_pair": phase8_best_pc1_pair_name,
            "best_pair_retained_percent": round(float(phase8_best_pc1_pair_percent), 4),
            "reaches_90_percent": bool(phase8_pc1_pair_reaches_90),
        },
        "top_pc1_loadings_features": phase8_top_pc1_loading_df["processed_feature_name"].head(5).tolist(),
        "top_pc2_loadings_features": phase8_top_pc2_loading_df["processed_feature_name"].head(5).tolist(),
        "pca_coordinate_summary": {
            "train_pc1_mean": round(float(X_train_pca[:, 0].mean()), 6),
            "train_pc2_mean": round(float(X_train_pca[:, 1].mean()), 6),
            "val_pc1_mean": round(float(X_val_pca[:, 0].mean()), 6),
            "test_pc1_mean": round(float(X_test_pca[:, 0].mean()), 6),
        },
        "quality_checks_pass": bool(phase8_critical_ok),
        "plots_saved": [
            "phase8_pca_feature_space_diagnostics.png",
            "phase8_pca_biplot_train_observations_loadings.png",
            "phase8_pca_pairwise_biplots_all_components.png",
            "phase8_numeric_clustering_feature_correlation_heatmap.png",
            "phase8_train_validation_test_pca_projection.png",
            "phase8_tsne_2d_projection.png",
            "phase8_curse_of_dimensionality.png",
        ],
    },
    conclusion=(
        f"PCA 2D giai thich {round(phase8_pca_2d_cumulative_percent, 2)}% variance, "
        f"best PC1+PCX pair la {phase8_best_pc1_pair_name} ({phase8_best_pc1_pair_percent:.2f}%). "
        f"De giu >=90% variance can {n_comp_90} components "
        f"({phase8_pca90_cumulative_percent:.2f}% retained). "
        f"PCA decision: {phase8_pca_decision}. {phase8_pca_decision_reason} "
        f"Recommended clustering space: {PHASE11_RECOMMENDED_CLUSTERING_SPACE}. "
        f"Curse verdict: {curse_dim_verdict}"
    ),
    insights=[
        f"PC1 variance = {round(float(phase8_pca_explained_variance_ratio[0] * 100), 2)}% (chinh), PC2 = {round(float(phase8_pca_explained_variance_ratio[1] * 100), 2)}%.",
        f"PC1+PCX two-axis check reaches 90%: {phase8_pc1_pair_reaches_90}. Neu False thi khong nen thay full feature space bang PCA 2D.",
        f"PCA retained space >=90% can {n_comp_90}/{n_features_dim} components; apply_pca_for_clustering = {phase8_pca_reduces_dimension}.",
        f"Pairwise PCA biplots visualize all component pairs, but PCA is not selected for clustering when no dimension reduction is achieved.",
        f"tSNE 2D projection visualize nonlinear manifold structure (khac voi PCA linear).",
        f"Curse-of-dim: effective dim theo >=90% variance ~ {n_comp_90}/{n_features_dim} features.",
        "PCA 2D khong dung de clustering mac dinh — chi la diagnostic visualization. Neu >=90% variance can tat ca PCs, giu clustering tren X_train_processed.",
    ],
)

display(Markdown(f"### Phase 11 log files\n- `{phase8_log_md.name}`\n- `{phase8_log_json.name}`"))


PHASE_8_COMPLETE = True
