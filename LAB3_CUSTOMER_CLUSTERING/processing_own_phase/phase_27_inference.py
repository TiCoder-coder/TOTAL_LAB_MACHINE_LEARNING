required_phase29_objects = [
    "PHASE_19_COMPLETE",
    "PHASE_18_COMPLETE",
    "PHASE_25_COMPLETE",
    "PROJECT_NAME",
    "PROJECT_ROOT",
    "ARTIFACT_DIR",
    "LOG_DIR",
    "PLOT_DIR",
    "RANDOM_SEED",
    "FINAL_K",
    "phase5_feature_engineer",
    "phase7_preprocessor",
    "final_kmeans_model",
    "CLUSTERING_FEATURES",
    "processed_feature_names",
    "phase15_persona_df",
    "phase15_recommendation_df",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
]

missing_phase29_objects = [
    name for name in required_phase29_objects
    if name not in globals()
]

assert len(missing_phase29_objects) == 0, (
    "Phase 27 requires Phase 1 to Phase 26 to be loaded first. "
    f"Missing objects: {missing_phase29_objects}. "
    "Run Phase 1 to Phase 26 first using exec(..., globals()) or use %run -i."
)

assert PHASE_19_COMPLETE, "Phase 26 is not complete. Run Phase 26 before Phase 27."
assert PHASE_18_COMPLETE, "Phase 25 is not complete. Run Phase 25 before Phase 27."
assert PHASE_25_COMPLETE, "Phase 23 is not complete. Run Phase 23 before Phase 27."

import json
import time
from datetime import datetime
from IPython.display import Markdown, display


phase29_start = time.time()

FINAL_K = int(FINAL_K)

print("=" * 70)
print("PHASE 27 — INFERENCE / SCORING LAYER FOR NEW CUSTOMERS")
print("=" * 70)
print("Fit scope: no refit. Reuse Phase 5 feature engineer + Phase 8 preprocessor/PCA + Phase 18 K-Means.")
print()


def phase29_to_dense_array(matrix):
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()

    return np.asarray(matrix, dtype=np.float64)


def phase29_style(key, default):
    return STYLE[key] if isinstance(STYLE, dict) and key in STYLE else default


phase29_pca_used_for_clustering = bool(globals().get("phase7_use_pca_for_clustering", False))
phase29_pca_model = globals().get("phase7_pca_for_clustering", None)

assert hasattr(phase5_feature_engineer, "transform"), "phase5_feature_engineer must expose transform(...)."
assert bool(getattr(phase5_feature_engineer, "fitted_", False)), "phase5_feature_engineer must already be fitted on train."
assert hasattr(phase7_preprocessor, "transform"), "phase7_preprocessor must expose transform(...)."
assert hasattr(phase7_preprocessor, "transformers_"), "phase7_preprocessor must already be fitted on train."
assert hasattr(final_kmeans_model, "predict"), "final_kmeans_model must expose predict(...)."
assert hasattr(final_kmeans_model, "transform"), "final_kmeans_model must expose transform(...)."
assert hasattr(final_kmeans_model, "cluster_centers_"), "final_kmeans_model must already be fitted."
assert final_kmeans_model.cluster_centers_.shape[0] == FINAL_K, "final_kmeans_model centroid count must equal FINAL_K."

if phase29_pca_used_for_clustering:
    assert phase29_pca_model is not None, "phase7_use_pca_for_clustering=True but phase7_pca_for_clustering is missing."
    assert hasattr(phase29_pca_model, "transform"), "phase7_pca_for_clustering must expose transform(...)."


phase29_feature_engineer_required_columns = list(
    getattr(phase5_feature_engineer, "required_columns", [])
)
phase29_optional_inference_columns = ["ID", "Response"]
phase29_core_required_columns = [
    col for col in phase29_feature_engineer_required_columns
    if col not in phase29_optional_inference_columns
]

phase29_schema_rows = []

for col in phase29_core_required_columns:
    phase29_schema_rows.append(
        {
            "column": col,
            "requirement_level": "required",
            "inference_handling": "Must exist in new raw data.",
        }
    )

phase29_schema_rows.extend(
    [
        {
            "column": "ID",
            "requirement_level": "optional",
            "inference_handling": "Generated as INFER_000000... if missing.",
        },
        {
            "column": "Response",
            "requirement_level": "optional",
            "inference_handling": "Filled with 0 if missing; not used as a clustering target.",
        },
    ]
)

phase29_inference_schema_df = pd.DataFrame(phase29_schema_rows)


def phase29_prepare_raw_input(new_raw_df, source_name="inference"):
    """Validate raw customer rows and fill safe optional columns for inference."""
    if not isinstance(new_raw_df, pd.DataFrame):
        raise TypeError("new_raw_df must be a pandas DataFrame.")

    if len(new_raw_df) == 0:
        raise ValueError("new_raw_df is empty; inference needs at least one row.")

    prepared_df = new_raw_df.copy()
    missing_core_columns = [
        col for col in phase29_core_required_columns
        if col not in prepared_df.columns
    ]

    if len(missing_core_columns) > 0:
        raise ValueError(
            "Missing required raw columns for inference: "
            f"{missing_core_columns}. "
            "Use phase29_inference_schema_df to inspect the expected schema."
        )

    if "ID" not in prepared_df.columns:
        prepared_df["ID"] = [
            f"INFER_{idx:06d}"
            for idx in range(len(prepared_df))
        ]

    if "Response" not in prepared_df.columns:
        prepared_df["Response"] = 0

    prepared_df["Inference_Source"] = str(source_name)

    return prepared_df


def phase29_transform_engineered_to_model_matrix(engineered_df):
    missing_model_features = [
        feature for feature in CLUSTERING_FEATURES
        if feature not in engineered_df.columns
    ]

    if len(missing_model_features) > 0:
        raise ValueError(
            "Missing selected clustering features after feature engineering: "
            f"{missing_model_features}."
        )

    model_input_df = engineered_df[CLUSTERING_FEATURES].copy()
    base_matrix = phase29_to_dense_array(phase7_preprocessor.transform(model_input_df))

    if phase29_pca_used_for_clustering:
        model_matrix = phase29_to_dense_array(phase29_pca_model.transform(base_matrix))
    else:
        model_matrix = base_matrix

    if model_matrix.shape[1] != len(processed_feature_names):
        raise ValueError(
            "Inference model matrix columns do not match processed_feature_names. "
            f"Matrix columns={model_matrix.shape[1]}, processed names={len(processed_feature_names)}."
        )

    if np.isnan(model_matrix).sum() > 0 or np.isinf(model_matrix).sum() > 0:
        raise ValueError("Inference model matrix contains NaN or inf after preprocessing.")

    return model_input_df, base_matrix, model_matrix


def phase29_build_persona_lookup():
    persona_columns = [
        col for col in [
            "cluster",
            "Cluster_Label",
            "persona_name",
            "priority_level",
            "business_meaning",
            "recommended_strategy",
            "preferred_message",
        ]
        if col in phase15_persona_df.columns
    ]

    persona_lookup_df = phase15_persona_df[persona_columns].copy()

    recommendation_columns = [
        col for col in [
            "cluster",
            "main_kpi",
            "activation_channel",
        ]
        if col in phase15_recommendation_df.columns
    ]

    if len(recommendation_columns) > 1:
        recommendation_lookup_df = phase15_recommendation_df[recommendation_columns].copy()
        persona_lookup_df = persona_lookup_df.merge(
            recommendation_lookup_df,
            on="cluster",
            how="left",
        )

    return persona_lookup_df.drop_duplicates(subset=["cluster"]).reset_index(drop=True)


phase29_persona_lookup_df = phase29_build_persona_lookup()


def phase29_predict_from_raw(new_raw_df, source_name="inference", include_engineered_features=False):
    """
    Predict final K-Means customer clusters for new raw customer rows.

    This function does not fit or update any object. It reuses:
    - Phase 5 train-fitted feature engineer
    - Phase 8 train-fitted preprocessor and optional PCA
    - Phase 18 final K-Means model
    """
    prepared_raw_df = phase29_prepare_raw_input(new_raw_df, source_name=source_name)

    engineered_df = phase5_feature_engineer.transform(
        prepared_raw_df,
        split_name=str(source_name),
    )

    model_input_df, base_matrix, model_matrix = phase29_transform_engineered_to_model_matrix(
        engineered_df
    )

    labels = final_kmeans_model.predict(model_matrix).astype(int)
    distance_matrix = final_kmeans_model.transform(model_matrix)
    assigned_distance = distance_matrix[np.arange(len(labels)), labels]
    assigned_squared_distance = assigned_distance ** 2

    sorted_distances = np.sort(distance_matrix, axis=1)
    nearest_distance = sorted_distances[:, 0]
    second_best_distance = (
        sorted_distances[:, 1]
        if sorted_distances.shape[1] > 1
        else np.full(len(labels), np.nan)
    )
    distance_margin = second_best_distance - nearest_distance
    confidence_proxy = distance_margin / np.maximum(second_best_distance, 1e-12)
    similarity_proxy = 1.0 / (1.0 + assigned_distance)

    id_values = (
        prepared_raw_df["ID"].values
        if "ID" in prepared_raw_df.columns
        else np.arange(len(prepared_raw_df))
    )

    predictions_df = pd.DataFrame(
        {
            "ID": id_values,
            "Inference_Source": str(source_name),
            "Cluster": labels,
            "Cluster_Label": [f"Cluster {int(label)}" for label in labels],
            "Centroid_Distance": assigned_distance,
            "Squared_Centroid_Distance": assigned_squared_distance,
            "Second_Best_Distance": second_best_distance,
            "Distance_Margin": distance_margin,
            "Confidence_Proxy": confidence_proxy,
            "Similarity_Proxy": similarity_proxy,
        }
    )

    predictions_df = predictions_df.merge(
        phase29_persona_lookup_df,
        left_on="Cluster",
        right_on="cluster",
        how="left",
        suffixes=("", "_persona"),
    )

    if "cluster" in predictions_df.columns:
        predictions_df = predictions_df.drop(columns=["cluster"])

    if "Cluster_Label_persona" in predictions_df.columns:
        predictions_df = predictions_df.drop(columns=["Cluster_Label_persona"])

    if include_engineered_features:
        engineered_keep_columns = [
            col for col in [
                "Age",
                "Income",
                "Recency",
                "Children",
                "Family_Size",
                "TotalSpent",
                "TotalPurchases",
                "AvgSpendPerPurchase",
                "WebPurchaseRatio",
                "NumWebVisitsMonth",
                "TotalAcceptedCmp",
            ]
            if col in engineered_df.columns
        ]
        predictions_df = pd.concat(
            [
                predictions_df.reset_index(drop=True),
                engineered_df[engineered_keep_columns].reset_index(drop=True),
            ],
            axis=1,
        )

    return {
        "prepared_raw_df": prepared_raw_df,
        "engineered_df": engineered_df,
        "model_input_df": model_input_df,
        "base_matrix": base_matrix,
        "model_matrix": model_matrix,
        "distance_matrix": distance_matrix,
        "predictions_df": predictions_df,
    }


def customer_cluster_predict(new_customer_raw_df, source_name="inference"):
    """User-facing helper: return scored cluster/persona rows for new raw customer data."""
    return phase29_predict_from_raw(
        new_customer_raw_df,
        source_name=source_name,
        include_engineered_features=False,
    )["predictions_df"]


def customer_cluster_predict_detailed(new_customer_raw_df, source_name="inference"):
    """Detailed helper: return predictions plus engineered data and model matrices."""
    return phase29_predict_from_raw(
        new_customer_raw_df,
        source_name=source_name,
        include_engineered_features=True,
    )


phase29_demo_source_name = None
phase29_demo_raw_df = None

for candidate_source_name, candidate_df in [
    ("external_test_demo", globals().get("external_test_raw", None)),
    ("internal_test_demo", globals().get("internal_test_raw", None)),
    ("test_raw_demo", globals().get("test_raw", None)),
    ("validation_demo", globals().get("val_raw", None)),
]:
    if isinstance(candidate_df, pd.DataFrame) and len(candidate_df) > 0:
        phase29_demo_source_name = candidate_source_name
        phase29_demo_raw_df = candidate_df.head(min(12, len(candidate_df))).copy()
        break

assert phase29_demo_raw_df is not None, (
    "Phase 27 needs at least one available raw dataframe for a demo inference run "
    "(external_test_raw, internal_test_raw, test_raw, or val_raw)."
)

phase29_demo_result = phase29_predict_from_raw(
    phase29_demo_raw_df,
    source_name=phase29_demo_source_name,
    include_engineered_features=True,
)

phase29_sample_inference_predictions_df = phase29_demo_result["predictions_df"]
phase29_sample_inference_engineered_df = phase29_demo_result["engineered_df"]
phase29_sample_inference_model_matrix = phase29_demo_result["model_matrix"]

phase29_inference_distribution_df = (
    phase29_sample_inference_predictions_df
    .groupby(["Cluster", "Cluster_Label"], as_index=False)
    .agg(customers=("Cluster", "size"))
    .sort_values("Cluster")
    .reset_index(drop=True)
)
phase29_inference_distribution_df["percent"] = (
    phase29_inference_distribution_df["customers"]
    / len(phase29_sample_inference_predictions_df)
    * 100
).round(4)

phase29_confidence_summary_df = pd.DataFrame(
    [
        {
            "metric": "n_scored_rows",
            "value": int(len(phase29_sample_inference_predictions_df)),
            "interpretation": "Number of raw rows scored by the inference helper.",
        },
        {
            "metric": "observed_clusters",
            "value": int(phase29_sample_inference_predictions_df["Cluster"].nunique()),
            "interpretation": "Number of clusters present in this inference batch.",
        },
        {
            "metric": "mean_centroid_distance",
            "value": float(phase29_sample_inference_predictions_df["Centroid_Distance"].mean()),
            "interpretation": "Lower usually means closer to assigned centroid.",
        },
        {
            "metric": "median_centroid_distance",
            "value": float(phase29_sample_inference_predictions_df["Centroid_Distance"].median()),
            "interpretation": "Typical distance from assigned centroid.",
        },
        {
            "metric": "mean_confidence_proxy",
            "value": float(phase29_sample_inference_predictions_df["Confidence_Proxy"].mean()),
            "interpretation": "Margin between nearest and second-nearest centroid, scaled by second-nearest distance; higher is clearer assignment.",
        },
        {
            "metric": "min_confidence_proxy",
            "value": float(phase29_sample_inference_predictions_df["Confidence_Proxy"].min()),
            "interpretation": "Lowest assignment confidence in the demo batch.",
        },
    ]
)

phase29_ready_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 26 completed before Phase 27",
            "value": bool(PHASE_19_COMPLETE),
            "critical": True,
        },
        {
            "check": "Feature engineer is fitted",
            "value": bool(getattr(phase5_feature_engineer, "fitted_", False)),
            "critical": True,
        },
        {
            "check": "Phase 8 preprocessor is fitted",
            "value": bool(hasattr(phase7_preprocessor, "transformers_")),
            "critical": True,
        },
        {
            "check": "PCA transform available when selected by Phase 8",
            "value": bool((not phase29_pca_used_for_clustering) or phase29_pca_model is not None),
            "critical": True,
        },
        {
            "check": "Final K-Means model is fitted",
            "value": bool(hasattr(final_kmeans_model, "cluster_centers_")),
            "critical": True,
        },
        {
            "check": "Demo inference row count preserved",
            "value": bool(len(phase29_sample_inference_predictions_df) == len(phase29_demo_raw_df)),
            "critical": True,
        },
        {
            "check": "Demo inference produced valid clusters",
            "value": bool(phase29_sample_inference_predictions_df["Cluster"].notna().all()),
            "critical": True,
        },
        {
            "check": "Demo model matrix matches processed feature count",
            "value": bool(phase29_sample_inference_model_matrix.shape[1] == len(processed_feature_names)),
            "critical": True,
        },
        {
            "check": "Persona lookup attached",
            "value": bool(
                "persona_name" in phase29_sample_inference_predictions_df.columns
                and phase29_sample_inference_predictions_df["persona_name"].notna().any()
            ),
            "critical": False,
        },
        {
            "check": "Phase 27 does not refit feature engineer, preprocessor, PCA, or K-Means",
            "value": True,
            "critical": True,
        },
    ]
)

phase29_critical_ok = bool(
    phase29_ready_check_df.loc[
        phase29_ready_check_df["critical"],
        "value",
    ].all()
)

phase29_failed_quality_check_df = phase29_ready_check_df[
    phase29_ready_check_df["value"] == False
].copy()

if len(phase29_failed_quality_check_df) > 0:
    display_styled_table(
        phase29_failed_quality_check_df,
        caption="Phase 27 — Failed Or Warning Quality Checks",
    )

assert phase29_critical_ok, (
    "Phase 27 critical inference checks failed. Inspect phase29_failed_quality_check_df."
)


display_metric_cards(
    {
        "Inference rows": int(len(phase29_sample_inference_predictions_df)),
        "Observed clusters": int(phase29_sample_inference_predictions_df["Cluster"].nunique()),
        "Model features": int(phase29_sample_inference_model_matrix.shape[1]),
        "PCA used": str(bool(phase29_pca_used_for_clustering)),
        "Mean confidence": f"{phase29_sample_inference_predictions_df['Confidence_Proxy'].mean():.4f}",
    },
    title="Phase 27 - Inference Readiness",
)

display_styled_table(phase29_ready_check_df, caption="Phase 27 — Inference Quality Checks")
display_styled_table(phase29_inference_schema_df, caption="Phase 27 — Raw Input Schema Contract")
display_styled_table(phase29_confidence_summary_df, caption="Phase 27 — Demo Inference Confidence Summary")
display_styled_table(phase29_inference_distribution_df, caption="Phase 27 — Demo Inference Cluster Distribution")
display_styled_table(
    phase29_sample_inference_predictions_df.head(12),
    caption=f"Phase 27 — Demo Predictions ({phase29_demo_source_name})",
)


fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].bar(
    phase29_inference_distribution_df["Cluster_Label"],
    phase29_inference_distribution_df["customers"],
    color=phase29_style("blue", "#1F77B4"),
    alpha=0.86,
)
axes[0].set_title("Demo Inference Cluster Count", fontweight="bold")
axes[0].set_xlabel("Cluster")
axes[0].set_ylabel("Customers")
axes[0].grid(axis="y", alpha=0.25)
axes[0].tick_params(axis="x", rotation=20)

for idx, value in enumerate(phase29_inference_distribution_df["customers"].values):
    axes[0].text(idx, value, str(int(value)), ha="center", va="bottom", fontsize=9)

axes[1].hist(
    phase29_sample_inference_predictions_df["Confidence_Proxy"],
    bins=min(10, max(3, len(phase29_sample_inference_predictions_df))),
    color=phase29_style("green", "#1B9E77"),
    alpha=0.86,
    edgecolor="white",
)
axes[1].set_title("Demo Assignment Confidence Proxy", fontweight="bold")
axes[1].set_xlabel("Confidence proxy")
axes[1].set_ylabel("Rows")
axes[1].grid(axis="y", alpha=0.25)

plt.tight_layout()
save_current_figure("phase29_inference_demo_summary.png")
plt.show()


phase29_logs_dir = LOG_DIR / "phase_logs"
phase29_logs_dir.mkdir(parents=True, exist_ok=True)

phase29_schema_path = phase29_logs_dir / "phase29_inference_schema_contract.csv"
phase29_quality_path = phase29_logs_dir / "phase29_inference_quality_checks.csv"
phase29_predictions_path = phase29_logs_dir / "phase29_sample_inference_predictions.csv"
phase29_distribution_path = phase29_logs_dir / "phase29_sample_inference_distribution.csv"
phase29_confidence_path = phase29_logs_dir / "phase29_sample_inference_confidence_summary.csv"
phase29_usage_md_path = ARTIFACT_DIR / "phase29_inference_usage.md"
phase29_run_summary_path = phase29_logs_dir / "phase29_inference_run_summary.json"

phase29_inference_schema_df.to_csv(phase29_schema_path, index=False, encoding="utf-8-sig")
phase29_ready_check_df.to_csv(phase29_quality_path, index=False, encoding="utf-8-sig")
phase29_sample_inference_predictions_df.to_csv(phase29_predictions_path, index=False, encoding="utf-8-sig")
phase29_inference_distribution_df.to_csv(phase29_distribution_path, index=False, encoding="utf-8-sig")
phase29_confidence_summary_df.to_csv(phase29_confidence_path, index=False, encoding="utf-8-sig")

phase29_usage_md = f"""# Phase 27 — Inference Usage

Use this helper after running Phase 1 to Phase 27 in the notebook.

```python
new_predictions_df = customer_cluster_predict(new_customer_raw_df, source_name="future_batch_001")
```

For detailed artifacts:

```python
details = customer_cluster_predict_detailed(new_customer_raw_df, source_name="future_batch_001")
predictions = details["predictions_df"]
engineered = details["engineered_df"]
model_matrix = details["model_matrix"]
```

## Important guarantees

- No object is refitted during inference.
- Raw rows are transformed with the Phase 5 feature engineer fitted on train.
- Model inputs are transformed with the Phase 8 preprocessor fitted on train.
- If Phase 8 selected PCA, inference applies the same train-fitted PCA transform.
- Final cluster labels come from the Phase 18 final K-Means model.

## Required raw schema

See `{phase29_schema_path}`.
"""

with open(phase29_usage_md_path, "w", encoding="utf-8") as file:
    file.write(phase29_usage_md)

phase29_run_summary = {
    "phase": "Phase 27 — Inference / Scoring Layer",
    "created_at": datetime.now().isoformat(),
    "project_name": PROJECT_NAME,
    "final_k": int(FINAL_K),
    "pca_used_for_clustering": bool(phase29_pca_used_for_clustering),
    "processed_feature_count": int(len(processed_feature_names)),
    "clustering_features": list(CLUSTERING_FEATURES),
    "demo_source": phase29_demo_source_name,
    "demo_rows": int(len(phase29_sample_inference_predictions_df)),
    "observed_demo_clusters": int(phase29_sample_inference_predictions_df["Cluster"].nunique()),
    "mean_confidence_proxy": float(phase29_sample_inference_predictions_df["Confidence_Proxy"].mean()),
    "mean_centroid_distance": float(phase29_sample_inference_predictions_df["Centroid_Distance"].mean()),
    "csv_logs_saved": [
        phase29_schema_path.name,
        phase29_quality_path.name,
        phase29_predictions_path.name,
        phase29_distribution_path.name,
        phase29_confidence_path.name,
    ],
    "usage_doc": str(phase29_usage_md_path),
    "plot_saved": "phase29_inference_demo_summary.png",
}

with open(phase29_run_summary_path, "w", encoding="utf-8") as file:
    json.dump(phase29_run_summary, file, indent=4, ensure_ascii=False)

try:
    import phase_log

    phase29_log_md, phase29_log_json = phase_log.write_phase_log(
        phase_id="phase_27",
        hypothesis=(
            "Hypothesis: final K-Means segmentation can be reused for future raw customer rows "
            "by applying the exact train-fitted feature engineering, preprocessing, optional PCA, "
            "and final K-Means model without refitting."
        ),
        configuration={
            "fit_scope": "No refit in Phase 27",
            "inference_function": "customer_cluster_predict(new_customer_raw_df, source_name='...')",
            "detailed_inference_function": "customer_cluster_predict_detailed(...)",
            "pca_used_for_clustering": bool(phase29_pca_used_for_clustering),
            "processed_feature_count": int(len(processed_feature_names)),
            "final_k": int(FINAL_K),
        },
        data_setup={
            "demo_source": phase29_demo_source_name,
            "demo_rows": int(len(phase29_demo_raw_df)),
            "raw_schema_required_columns": phase29_core_required_columns,
            "optional_columns_auto_filled": phase29_optional_inference_columns,
        },
        result={
            "quality_checks": phase29_ready_check_df.to_dict("records"),
            "confidence_summary": phase29_confidence_summary_df.to_dict("records"),
            "demo_distribution": phase29_inference_distribution_df.to_dict("records"),
            "logs_saved": phase29_run_summary["csv_logs_saved"],
            "usage_doc": str(phase29_usage_md_path),
        },
        conclusion=(
            "Phase 27 created a reusable inference helper for scoring new raw customer rows. "
            "The helper returns Cluster, Cluster_Label, distance diagnostics, persona, strategy, "
            "message, KPI, and activation channel when available."
        ),
        insights=[
            "Confidence_Proxy is not probability; it is a centroid-margin diagnostic.",
            "New data should be monitored for drift before trusting cluster distributions operationally.",
            "Inference must use the same raw schema as training feature engineering.",
            "Do not refit preprocessing or K-Means on a production scoring batch.",
        ],
    )
except Exception as exc:
    phase29_log_md = None
    phase29_log_json = None
    print(f"[Phase 27] Logging skipped: {exc}")

display(
    Markdown(
        f"""
### Phase 27 inference helper is ready

```python
predictions_df = customer_cluster_predict(new_customer_raw_df, source_name="future_batch")
```

- Returns: cluster label, centroid distance, confidence proxy, persona, strategy, message, KPI and activation channel.
- Usage doc: `{phase29_usage_md_path}`
- Demo predictions: `{phase29_predictions_path}`
"""
    )
)

PHASE_29_COMPLETE = True
phase29_runtime = round(time.time() - phase29_start, 2)

phase29_runtime_df = pd.DataFrame(
    [
        {
            "phase": "Phase 27",
            "runtime_seconds": phase29_runtime,
            "status": "Complete",
        }
    ]
)

display_styled_table(phase29_runtime_df, caption="Phase 27 — Runtime Summary")

print(f"Phase 27 complete in {phase29_runtime:.2f}s.")
print(f"PHASE_29_COMPLETE = {PHASE_29_COMPLETE}")
