required_phase17_objects = [
    "PHASE_17_COMPLETE",
    "PHASE_25_COMPLETE",
    "PROJECT_NAME",
    "PROJECT_ROOT",
    "OUTPUT_DIR",
    "PLOT_DIR",
    "ARTIFACT_DIR",
    "LOG_DIR",
    "DATA_PATH",
    "RANDOM_SEED",
    "FINAL_K",
    "final_kmeans_model",
    "customer_clustering_final_model",
    "phase17_selected_final_model_name",
    "phase17_model_comparison_df",
    "phase17_decision_matrix_df",
    "phase17_decision_score_df",
    "phase17_final_decision_df",
    "phase17_final_model_package",
    "phase15_cluster_profile_df",
    "phase15_persona_df",
    "phase15_recommendation_df",
    "phase14_stability_decision_df",
    "phase12_split_metrics_df",
    "phase12_cluster_distribution_df",
    "phase12_clustered_results_df",
    "phase25_kmeans_test_summary_df",
    "phase25_kmeans_test_metric_table_df",
    "phase25_test_balance_df",
    "phase25_cluster_distribution_df",
    "phase25_test_per_cluster_df",
    "phase25_test_distribution_drift_df",
    "display_metric_cards",
    "display_styled_table",
    "STYLE",
]

missing_phase17_objects = [
    name for name in required_phase17_objects
    if name not in globals()
]

assert len(missing_phase17_objects) == 0, (
    "Phase 25 requires Phase 1 to Phase 24 to be loaded first. "
    f"Missing objects: {missing_phase17_objects}. "
    "Run Phase 1 to Phase 24 first using exec(..., globals()) or use %run -i."
)

assert PHASE_17_COMPLETE, "Phase 24 is not complete. Run Phase 24 before Phase 25."
assert PHASE_25_COMPLETE, "Phase 23 is not complete. Run Phase 23 before Phase 25."

phase18_start = time.time()

import hashlib
import shutil
import zipfile

FINAL_K = int(FINAL_K)

phase18_export_dir = ARTIFACT_DIR / "phase18_final_export"
phase18_tables_dir = phase18_export_dir / "tables"
phase18_models_dir = phase18_export_dir / "models"
phase18_reports_dir = phase18_export_dir / "reports"
phase18_figures_dir = phase18_export_dir / "figures"

for directory in [
    phase18_export_dir,
    phase18_tables_dir,
    phase18_models_dir,
    phase18_reports_dir,
    phase18_figures_dir,
]:
    directory.mkdir(parents=True, exist_ok=True)


def phase18_safe_file_size(path):
    path = Path(path)

    if not path.exists() or not path.is_file():
        return 0

    return int(path.stat().st_size)


def phase18_file_size_mb(path):
    return round(phase18_safe_file_size(path) / (1024 ** 2), 6)


def phase18_md5(path):
    path = Path(path)

    if not path.exists() or not path.is_file():
        return None

    hash_md5 = hashlib.md5()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            hash_md5.update(chunk)

    return hash_md5.hexdigest()


def phase18_save_dataframe(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    assert isinstance(df, pd.DataFrame), f"{path.name} must be exported from a pandas DataFrame."

    df.to_csv(path, index=False, encoding="utf-8-sig")

    return path


def phase18_json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return float(value)

    if isinstance(value, (np.ndarray,)):
        return value.tolist()

    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if pd.isna(value) if not isinstance(value, (list, dict, tuple, set)) else False:
        return None

    return value


def phase18_write_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            default=phase18_json_safe,
        )

    return path


def phase18_feature_engineer_metadata(feature_engineer):
    """Extract serializable state from the custom notebook feature engineer."""
    state_keys = [
        "fitted_",
        "reference_date_",
        "reference_year_",
        "age_min_",
        "age_max_",
        "income_lower_",
        "income_upper_",
    ]
    metadata = {
        "class_name": feature_engineer.__class__.__name__,
        "note": (
            "Custom feature-engineering object is represented as metadata, "
            "because notebook-defined classes are not portable joblib artifacts."
        ),
    }

    for key in state_keys:
        if hasattr(feature_engineer, key):
            metadata[key] = phase18_json_safe(getattr(feature_engineer, key))

    return metadata


phase18_core_table_paths = {}

phase18_core_table_paths["phase18_kmeans_final_model_summary"] = phase18_save_dataframe(
    phase17_model_comparison_df,
    phase18_tables_dir / "phase17_kmeans_final_model_summary.csv",
)

phase18_core_table_paths["phase18_decision_matrix"] = phase18_save_dataframe(
    phase17_decision_matrix_df,
    phase18_tables_dir / "phase17_kmeans_decision_matrix.csv",
)

phase18_core_table_paths["phase18_decision_score"] = phase18_save_dataframe(
    phase17_decision_score_df,
    phase18_tables_dir / "phase17_kmeans_decision_score.csv",
)

phase18_core_table_paths["phase18_final_decision"] = phase18_save_dataframe(
    phase17_final_decision_df,
    phase18_tables_dir / "phase17_kmeans_final_decision.csv",
)

phase18_core_table_paths["phase18_cluster_profile"] = phase18_save_dataframe(
    phase15_cluster_profile_df,
    phase18_tables_dir / "phase15_cluster_profile.csv",
)

phase18_core_table_paths["phase18_persona"] = phase18_save_dataframe(
    phase15_persona_df,
    phase18_tables_dir / "phase15_persona.csv",
)

phase18_core_table_paths["phase18_recommendation"] = phase18_save_dataframe(
    phase15_recommendation_df,
    phase18_tables_dir / "phase15_marketing_recommendations.csv",
)

phase18_core_table_paths["phase18_stability_decision"] = phase18_save_dataframe(
    phase14_stability_decision_df,
    phase18_tables_dir / "phase14_stability_decision.csv",
)

phase18_core_table_paths["phase18_split_metrics"] = phase18_save_dataframe(
    phase12_split_metrics_df,
    phase18_tables_dir / "phase12_split_metrics.csv",
)

phase18_core_table_paths["phase18_cluster_distribution"] = phase18_save_dataframe(
    phase12_cluster_distribution_df,
    phase18_tables_dir / "phase12_cluster_distribution.csv",
)

phase18_core_table_paths["phase18_clustered_results"] = phase18_save_dataframe(
    phase12_clustered_results_df,
    phase18_tables_dir / "phase12_clustered_results.csv",
)

phase18_core_table_paths["phase18_kmeans_test_summary"] = phase18_save_dataframe(
    phase25_kmeans_test_summary_df,
    phase18_tables_dir / "phase25_kmeans_test_summary.csv",
)

phase18_core_table_paths["phase18_kmeans_test_metric_details"] = phase18_save_dataframe(
    phase25_kmeans_test_metric_table_df,
    phase18_tables_dir / "phase25_kmeans_test_metric_details.csv",
)

phase18_core_table_paths["phase18_kmeans_test_cluster_balance"] = phase18_save_dataframe(
    phase25_test_balance_df,
    phase18_tables_dir / "phase25_kmeans_test_cluster_balance.csv",
)

phase18_core_table_paths["phase18_kmeans_test_cluster_distribution"] = phase18_save_dataframe(
    phase25_cluster_distribution_df,
    phase18_tables_dir / "phase25_kmeans_test_cluster_distribution.csv",
)

phase18_core_table_paths["phase18_kmeans_test_per_cluster"] = phase18_save_dataframe(
    phase25_test_per_cluster_df,
    phase18_tables_dir / "phase25_kmeans_test_per_cluster_silhouette_wcss.csv",
)

phase18_core_table_paths["phase18_kmeans_test_distribution_drift"] = phase18_save_dataframe(
    phase25_test_distribution_drift_df,
    phase18_tables_dir / "phase25_kmeans_test_distribution_drift.csv",
)

if "phase13_model_comparison_df" in globals():
    phase18_core_table_paths["phase18_tracking_comparison"] = phase18_save_dataframe(
        phase13_model_comparison_df,
        phase18_tables_dir / "phase13_tracking_model_comparison.csv",
    )


phase18_final_package = {
    "project_name": PROJECT_NAME,
    "phase": "Phase 25 — Final Artifact Export",
    "created_at": datetime.now().isoformat(),
    "project_root": str(PROJECT_ROOT),
    "data_path": str(DATA_PATH),
    "random_seed": int(RANDOM_SEED),
    "selected_final_model_name": phase17_selected_final_model_name,
    "decision_mode": "K-Means only",
    "final_k": int(FINAL_K),
    "final_model": customer_clustering_final_model,
    "final_kmeans_model": final_kmeans_model,
    "model_comparison": phase17_model_comparison_df,
    "decision_matrix": phase17_decision_matrix_df,
    "decision_score": phase17_decision_score_df,
    "final_decision": phase17_final_decision_df,
    "cluster_profile": phase15_cluster_profile_df,
    "persona": phase15_persona_df,
    "marketing_recommendation": phase15_recommendation_df,
    "stability_decision": phase14_stability_decision_df,
    "split_metrics": phase12_split_metrics_df,
    "cluster_distribution": phase12_cluster_distribution_df,
    "kmeans_test_summary": phase25_kmeans_test_summary_df,
    "kmeans_test_metric_details": phase25_kmeans_test_metric_table_df,
    "kmeans_test_cluster_balance": phase25_test_balance_df,
    "kmeans_test_cluster_distribution": phase25_cluster_distribution_df,
    "kmeans_test_per_cluster": phase25_test_per_cluster_df,
}

if "preprocessor" in globals():
    phase18_final_package["preprocessor"] = preprocessor

if "phase7_preprocessor" in globals():
    phase18_final_package["phase7_preprocessor"] = phase7_preprocessor

if "phase5_feature_engineer" in globals():
    phase18_final_package["feature_engineer_metadata"] = phase18_feature_engineer_metadata(
        phase5_feature_engineer
    )

if "processed_feature_names" in globals():
    phase18_final_package["processed_feature_names"] = processed_feature_names

if "CLUSTERING_FEATURES" in globals():
    phase18_final_package["clustering_features"] = CLUSTERING_FEATURES

if "CLUSTERING_NUMERIC_FEATURES" in globals():
    phase18_final_package["clustering_numeric_features"] = CLUSTERING_NUMERIC_FEATURES

if "CLUSTERING_CATEGORICAL_FEATURES" in globals():
    phase18_final_package["clustering_categorical_features"] = CLUSTERING_CATEGORICAL_FEATURES

phase18_final_package_path = phase18_models_dir / "customer_clustering_final_package.joblib"

joblib.dump(
    phase18_final_package,
    phase18_final_package_path,
)

phase18_lightweight_model_path = phase18_models_dir / "customer_clustering_final_kmeans_model.joblib"

joblib.dump(
    {
        "project_name": PROJECT_NAME,
        "created_at": datetime.now().isoformat(),
        "selected_final_model_name": phase17_selected_final_model_name,
        "final_k": int(FINAL_K),
        "random_seed": int(RANDOM_SEED),
        "final_model": customer_clustering_final_model,
        "processed_feature_names": globals().get("processed_feature_names", None),
        "clustering_features": globals().get("CLUSTERING_FEATURES", None),
    },
    phase18_lightweight_model_path,
)

phase18_metadata = {
    "project_name": PROJECT_NAME,
    "phase": "Phase 25 — Final Artifact Export",
    "created_at": datetime.now().isoformat(),
    "project_root": str(PROJECT_ROOT),
    "output_dir": str(OUTPUT_DIR),
    "plot_dir": str(PLOT_DIR),
    "artifact_dir": str(ARTIFACT_DIR),
    "log_dir": str(LOG_DIR),
    "data_path": str(DATA_PATH),
    "random_seed": int(RANDOM_SEED),
    "selected_final_model_name": phase17_selected_final_model_name,
    "decision_mode": "K-Means only",
    "final_k": int(FINAL_K),
    "phase14_stability_status": globals().get("phase14_overall_stability_status", None),
    "phase17_warning": globals().get("PHASE_17_WARNING", None),
    "phase25_test_silhouette": float(phase25_kmeans_test_summary_df["silhouette_score"].iloc[0]),
    "phase25_test_davies_bouldin": float(phase25_kmeans_test_summary_df["davies_bouldin_score"].iloc[0]),
    "phase25_test_calinski_harabasz": float(phase25_kmeans_test_summary_df["calinski_harabasz_score"].iloc[0]),
    "phase25_test_dunn_index": float(phase25_kmeans_test_summary_df["dunn_index"].iloc[0]),
    "profiled_customers": int(len(phase12_clustered_results_df)),
    "cluster_count": int(phase15_cluster_profile_df["cluster"].nunique()) if "cluster" in phase15_cluster_profile_df.columns else int(FINAL_K),
    "largest_cluster_percent": float(phase15_cluster_profile_df["percent_of_full"].max()) if "percent_of_full" in phase15_cluster_profile_df.columns else None,
    "smallest_cluster_percent": float(phase15_cluster_profile_df["percent_of_full"].min()) if "percent_of_full" in phase15_cluster_profile_df.columns else None,
    "final_package_path": str(phase18_final_package_path),
    "lightweight_model_path": str(phase18_lightweight_model_path),
}

phase18_metadata_path = phase18_reports_dir / "phase18_final_metadata.json"
phase18_write_json(phase18_metadata, phase18_metadata_path)

phase18_model_card_text = f"""# Customer Clustering Final Model Card

## Project
- Project name: {PROJECT_NAME}
- Phase: Phase 25 — Final Artifact Export
- Created at: {datetime.now().isoformat()}

## Final decision
- Selected final model: {phase17_selected_final_model_name}
- Decision mode: K-Means only
- Final number of clusters: {FINAL_K}
- Random seed: {RANDOM_SEED}

## Main outputs
- Final model package: `{phase18_final_package_path}`
- Lightweight K-Means model: `{phase18_lightweight_model_path}`
- Cluster profile: `{phase18_core_table_paths["phase18_cluster_profile"]}`
- Persona table: `{phase18_core_table_paths["phase18_persona"]}`
- Marketing recommendations: `{phase18_core_table_paths["phase18_recommendation"]}`
- K-Means test-only summary: `{phase18_core_table_paths["phase18_kmeans_test_summary"]}`
- Final decision table: `{phase18_core_table_paths["phase18_final_decision"]}`

## Usage note
This package is designed for the Customer Clustering notebook pipeline.  
For correct prediction on future data, use the same feature engineering and preprocessing objects saved inside the final package when available.

## Important limitation
Cluster labels are behavioral segments, not ground-truth classes.  
They should be interpreted together with the persona table, stability check, and business recommendations.
"""

phase18_model_card_path = phase18_reports_dir / "MODEL_CARD.md"

with open(phase18_model_card_path, "w", encoding="utf-8") as file:
    file.write(phase18_model_card_text)

phase18_readme_text = f"""# Phase 25 Final Export

This folder contains the final export for the Customer Clustering project.

## Final model
- Final model: {phase17_selected_final_model_name}
- FINAL_K: {FINAL_K}
- Decision mode: K-Means only

## Folder structure
- `models/`: final model packages
- `tables/`: final CSV tables for reporting
- `reports/`: metadata, model card, and manifest
- `figures/`: selected figures copied from the plot directory

## Recommended report flow
1. Explain selected K from Phase 13.
2. Show final K-Means fit and validation results from Phase 18.
3. Discuss stability from Phase 20.
4. Show test-only K-Means evaluation from Phase 23.
5. Present cluster personas from Phase 21.
6. Conclude final K-Means model decision from Phase 24.
"""

phase18_readme_path = phase18_export_dir / "README.md"

with open(phase18_readme_path, "w", encoding="utf-8") as file:
    file.write(phase18_readme_text)

phase18_selected_figure_names = [
    "phase10_final_k_selection_metrics.png",
    "phase20_validation_kmeans_distribution_and_metrics.png",
    "phase20_validation_kmeans_pca_projection.png",
    "phase14_stability_internal_metrics_by_split.png",
    "phase25_kmeans_test_metric_summary.png",
    "phase25_kmeans_test_pca_projection.png",
    "phase25_kmeans_test_cluster_distribution.png",
    "phase25_kmeans_test_silhouette_by_cluster.png",
    "phase15_cluster_core_profile_bars.png",
    "phase15_standardized_cluster_profile_heatmap.png",
    "phase17_kmeans_final_split_metrics.png",
    "phase17_kmeans_final_decision_score.png",
]

phase18_copied_figures = []

for figure_name in phase18_selected_figure_names:
    source_path = PLOT_DIR / figure_name
    target_path = phase18_figures_dir / figure_name

    if source_path.exists():
        shutil.copy2(source_path, target_path)
        phase18_copied_figures.append(target_path)

phase18_file_manifest_rows = []

phase18_manifest_file_paths = []

phase18_manifest_file_paths.extend(list(phase18_core_table_paths.values()))
phase18_manifest_file_paths.extend(
    [
        phase18_final_package_path,
        phase18_lightweight_model_path,
        phase18_metadata_path,
        phase18_model_card_path,
        phase18_readme_path,
    ]
)
phase18_manifest_file_paths.extend(phase18_copied_figures)

for file_path in phase18_manifest_file_paths:
    file_path = Path(file_path)

    phase18_file_manifest_rows.append(
        {
            "file_name": file_path.name,
            "file_type": file_path.suffix.replace(".", "").lower(),
            "folder": str(file_path.parent),
            "path": str(file_path),
            "exists": bool(file_path.exists()),
            "size_bytes": phase18_safe_file_size(file_path),
            "size_mb": phase18_file_size_mb(file_path),
            "md5": phase18_md5(file_path),
        }
    )

phase18_file_manifest_df = pd.DataFrame(phase18_file_manifest_rows)

phase18_file_manifest_path = phase18_reports_dir / "phase18_file_manifest.csv"
phase18_file_manifest_df.to_csv(phase18_file_manifest_path, index=False, encoding="utf-8-sig")

phase18_export_summary_df = pd.DataFrame(
    [
        {
            "summary_item": "Project name",
            "value": PROJECT_NAME,
        },
        {
            "summary_item": "Selected final model",
            "value": phase17_selected_final_model_name,
        },
        {
            "summary_item": "Decision mode",
            "value": "K-Means only",
        },
        {
            "summary_item": "FINAL_K",
            "value": int(FINAL_K),
        },
        {
            "summary_item": "Export directory",
            "value": str(phase18_export_dir),
        },
        {
            "summary_item": "Exported files",
            "value": int(len(phase18_file_manifest_df)),
        },
        {
            "summary_item": "Total exported size MB",
            "value": round(float(phase18_file_manifest_df["size_mb"].sum()), 6),
        },
        {
            "summary_item": "Copied figures",
            "value": int(len(phase18_copied_figures)),
        },
        {
            "summary_item": "Final package",
            "value": str(phase18_final_package_path),
        },
        {
            "summary_item": "Metadata",
            "value": str(phase18_metadata_path),
        },
    ]
)

phase18_export_summary_path = phase18_reports_dir / "phase18_export_summary.csv"
phase18_export_summary_df.to_csv(phase18_export_summary_path, index=False, encoding="utf-8-sig")

phase18_key_outputs_df = pd.DataFrame(
    [
        {
            "output_name": "Final model package",
            "path": str(phase18_final_package_path),
            "purpose": "Main reusable package with model, metadata, and tables.",
        },
        {
            "output_name": "Lightweight K-Means model",
            "path": str(phase18_lightweight_model_path),
            "purpose": "Compact model-only artifact.",
        },
        {
            "output_name": "Cluster profile",
            "path": str(phase18_core_table_paths["phase18_cluster_profile"]),
            "purpose": "Main cluster interpretation table.",
        },
        {
            "output_name": "Persona table",
            "path": str(phase18_core_table_paths["phase18_persona"]),
            "purpose": "Business persona naming and segment meaning.",
        },
        {
            "output_name": "Marketing recommendations",
            "path": str(phase18_core_table_paths["phase18_recommendation"]),
            "purpose": "Action plan for each cluster.",
        },
        {
            "output_name": "K-Means test-only summary",
            "path": str(phase18_core_table_paths["phase18_kmeans_test_summary"]),
            "purpose": "Final augmented test set evaluation metrics for K-Means.",
        },
        {
            "output_name": "Final model decision",
            "path": str(phase18_core_table_paths["phase18_final_decision"]),
            "purpose": "Final explanation of why K-Means is selected.",
        },
        {
            "output_name": "File manifest",
            "path": str(phase18_file_manifest_path),
            "purpose": "List of all exported files with size and checksum.",
        },
    ]
)

phase18_key_outputs_path = phase18_reports_dir / "phase18_key_outputs.csv"
phase18_key_outputs_df.to_csv(phase18_key_outputs_path, index=False, encoding="utf-8-sig")

phase18_reproducibility_df = pd.DataFrame(
    [
        {
            "item": "Random seed",
            "value": int(RANDOM_SEED),
        },
        {
            "item": "Data path",
            "value": str(DATA_PATH),
        },
        {
            "item": "Final K",
            "value": int(FINAL_K),
        },
        {
            "item": "Final model",
            "value": phase17_selected_final_model_name,
        },
        {
            "item": "Decision mode",
            "value": "K-Means only",
        },
        {
            "item": "Preprocessor included",
            "value": bool("preprocessor" in phase18_final_package or "phase7_preprocessor" in phase18_final_package),
        },
        {
            "item": "Feature engineer metadata included",
            "value": bool("feature_engineer_metadata" in phase18_final_package),
        },
        {
            "item": "Processed feature names included",
            "value": bool("processed_feature_names" in phase18_final_package),
        },
        {
            "item": "Export created at",
            "value": datetime.now().isoformat(),
        },
    ]
)

phase18_reproducibility_path = phase18_reports_dir / "phase18_reproducibility.csv"
phase18_reproducibility_df.to_csv(phase18_reproducibility_path, index=False, encoding="utf-8-sig")

phase18_zip_path = ARTIFACT_DIR / "phase18_customer_clustering_final_export.zip"

if phase18_zip_path.exists():
    phase18_zip_path.unlink()

with zipfile.ZipFile(phase18_zip_path, "w", zipfile.ZIP_DEFLATED) as zip_file:
    for file_path in phase18_export_dir.rglob("*"):
        if file_path.is_file():
            zip_file.write(
                file_path,
                arcname=file_path.relative_to(phase18_export_dir),
            )

phase18_zip_manifest_row = {
    "file_name": phase18_zip_path.name,
    "file_type": "zip",
    "folder": str(phase18_zip_path.parent),
    "path": str(phase18_zip_path),
    "exists": bool(phase18_zip_path.exists()),
    "size_bytes": phase18_safe_file_size(phase18_zip_path),
    "size_mb": phase18_file_size_mb(phase18_zip_path),
    "md5": phase18_md5(phase18_zip_path),
}

phase18_file_manifest_df = pd.concat(
    [
        phase18_file_manifest_df,
        pd.DataFrame([phase18_zip_manifest_row]),
    ],
    axis=0,
    ignore_index=True,
)

phase18_file_manifest_df.to_csv(phase18_file_manifest_path, index=False, encoding="utf-8-sig")

phase18_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 24 completed before Phase 25",
            "value": bool(PHASE_17_COMPLETE),
            "critical": True,
        },
        {
            "check": "Final K-Means model exists",
            "value": bool(hasattr(final_kmeans_model, "cluster_centers_")),
            "critical": True,
        },
        {
            "check": "customer_clustering_final_model exists",
            "value": bool(customer_clustering_final_model is not None),
            "critical": True,
        },
        {
            "check": "Final package exported",
            "value": bool(phase18_final_package_path.exists()),
            "critical": True,
        },
        {
            "check": "Lightweight model exported",
            "value": bool(phase18_lightweight_model_path.exists()),
            "critical": True,
        },
        {
            "check": "Metadata exported",
            "value": bool(phase18_metadata_path.exists()),
            "critical": True,
        },
        {
            "check": "Model card exported",
            "value": bool(phase18_model_card_path.exists()),
            "critical": True,
        },
        {
            "check": "File manifest exported",
            "value": bool(phase18_file_manifest_path.exists()),
            "critical": True,
        },
        {
            "check": "Export zip created",
            "value": bool(phase18_zip_path.exists()),
            "critical": True,
        },
        {
            "check": "All manifest files exist",
            "value": bool(phase18_file_manifest_df["exists"].all()),
            "critical": True,
        },
        {
            "check": "No exported file has zero size",
            "value": bool((phase18_file_manifest_df["size_bytes"] > 0).all()),
            "critical": True,
        },
    ]
)

phase18_critical_ok = bool(
    phase18_quality_check_df.loc[
        phase18_quality_check_df["critical"],
        "value",
    ].all()
)

phase18_failed_quality_check_df = phase18_quality_check_df[
    phase18_quality_check_df["value"] == False
].copy()

assert phase18_critical_ok, "Phase 25 critical quality checks failed. Inspect phase18_failed_quality_check_df."

phase18_quality_check_path = phase18_reports_dir / "phase18_quality_checks.csv"
phase18_quality_check_df.to_csv(phase18_quality_check_path, index=False, encoding="utf-8-sig")

phase18_run_summary = {
    "phase": "Phase 25 — Export Final Artifacts",
    "created_at": datetime.now().isoformat(),
    "project_name": PROJECT_NAME,
    "selected_final_model_name": phase17_selected_final_model_name,
    "decision_mode": "K-Means only",
    "final_k": int(FINAL_K),
    "export_dir": str(phase18_export_dir),
    "final_package_path": str(phase18_final_package_path),
    "lightweight_model_path": str(phase18_lightweight_model_path),
    "metadata_path": str(phase18_metadata_path),
    "model_card_path": str(phase18_model_card_path),
    "manifest_path": str(phase18_file_manifest_path),
    "zip_path": str(phase18_zip_path),
    "exported_file_count": int(len(phase18_file_manifest_df)),
    "total_export_size_mb": float(round(phase18_file_manifest_df["size_mb"].sum(), 6)),
}

phase18_run_summary_path = phase18_reports_dir / "phase18_run_summary.json"
phase18_write_json(phase18_run_summary, phase18_run_summary_path)

if len(phase18_failed_quality_check_df) > 0:
    display_styled_table(phase18_failed_quality_check_df, caption="Phase 25 — Failed Quality Checks")

display_styled_table(phase18_export_summary_df, caption="Phase 25 — Export Summary")
display_styled_table(phase18_key_outputs_df, caption="Phase 25 — Outputs Summary")
display_styled_table(phase18_reproducibility_df, caption="Phase 25 — Reproducibility Summary")
display_styled_table(phase18_file_manifest_df, caption="Phase 25 — File Manifest")

import phase_log
phase18_log_md, phase18_log_json = phase_log.write_phase_log(
    phase_id="phase_25",
    hypothesis=(
        "Hypothesis: Tất cả artifacts (model, scaler, encoder, clustered results, "
        "persona, recommendation, profile, decision) được đóng gói thành 1 final package "
        ".joblib. Model card .md giúp người vận hành/audit hiểu model nhanh. ZIP export "
        "cuối cùng chứa tất cả — reproducible end-to-end chỉ từ 1 file ZIP."
    ),
    configuration={
        "export_format": "joblib (model artifacts) + csv (data tables) + png (figures) + md (docs)",
        "zip_compression": "ZIP_DEFLATED",
        "lightweight_model_strategy": "Chỉ giữ KMeans core (cluster_centers_ + n_clusters), bỏ preprocessor/fe để size nhỏ",
        "model_card_sections": [
            "Project", "Final decision", "Main outputs", "Usage note", "Important limitation",
        ],
    },
    data_setup={
        "input_model": "Final K-Means model (Phase 18)",
        "selected_final_model": phase17_selected_final_model_name,
        "final_k": int(FINAL_K),
        "phase14_stability_status": globals().get("phase14_overall_stability_status", None),
        "profiled_customers": int(len(phase12_clustered_results_df)),
    },
    result={
        "export_directory": str(phase18_export_dir),
        "final_model_package_path": str(phase18_final_package_path),
        "lightweight_model_path": str(phase18_lightweight_model_path),
        "metadata_path": str(phase18_metadata_path),
        "model_card_path": str(phase18_model_card_path),
        "zip_path": str(phase18_zip_path),
        "exported_file_count": int(len(phase18_file_manifest_df)),
        "total_export_size_mb": float(round(phase18_file_manifest_df["size_mb"].sum(), 6)),
        "csv_logs_saved_in_reports_dir": [
            "phase18_file_manifest.csv",
            "phase18_export_summary.csv",
            "phase18_key_outputs.csv",
            "phase18_reproducibility.csv",
            "phase18_quality_checks.csv",
        ],
        "zip_contains": [
            "models/customer_clustering_final_package.joblib",
            "models/customer_clustering_final_kmeans_model.joblib",
            "tables/ (clustered_results, profiles, personas, recommendations, decisions)",
            "reports/MODEL_CARD.md, phase18_final_metadata.json",
            "figures/ (9 PNG từ PLOT_DIR)",
        ],
    },
    conclusion=(
        f"Final package đã đóng gói vào ZIP: `{phase18_zip_path}`. "
        f"Model card: `{phase18_model_card_path}`. "
        f"Tổng {int(len(phase18_file_manifest_df))} files, {float(round(phase18_file_manifest_df['size_mb'].sum(), 6)):.2f} MB."
    ),
    insights=[
        "Final package chứa cả preprocessor + feature engineer + K-Means → reproduce end-to-end.",
        "Lightweight model chỉ giữ core K-Means (cluster_centers_) — phù hợp cho inference trên app/web.",
        "MODEL_CARD.md cung cấp context cho người không tham gia notebook — giúp onboarding nhanh.",
        "ZIP chứa các figures chính để hình dung kết quả (selection, clustering, stability, profiling, final K-Means decision).",
    ],
)

PHASE_18_COMPLETE = True
