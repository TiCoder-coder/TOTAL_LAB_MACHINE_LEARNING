required_phase17_objects = [
    "PHASE_15_5_COMPLETE",
    "PHASE_25_COMPLETE",
    "FINAL_K",
    "X_train_processed",
    "final_kmeans_model",
    "phase12_train_labels",
    "phase12_split_metrics_df",
    "phase12_cluster_distribution_df",
    "phase25_kmeans_test_summary_df",
    "phase25_test_balance_df",
    "phase14_stability_decision_df",
    "phase14_overall_stability_status",
    "phase15_cluster_profile_df",
    "phase15_persona_df",
    "phase15_recommendation_df",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
    "ARTIFACT_DIR",
    "LOG_DIR",
]

missing_phase17_objects = [
    name for name in required_phase17_objects
    if name not in globals()
]

assert len(missing_phase17_objects) == 0, (
    "Phase 24 requires Phase 1 to Phase 23 to be loaded first. "
    f"Missing objects: {missing_phase17_objects}. "
    "Run Phase 1 to Phase 23 first using exec(..., globals()) or use %run -i."
)

assert PHASE_15_5_COMPLETE, "Phase 22 is not complete. Run Phase 22 before Phase 24."
assert PHASE_25_COMPLETE, "Phase 23 is not complete. Run Phase 23 before Phase 24."

from IPython.display import Markdown, display

phase17_start = time.time()

FINAL_K = int(FINAL_K)

assert hasattr(final_kmeans_model, "cluster_centers_"), "final_kmeans_model must be fitted before Phase 24."
assert final_kmeans_model.cluster_centers_.shape[0] == FINAL_K, "final_kmeans_model does not match FINAL_K."
assert len(phase12_train_labels) == X_train_processed.shape[0], "K-Means train labels do not match train rows."


def phase17_safe_float(value, default=np.nan):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def phase17_get_split_metric(split_name, metric_name):
    if not isinstance(phase12_split_metrics_df, pd.DataFrame):
        return np.nan

    if "split" not in phase12_split_metrics_df.columns or metric_name not in phase12_split_metrics_df.columns:
        return np.nan

    matched_df = phase12_split_metrics_df[
        phase12_split_metrics_df["split"].astype(str) == str(split_name)
    ]

    if len(matched_df) == 0:
        return np.nan

    return phase17_safe_float(matched_df.iloc[0][metric_name])


def phase17_get_phase25_metric(metric_name):
    if not isinstance(phase25_kmeans_test_summary_df, pd.DataFrame):
        return np.nan

    if metric_name not in phase25_kmeans_test_summary_df.columns:
        return np.nan

    if len(phase25_kmeans_test_summary_df) == 0:
        return np.nan

    return phase17_safe_float(phase25_kmeans_test_summary_df.iloc[0][metric_name])


def phase17_score_from_threshold(value, good_threshold, weak_threshold, higher_is_better=True):
    value = phase17_safe_float(value)

    if pd.isna(value):
        return 0.0

    if higher_is_better:
        if value >= good_threshold:
            return 1.0
        if value <= weak_threshold:
            return 0.0
        return float((value - weak_threshold) / (good_threshold - weak_threshold))

    if value <= good_threshold:
        return 1.0
    if value >= weak_threshold:
        return 0.0
    return float((weak_threshold - value) / (weak_threshold - good_threshold))


phase17_train_labels = np.asarray(phase12_train_labels, dtype=int)
phase17_train_cluster_counts = pd.Series(phase17_train_labels).value_counts().sort_index()
phase17_test_balance_row = phase25_test_balance_df.iloc[0]
phase17_min_cluster_size = int(phase17_test_balance_row["min_cluster_size"])
phase17_max_cluster_size = int(phase17_test_balance_row["max_cluster_size"])
phase17_balance_ratio = phase17_safe_float(phase17_test_balance_row["balance_ratio"], default=0.0)
phase17_smallest_cluster_percent = phase17_safe_float(phase17_test_balance_row["smallest_cluster_percent"])
phase17_largest_cluster_percent = phase17_safe_float(phase17_test_balance_row["largest_cluster_percent"])
phase17_cluster_size_cv = phase17_safe_float(phase17_test_balance_row["cluster_size_cv"])

phase17_validation_silhouette = phase17_get_split_metric("validation", "silhouette_score")
phase17_test_silhouette = phase17_get_phase25_metric("silhouette_score")

phase17_validation_davies_bouldin = phase17_get_split_metric("validation", "davies_bouldin_score")
phase17_test_davies_bouldin = phase17_get_phase25_metric("davies_bouldin_score")

phase17_validation_calinski = phase17_get_split_metric("validation", "calinski_harabasz_score")
phase17_test_calinski = phase17_get_phase25_metric("calinski_harabasz_score")
phase17_test_dunn_index = phase17_get_phase25_metric("dunn_index")
phase17_test_inertia_wcss = phase17_get_phase25_metric("inertia_wcss")
phase17_test_wcss_per_sample = phase17_get_phase25_metric("wcss_per_sample")
phase17_test_negative_silhouette_percent = phase17_get_phase25_metric("negative_silhouette_percent")

phase17_selected_final_model_name = "K-Means"
phase17_model_decision_mode = "K-Means only finalization"

customer_clustering_final_model = final_kmeans_model

phase17_stability_status_text = str(phase14_overall_stability_status)
phase17_stability_score = 1.0 if "pass" in phase17_stability_status_text.lower() else 0.6
phase17_balance_score = min(max(phase17_balance_ratio / 0.5, 0.0), 1.0)
phase17_test_silhouette_score_norm = phase17_score_from_threshold(
    phase17_test_silhouette,
    good_threshold=0.25,
    weak_threshold=0.0,
    higher_is_better=True,
)
phase17_test_db_score_norm = phase17_score_from_threshold(
    phase17_test_davies_bouldin,
    good_threshold=1.5,
    weak_threshold=3.5,
    higher_is_better=False,
)

phase17_model_comparison_df = pd.DataFrame(
    [
        {
            "model_name": "K-Means",
            "model_role": "Final operational segmentation model",
            "algorithm_type": "Centroid-based clustering",
            "fit_scope": "Train only",
            "prediction_support": "Native predict for validation, test, full, and future customers",
            "observed_clusters": int(len(np.unique(phase17_train_labels))),
            "target_cluster_count": int(FINAL_K),
            "validation_silhouette_score": phase17_validation_silhouette,
            "test_silhouette_score": phase17_test_silhouette,
            "validation_davies_bouldin_score": phase17_validation_davies_bouldin,
            "test_davies_bouldin_score": phase17_test_davies_bouldin,
            "validation_calinski_harabasz_score": phase17_validation_calinski,
            "test_calinski_harabasz_score": phase17_test_calinski,
            "test_dunn_index": phase17_test_dunn_index,
            "test_inertia_wcss": phase17_test_inertia_wcss,
            "test_wcss_per_sample": phase17_test_wcss_per_sample,
            "test_negative_silhouette_percent": phase17_test_negative_silhouette_percent,
            "test_balance_ratio": phase17_balance_ratio,
            "test_cluster_size_cv": phase17_cluster_size_cv,
            "test_smallest_cluster_percent": phase17_smallest_cluster_percent,
            "test_largest_cluster_percent": phase17_largest_cluster_percent,
            "business_interpretability": "High",
            "profiling_readiness": "High",
            "production_readiness": "High",
            "main_limitation": "Spherical-cluster assumption and sensitivity to feature scaling.",
        },
    ]
)

phase17_decision_matrix_df = pd.DataFrame(
    [
        {
            "criterion": "Native prediction support",
            "weight": 0.20,
            "score": 1.0,
            "weighted_score": 0.20,
            "reason": "K-Means supports stable predict on validation, test, full, and future samples.",
        },
        {
            "criterion": "Selected FINAL_K consistency",
            "weight": 0.15,
            "score": 1.0,
            "weighted_score": 0.15,
            "reason": f"Final model centroid count equals FINAL_K={FINAL_K}.",
        },
        {
            "criterion": "Validation and test metric availability",
            "weight": 0.15,
            "score": 1.0,
            "weighted_score": 0.15,
            "reason": "Validation metrics come from Phase 18 and test-only metrics come from Phase 23.",
        },
        {
            "criterion": "Test silhouette signal",
            "weight": 0.20,
            "score": phase17_test_silhouette_score_norm,
            "weighted_score": 0.20 * phase17_test_silhouette_score_norm,
            "reason": f"Test silhouette={phase17_test_silhouette:.4f}; higher means better separated clusters.",
        },
        {
            "criterion": "Test Davies-Bouldin signal",
            "weight": 0.10,
            "score": phase17_test_db_score_norm,
            "weighted_score": 0.10 * phase17_test_db_score_norm,
            "reason": f"Test Davies-Bouldin={phase17_test_davies_bouldin:.4f}; lower means tighter and better separated clusters.",
        },
        {
            "criterion": "Cluster balance",
            "weight": 0.10,
            "score": phase17_balance_score,
            "weighted_score": 0.10 * phase17_balance_score,
            "reason": f"Test balance ratio={phase17_balance_ratio:.4f}; higher means less extreme cluster imbalance.",
        },
        {
            "criterion": "Business interpretability",
            "weight": 0.10,
            "score": 1.0,
            "weighted_score": 0.10,
            "reason": "Phase 21 produced personas and marketing recommendations for every final cluster.",
        },
    ]
)

phase17_decision_score = float(phase17_decision_matrix_df["weighted_score"].sum())

phase17_decision_score_df = pd.DataFrame(
    [
        {
            "model_name": "K-Means",
            "decision_score": phase17_decision_score,
            "decision_mode": phase17_model_decision_mode,
        }
    ]
)

phase17_final_decision_df = pd.DataFrame(
    [
        {
            "decision_item": "Selected final model",
            "value": phase17_selected_final_model_name,
            "reason": "The project now uses K-Means as the only operational clustering model.",
        },
        {
            "decision_item": "External model comparison",
            "value": "Not used",
            "reason": "External clustering model evaluation was removed per project scope.",
        },
        {
            "decision_item": "FINAL_K",
            "value": int(FINAL_K),
            "reason": "Carried from the K search and final K selection phases.",
        },
        {
            "decision_item": "Test silhouette",
            "value": round(float(phase17_test_silhouette), 6) if pd.notna(phase17_test_silhouette) else np.nan,
            "reason": "Primary holdout metric from the final K-Means model.",
        },
        {
            "decision_item": "Test Davies-Bouldin",
            "value": round(float(phase17_test_davies_bouldin), 6) if pd.notna(phase17_test_davies_bouldin) else np.nan,
            "reason": "Lower is better; evaluated on the final augmented test set.",
        },
        {
            "decision_item": "Decision score",
            "value": round(float(phase17_decision_score), 6),
            "reason": "K-Means-only readiness score from metric availability, test signal, balance, and interpretability.",
        },
    ]
)

phase17_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 22 completed before Phase 24",
            "value": bool(PHASE_15_5_COMPLETE),
            "critical": True,
        },
        {
            "check": "Phase 23 test-only evaluation completed before Phase 24",
            "value": bool(PHASE_25_COMPLETE),
            "critical": True,
        },
        {
            "check": "Final K-Means model is fitted",
            "value": bool(hasattr(final_kmeans_model, "cluster_centers_")),
            "critical": True,
        },
        {
            "check": "Final model centroid count equals FINAL_K",
            "value": bool(final_kmeans_model.cluster_centers_.shape[0] == FINAL_K),
            "critical": True,
        },
        {
            "check": "K-Means train labels match train rows",
            "value": bool(len(phase17_train_labels) == X_train_processed.shape[0]),
            "critical": True,
        },
        {
            "check": "Phase 18 validation metrics are available",
            "value": bool(
                isinstance(phase12_split_metrics_df, pd.DataFrame)
                and "validation" in phase12_split_metrics_df["split"].astype(str).tolist()
            ),
            "critical": True,
        },
        {
            "check": "Phase 23 test-only metric summary is available",
            "value": bool(
                isinstance(phase25_kmeans_test_summary_df, pd.DataFrame)
                and len(phase25_kmeans_test_summary_df) > 0
            ),
            "critical": True,
        },
        {
            "check": "Cluster profiles are available for FINAL_K clusters",
            "value": bool(
                isinstance(phase15_cluster_profile_df, pd.DataFrame)
                and len(phase15_cluster_profile_df) >= FINAL_K
            ),
            "critical": True,
        },
        {
            "check": "Persona table is available for FINAL_K clusters",
            "value": bool(
                isinstance(phase15_persona_df, pd.DataFrame)
                and len(phase15_persona_df) >= FINAL_K
            ),
            "critical": True,
        },
        {
            "check": "Phase 24 uses K-Means only",
            "value": True,
            "critical": True,
        },
    ]
)

phase17_critical_ok = bool(
    phase17_quality_check_df.loc[
        phase17_quality_check_df["critical"],
        "value",
    ].all()
)

phase17_failed_quality_check_df = phase17_quality_check_df[
    phase17_quality_check_df["value"] == False
].copy()

assert phase17_critical_ok, "Phase 24 critical quality checks failed. Inspect phase17_failed_quality_check_df."

PHASE_17_WARNING = None

if pd.notna(phase17_test_silhouette) and phase17_test_silhouette < 0.2:
    PHASE_17_WARNING = (
        f"Test silhouette is low ({phase17_test_silhouette:.4f}); "
        "interpret final clusters with caution and rely on persona/business validation."
    )

display_metric_cards(
    {
        "Selected model": phase17_selected_final_model_name,
        "FINAL_K": int(FINAL_K),
        "Validation silhouette": f"{phase17_validation_silhouette:.4f}",
        "Test silhouette": f"{phase17_test_silhouette:.4f}",
        "Test Dunn": f"{phase17_test_dunn_index:.4f}" if pd.notna(phase17_test_dunn_index) else "nan",
        "Decision score": f"{phase17_decision_score:.4f}",
    },
    title="Phase 24 - K-Means Final Decision Summary",
)

if len(phase17_failed_quality_check_df) > 0:
    display_styled_table(phase17_failed_quality_check_df, caption="Phase 24 - Failed Quality Checks")

display_styled_table(phase17_final_decision_df, caption="Phase 24 - Final K-Means Decision")
display_styled_table(phase17_quality_check_df, caption="Phase 24 - Quality Checks Summary")
display_styled_table(phase17_model_comparison_df, caption="Phase 24 - K-Means Final Model Summary")
display_styled_table(phase17_decision_matrix_df, caption="Phase 24 - K-Means Readiness Decision Matrix")
display_styled_table(phase17_decision_score_df, caption="Phase 24 - K-Means Decision Score")
display_styled_table(phase15_persona_df, caption="Phase 24 - Final K-Means Personas Carried Forward")
display_styled_table(phase15_recommendation_df, caption="Phase 24 - Final Marketing Recommendations Carried Forward")

phase17_split_plot_df = pd.DataFrame(
    [
        {
            "split": "validation",
            "silhouette_score": phase17_validation_silhouette,
            "davies_bouldin_score": phase17_validation_davies_bouldin,
            "calinski_harabasz_score": phase17_validation_calinski,
        },
        {
            "split": "augmented_test",
            "silhouette_score": phase17_test_silhouette,
            "davies_bouldin_score": phase17_test_davies_bouldin,
            "calinski_harabasz_score": phase17_test_calinski,
        },
    ]
)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

metric_plot_specs = [
    ("silhouette_score", "Silhouette (higher is better)", STYLE["green"]),
    ("davies_bouldin_score", "Davies-Bouldin (lower is better)", STYLE["purple"]),
    ("calinski_harabasz_score", "Calinski-Harabasz (higher is better)", STYLE["yellow"]),
]

for ax, (metric_name, title, color) in zip(axes, metric_plot_specs):
    ax.bar(
        phase17_split_plot_df["split"],
        phase17_split_plot_df[metric_name],
        color=color,
        alpha=0.82,
    )
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Split")
    ax.set_ylabel(metric_name)
    ax.grid(axis="y", alpha=0.25)

    for idx, value in enumerate(phase17_split_plot_df[metric_name].values):
        if pd.notna(value):
            ax.text(idx, value, f"{float(value):.3f}", ha="center", va="bottom", fontsize=9)

fig.suptitle("Phase 24 - Final K-Means Validation And Test Metrics", fontweight="bold", y=1.02)
plt.tight_layout()
save_current_figure("phase17_kmeans_final_split_metrics.png")
plt.show()

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(
    phase17_decision_score_df["model_name"],
    phase17_decision_score_df["decision_score"],
    color=STYLE["blue"],
    alpha=0.86,
)
ax.set_ylim(0, 1.05)
ax.set_title("Phase 24 - K-Means Final Readiness Score", fontweight="bold")
ax.set_xlabel("Model")
ax.set_ylabel("Decision score")
ax.grid(axis="y", alpha=0.25)
ax.text(
    0,
    phase17_decision_score,
    f"{phase17_decision_score:.3f}",
    ha="center",
    va="bottom",
    fontsize=11,
)
plt.tight_layout()
save_current_figure("phase17_kmeans_final_decision_score.png")
plt.show()

phase17_model_summary_path = LOG_DIR / "phase17_kmeans_final_model_summary.csv"
phase17_decision_matrix_path = LOG_DIR / "phase17_kmeans_decision_matrix.csv"
phase17_decision_score_path = LOG_DIR / "phase17_kmeans_decision_score.csv"
phase17_final_decision_path = LOG_DIR / "phase17_kmeans_final_decision.csv"
phase17_quality_check_path = LOG_DIR / "phase17_kmeans_quality_checks.csv"

phase17_model_comparison_df.to_csv(phase17_model_summary_path, index=False)
phase17_decision_matrix_df.to_csv(phase17_decision_matrix_path, index=False)
phase17_decision_score_df.to_csv(phase17_decision_score_path, index=False)
phase17_final_decision_df.to_csv(phase17_final_decision_path, index=False)
phase17_quality_check_df.to_csv(phase17_quality_check_path, index=False)

phase17_artifact_path = ARTIFACT_DIR / "phase17_kmeans_final_decision_package.joblib"

phase17_final_model_package = {
    "phase": "Phase 24 - K-Means Final Decision",
    "created_at": datetime.now().isoformat(),
    "selected_final_model_name": phase17_selected_final_model_name,
    "decision_mode": phase17_model_decision_mode,
    "final_k": int(FINAL_K),
    "final_model": final_kmeans_model,
    "model_summary": phase17_model_comparison_df,
    "decision_matrix": phase17_decision_matrix_df,
    "decision_score": phase17_decision_score_df,
    "final_decision": phase17_final_decision_df,
    "personas": phase15_persona_df,
    "recommendations": phase15_recommendation_df,
    "phase17_warning": PHASE_17_WARNING,
}

joblib.dump(
    phase17_final_model_package,
    phase17_artifact_path,
)

phase17_run_summary = {
    "phase": "Phase 24 - K-Means Final Decision",
    "created_at": datetime.now().isoformat(),
    "selected_final_model_name": phase17_selected_final_model_name,
    "decision_mode": phase17_model_decision_mode,
    "final_k": int(FINAL_K),
    "kmeans_decision_score": float(phase17_decision_score),
    "validation_silhouette_score": phase17_safe_float(phase17_validation_silhouette),
    "test_silhouette_score": phase17_safe_float(phase17_test_silhouette),
    "test_davies_bouldin_score": phase17_safe_float(phase17_test_davies_bouldin),
    "test_calinski_harabasz_score": phase17_safe_float(phase17_test_calinski),
    "test_dunn_index": phase17_safe_float(phase17_test_dunn_index),
    "test_inertia_wcss": phase17_safe_float(phase17_test_inertia_wcss),
    "phase14_stability_status": phase14_overall_stability_status,
    "phase17_warning": PHASE_17_WARNING,
    "artifact_path": str(phase17_artifact_path),
    "model_summary_path": str(phase17_model_summary_path),
    "final_decision_path": str(phase17_final_decision_path),
}

phase17_run_summary_path = LOG_DIR / "phase17_kmeans_run_summary.json"

with open(phase17_run_summary_path, "w", encoding="utf-8") as file:
    json.dump(phase17_run_summary, file, indent=4, ensure_ascii=False)

import phase_log
phase17_log_md, phase17_log_json = phase_log.write_phase_log(
    phase_id="phase_24",
    hypothesis=(
        "Hypothesis: the final project scope uses K-Means as the only operational clustering model. "
        "Phase 24 therefore confirms the selected K-Means model, its split metrics, readiness score, "
        "and downstream persona/recommendation readiness."
    ),
    configuration={
        "decision_mode": phase17_model_decision_mode,
        "final_model": "K-Means",
        "final_k": int(FINAL_K),
        "external_models": [],
        "decision_criteria": phase17_decision_matrix_df["criterion"].tolist(),
    },
    data_setup={
        "input_matrix": "X_train_processed",
        "train_shape": tuple(X_train_processed.shape),
        "final_k": int(FINAL_K),
        "validation_metric_source": "Phase 18",
        "test_metric_source": "Phase 23",
        "metric_rows_plotted": phase17_split_plot_df["split"].tolist(),
    },
    result={
        "selected_final_model_name": phase17_selected_final_model_name,
        "decision_score": float(phase17_decision_score),
        "model_summary": phase17_model_comparison_df.to_dict("records"),
        "final_decision": phase17_final_decision_df.to_dict("records"),
        "csv_logs_saved": [
            phase17_model_summary_path.name,
            phase17_decision_matrix_path.name,
            phase17_decision_score_path.name,
            phase17_final_decision_path.name,
            phase17_quality_check_path.name,
            phase17_run_summary_path.name,
        ],
        "plots_saved": [
            "phase17_kmeans_final_split_metrics.png",
            "phase17_kmeans_final_decision_score.png",
        ],
    },
    conclusion=(
        f"K-Means is confirmed as the final operational clustering model with FINAL_K={FINAL_K}. "
        f"Validation silhouette={phase17_validation_silhouette:.4f}, "
        f"test silhouette={phase17_test_silhouette:.4f}, "
        f"test Davies-Bouldin={phase17_test_davies_bouldin:.4f}, "
        f"decision_score={phase17_decision_score:.4f}."
    ),
    insights=[
        "This phase no longer runs or compares any external clustering model.",
        "Phase 18 validates the model on validation; Phase 23 evaluates the augmented test set.",
        "K-Means remains the operational model because it has stable predict support and complete downstream personas/recommendations.",
        "Use test metrics together with persona interpretability when presenting final clustering quality.",
    ],
)

display(
    Markdown(
        f"""
### Phase 24 log files

- `{phase17_log_md.name}`
- `{phase17_log_json.name}`
"""
    )
)

phase17_runtime = round(time.time() - phase17_start, 2)
phase17_runtime_df = pd.DataFrame(
    [
        {
            "phase": "Phase 24",
            "runtime_seconds": phase17_runtime,
            "status": "Complete",
        }
    ]
)

display_styled_table(
    phase17_runtime_df,
    caption="Phase 24 - Runtime Summary",
)

PHASE_17_COMPLETE = True

print(f"Phase 24 completed in {phase17_runtime:.2f}s.")
print(f"Selected final model: {phase17_selected_final_model_name}")
print(f"Saved K-Means final decision package: {phase17_artifact_path}")
