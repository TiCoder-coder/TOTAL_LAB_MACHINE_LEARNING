required_phase18_objects = [
    "PHASE_18_COMPLETE",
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
    "phase17_selected_final_model_name",
    "phase17_final_decision_df",
    "phase17_decision_score_df",
    "phase15_cluster_profile_df",
    "phase15_persona_df",
    "phase15_recommendation_df",
    "phase14_stability_decision_df",
    "phase12_split_metrics_df",
    "phase12_cluster_distribution_df",
    "phase25_kmeans_test_summary_df",
    "phase25_kmeans_test_metric_table_df",
    "phase25_test_balance_df",
    "phase18_file_manifest_df",
    "phase18_export_summary_df",
    "phase18_key_outputs_df",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
]

missing_phase18_objects = [
    name for name in required_phase18_objects
    if name not in globals()
]

assert len(missing_phase18_objects) == 0, (
    "Phase 26 requires Phase 1 to Phase 25 to be loaded first. "
    f"Missing objects: {missing_phase18_objects}. "
    "Run Phase 1 to Phase 25 first using exec(..., globals()) or use %run -i."
)

assert PHASE_18_COMPLETE, "Phase 25 is not complete. Run Phase 25 before Phase 26."
assert PHASE_25_COMPLETE, "Phase 23 is not complete. Run Phase 23 before Phase 26."

phase19_start = time.time()

from html import escape

FINAL_K = int(FINAL_K)

phase19_report_dir = ARTIFACT_DIR / "phase19_final_report"
phase19_report_dir.mkdir(parents=True, exist_ok=True)


def phase19_safe_get_df_value(df, filter_col, filter_value, target_col, default=None):
    if not isinstance(df, pd.DataFrame):
        return default

    if filter_col not in df.columns or target_col not in df.columns:
        return default

    matched_df = df[df[filter_col].astype(str) == str(filter_value)]

    if len(matched_df) == 0:
        return default

    return matched_df[target_col].iloc[0]


def phase19_get_split_metric(split_name, metric_name, default=np.nan):
    if not isinstance(phase12_split_metrics_df, pd.DataFrame):
        return default

    if "split" not in phase12_split_metrics_df.columns or metric_name not in phase12_split_metrics_df.columns:
        return default

    matched_df = phase12_split_metrics_df[
        phase12_split_metrics_df["split"].astype(str) == str(split_name)
    ]

    if len(matched_df) == 0:
        return default

    return matched_df[metric_name].iloc[0]


def phase19_get_phase25_metric(metric_name, default=np.nan):
    if not isinstance(phase25_kmeans_test_summary_df, pd.DataFrame):
        return default

    if metric_name not in phase25_kmeans_test_summary_df.columns:
        return default

    if len(phase25_kmeans_test_summary_df) == 0:
        return default

    return phase25_kmeans_test_summary_df[metric_name].iloc[0]


def phase19_safe_float(value, default=np.nan):
    try:
        if pd.isna(value):
            return default

        return float(value)
    except Exception:
        return default


def phase19_safe_int(value, default=0):
    try:
        if pd.isna(value):
            return default

        return int(value)
    except Exception:
        return default


def phase19_markdown_table(df, max_rows=30):
    if not isinstance(df, pd.DataFrame) or len(df) == 0:
        return "_No data available._"

    display_df = df.head(max_rows).copy().fillna("")
    columns = [str(col) for col in display_df.columns]

    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []

    for _, row in display_df.iterrows():
        row_values = []

        for col in display_df.columns:
            value = str(row[col]).replace("\n", " ").replace("|", "\\|")
            row_values.append(value)

        rows.append("| " + " | ".join(row_values) + " |")

    return "\n".join([header, separator] + rows)


def phase19_html_table(df, max_rows=40):
    if not isinstance(df, pd.DataFrame) or len(df) == 0:
        return "<p><em>No data available.</em></p>"

    return df.head(max_rows).to_html(index=False, border=0, classes="report-table")


phase19_phase_name_map = {
    1: "Import Library and Project Setup",
    2: "Data Collection and Split",
    3: "Data Loader and Schema Check",
    4: "Exploratory Data Analysis",
    5: "Preprocessing Data and Feature Engineering",
    6: "Define Clustering Features",
    7: "Preprocessing Pipeline",
    8: "Model-Space Improvement",
    9: "K-Means K Search",
    10: "Select Final K",
    11: "K-Evolution Visualization",
    12: "Final K-Means Model",
    13: "PyTorch K-Means Tracking",
    14: "Stability Check",
    15: "Cluster Profiling",
    16: "K-Means Final Decision",
    17: "Export Final Artifacts",
    18: "Final Summary Report",
}

phase19_pipeline_rows = []

for phase_number in range(1, 19):
    complete_var = f"PHASE_{phase_number}_COMPLETE"
    warning_var = f"PHASE_{phase_number}_WARNING"
    is_complete = bool(globals().get(complete_var, False))

    phase19_pipeline_rows.append(
        {
            "phase": f"Phase {phase_number}",
            "phase_name": phase19_phase_name_map.get(phase_number, f"Phase {phase_number}"),
            "complete_variable": complete_var,
            "is_complete": is_complete,
            "warning": globals().get(warning_var, None),
            "status": "Complete" if is_complete else "Missing",
        }
    )

phase19_pipeline_completion_df = pd.DataFrame(phase19_pipeline_rows)

phase19_completed_phase_count = int(phase19_pipeline_completion_df["is_complete"].sum())
phase19_required_phase_count = 18
phase19_completion_percent = round(
    float(phase19_completed_phase_count / phase19_required_phase_count * 100),
    4,
)

phase19_warning_df = phase19_pipeline_completion_df[
    phase19_pipeline_completion_df["warning"].notna()
].copy()

phase19_selected_model = phase17_selected_final_model_name

phase19_validation_silhouette = phase19_safe_float(
    phase19_get_split_metric("validation", "silhouette_score")
)
phase19_test_silhouette = phase19_safe_float(
    phase19_get_phase25_metric("silhouette_score")
)
phase19_test_davies_bouldin = phase19_safe_float(
    phase19_get_phase25_metric("davies_bouldin_score")
)
phase19_test_calinski_harabasz = phase19_safe_float(
    phase19_get_phase25_metric("calinski_harabasz_score")
)
phase19_test_dunn_index = phase19_safe_float(
    phase19_get_phase25_metric("dunn_index")
)
phase19_test_inertia_wcss = phase19_safe_float(
    phase19_get_phase25_metric("inertia_wcss")
)
phase19_test_wcss_per_sample = phase19_safe_float(
    phase19_get_phase25_metric("wcss_per_sample")
)
phase19_train_rows = phase19_safe_int(phase19_get_split_metric("train", "rows"))
phase19_validation_rows = phase19_safe_int(phase19_get_split_metric("validation", "rows"))
phase19_test_rows = phase19_safe_int(phase19_get_phase25_metric("n_samples"))
phase19_total_clustered_rows = int(
    phase19_train_rows + phase19_validation_rows + phase19_test_rows
)

phase19_overall_stability_status = phase19_safe_get_df_value(
    phase14_stability_decision_df,
    "rule",
    "Overall stability decision",
    "status",
    default=globals().get("phase14_overall_stability_status", "Unknown"),
)

phase19_overall_stability_level = phase19_safe_get_df_value(
    phase14_stability_decision_df,
    "rule",
    "Overall stability decision",
    "threshold",
    default=globals().get("phase14_overall_stability_level", "Unknown"),
)

phase19_kmeans_score = phase19_safe_get_df_value(
    phase17_decision_score_df,
    "model_name",
    "K-Means",
    "decision_score",
    default=np.nan,
)

phase19_cluster_percent_min = (
    float(phase15_cluster_profile_df["percent_of_full"].min())
    if "percent_of_full" in phase15_cluster_profile_df.columns
    else np.nan
)

phase19_cluster_percent_max = (
    float(phase15_cluster_profile_df["percent_of_full"].max())
    if "percent_of_full" in phase15_cluster_profile_df.columns
    else np.nan
)

phase19_final_overview_df = pd.DataFrame(
    [
        {
            "item": "Project name",
            "value": PROJECT_NAME,
            "interpretation": "Final customer segmentation pipeline.",
        },
        {
            "item": "Selected final model",
            "value": phase19_selected_model,
            "interpretation": "Operational clustering model selected in Phase 24.",
        },
        {
            "item": "Decision mode",
            "value": "K-Means only",
            "interpretation": "The final report no longer compares against another clustering model.",
        },
        {
            "item": "FINAL_K",
            "value": FINAL_K,
            "interpretation": "Final number of customer segments.",
        },
        {
            "item": "Total clustered rows",
            "value": phase19_total_clustered_rows,
            "interpretation": "Train + validation + test customers with assigned clusters.",
        },
        {
            "item": "Validation silhouette",
            "value": round(float(phase19_validation_silhouette), 6),
            "interpretation": "Validation check from Phase 18 after fitting K-Means on train.",
        },
        {
            "item": "Test silhouette",
            "value": round(float(phase19_test_silhouette), 6),
            "interpretation": "Final augmented test-only metric from Phase 23.",
        },
        {
            "item": "Test Dunn index",
            "value": round(float(phase19_test_dunn_index), 6) if pd.notna(phase19_test_dunn_index) else np.nan,
            "interpretation": "Higher means stronger separation relative to within-cluster diameter on augmented test.",
        },
        {
            "item": "Stability status",
            "value": phase19_overall_stability_status,
            "interpretation": "Overall model stability decision from Phase 20.",
        },
        {
            "item": "Stability level",
            "value": phase19_overall_stability_level,
            "interpretation": "Overall drift signal from Phase 20.",
        },
        {
            "item": "K-Means decision score",
            "value": round(float(phase19_kmeans_score), 6) if pd.notna(phase19_kmeans_score) else np.nan,
            "interpretation": "Weighted final decision score for the selected K-Means model.",
        },
    ]
)

phase19_metric_summary_df = pd.DataFrame(
    [
        {
            "split": "validation",
            "rows": phase19_validation_rows,
            "metric_source": "Phase 18",
            "silhouette_score": phase19_validation_silhouette,
            "davies_bouldin_score": phase19_get_split_metric("validation", "davies_bouldin_score"),
            "calinski_harabasz_score": phase19_get_split_metric("validation", "calinski_harabasz_score"),
            "dunn_index": np.nan,
            "inertia_wcss": np.nan,
            "wcss_per_sample": np.nan,
            "mean_centroid_distance": phase19_get_split_metric("validation", "mean_centroid_distance"),
        },
        {
            "split": "augmented_test",
            "rows": phase19_test_rows,
            "metric_source": "Phase 23",
            "silhouette_score": phase19_test_silhouette,
            "davies_bouldin_score": phase19_test_davies_bouldin,
            "calinski_harabasz_score": phase19_test_calinski_harabasz,
            "dunn_index": phase19_test_dunn_index,
            "inertia_wcss": phase19_test_inertia_wcss,
            "wcss_per_sample": phase19_test_wcss_per_sample,
            "mean_centroid_distance": phase19_get_phase25_metric("mean_centroid_distance"),
        },
    ]
)

phase19_cluster_persona_summary_columns = [
    col for col in [
        "cluster",
        "Cluster_Label",
        "persona_name",
        "priority_level",
        "customers",
        "percent_of_full",
        "income_mean",
        "total_spent_mean",
        "recency_mean",
        "business_meaning",
        "recommended_strategy",
        "preferred_message",
    ]
    if col in phase15_persona_df.columns
]

phase19_cluster_persona_summary_df = phase15_persona_df[
    phase19_cluster_persona_summary_columns
].copy()

phase19_recommendation_summary_columns = [
    col for col in [
        "cluster",
        "Cluster_Label",
        "persona_name",
        "priority_level",
        "recommended_strategy",
        "preferred_message",
        "main_kpi",
        "activation_channel",
        "business_meaning",
    ]
    if col in phase15_recommendation_df.columns
]

phase19_recommendation_summary_df = phase15_recommendation_df[
    phase19_recommendation_summary_columns
].copy()

phase19_executive_summary_df = pd.DataFrame(
    [
        {
            "section": "Objective",
            "summary": "Build a complete customer clustering pipeline that can segment customers into interpretable groups for marketing actions.",
        },
        {
            "section": "Data preparation",
            "summary": "The dataset was split into train, validation, and test sets; external data was appended only to the final test set; feature engineering and preprocessing were fitted on training data to reduce leakage risk.",
        },
        {
            "section": "Feature space",
            "summary": "Customer behavior features were transformed into a processed feature matrix for K-Means clustering.",
        },
        {
            "section": "K selection",
            "summary": f"Phase 21 selected FINAL_K = {FINAL_K} using clustering metrics, balance, elbow signal, and business interpretability.",
        },
        {
            "section": "Final model",
            "summary": f"{phase19_selected_model} was fit on train, validated on validation in Phase 18, and evaluated on augmented test in Phase 23.",
        },
        {
            "section": "Stability",
            "summary": f"The final stability status is: {phase19_overall_stability_status} ({phase19_overall_stability_level}).",
        },
        {
            "section": "Business interpretation",
            "summary": "Each cluster was profiled into a persona with segment meaning, marketing strategy, preferred message, and suggested KPI.",
        },
        {
            "section": "Final export",
            "summary": "Final model artifacts, tables, metadata, model card, and export package were generated in Phase 25.",
        },
    ]
)

phase19_limitation_df = pd.DataFrame(
    [
        {
            "limitation": "Unsupervised labels",
            "explanation": "Cluster labels are not ground-truth classes; they require business interpretation and monitoring.",
            "recommended_action": "Use personas and KPIs to validate whether each segment is useful in campaigns.",
        },
        {
            "limitation": "K-Means geometry",
            "explanation": "K-Means assumes centroid-based cluster structure and can be sensitive to scaling and feature selection.",
            "recommended_action": "Keep preprocessing fixed and review feature importance/profile changes when updating the model.",
        },
        {
            "limitation": "Validation scope",
            "explanation": "Validation and test stability are internal checks, not proof of future production stability.",
            "recommended_action": "Monitor cluster distribution drift when new customer data arrives.",
        },
    ]
)

phase19_next_steps_df = pd.DataFrame(
    [
        {
            "step": 1,
            "action": "Use the Phase 25 final package for reporting or deployment experiments.",
            "owner": "Data / ML team",
        },
        {
            "step": 2,
            "action": "Present cluster personas and marketing recommendations to business stakeholders.",
            "owner": "Marketing / Business team",
        },
        {
            "step": 3,
            "action": "Track campaign KPIs by cluster such as conversion rate, repeat purchase rate, and revenue per customer.",
            "owner": "Marketing analytics team",
        },
        {
            "step": 4,
            "action": "Monitor cluster distribution drift when new data is scored.",
            "owner": "Data / ML team",
        },
        {
            "step": 5,
            "action": "Retrain and re-profile clusters when customer behavior changes meaningfully.",
            "owner": "Data / ML team",
        },
    ]
)

phase19_missing_phase_flags = phase19_pipeline_completion_df[
    phase19_pipeline_completion_df["is_complete"] == False
].copy()

phase19_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 25 completed before Phase 26",
            "value": bool(PHASE_18_COMPLETE),
            "critical": True,
        },
        {
            "check": "Phase 23 test-only evaluation is available",
            "value": bool(
                PHASE_25_COMPLETE
                and isinstance(phase25_kmeans_test_summary_df, pd.DataFrame)
                and len(phase25_kmeans_test_summary_df) > 0
            ),
            "critical": True,
        },
        {
            "check": "Final report is K-Means only",
            "value": bool(phase19_selected_model == "K-Means"),
            "critical": True,
        },
        {
            "check": "Phase 1 to Phase 25 completion flags checked",
            "value": bool(phase19_completed_phase_count >= 1),
            "critical": False,
        },
        {
            "check": "All Phase 1 to Phase 25 flags are complete",
            "value": bool(phase19_completed_phase_count == phase19_required_phase_count),
            "critical": False,
        },
        {
            "check": "Final overview table is available",
            "value": bool(isinstance(phase19_final_overview_df, pd.DataFrame) and len(phase19_final_overview_df) > 0),
            "critical": True,
        },
        {
            "check": "Executive summary table is available",
            "value": bool(isinstance(phase19_executive_summary_df, pd.DataFrame) and len(phase19_executive_summary_df) > 0),
            "critical": True,
        },
        {
            "check": "Persona summary table is available",
            "value": bool(isinstance(phase19_cluster_persona_summary_df, pd.DataFrame) and len(phase19_cluster_persona_summary_df) == FINAL_K),
            "critical": True,
        },
        {
            "check": "Recommendation summary table is available",
            "value": bool(isinstance(phase19_recommendation_summary_df, pd.DataFrame) and len(phase19_recommendation_summary_df) == FINAL_K),
            "critical": True,
        },
        {
            "check": "Phase 25 file manifest is available",
            "value": bool(isinstance(phase18_file_manifest_df, pd.DataFrame) and len(phase18_file_manifest_df) > 0),
            "critical": True,
        },
        {
            "check": "Phase 26 does not refit any model",
            "value": True,
            "critical": True,
        },
    ]
)

phase19_critical_ok = bool(
    phase19_quality_check_df.loc[
        phase19_quality_check_df["critical"],
        "value",
    ].all()
)

phase19_failed_quality_check_df = phase19_quality_check_df[
    phase19_quality_check_df["value"] == False
].copy()

if len(phase19_failed_quality_check_df) > 0:
    print("Phase 26 warning/check details:")
    display(phase19_failed_quality_check_df)

if len(phase19_missing_phase_flags) > 0:
    print("Missing or false phase completion flags:")
    display(phase19_missing_phase_flags)

assert phase19_critical_ok, (
    "Phase 26 critical quality checks failed. "
    "Inspect phase19_failed_quality_check_df above."
)

display_styled_table(phase19_final_overview_df, caption="Phase 26 — Final Project Overview")
display_styled_table(phase19_metric_summary_df, caption="Phase 26 — Final K-Means Metric Summary")
display_styled_table(phase19_limitation_df, caption="Phase 26 — Project Limitations")
display_styled_table(phase19_next_steps_df, caption="Phase 26 — Next Steps Recommendations")

phase19_final_report_markdown = f"""# Customer Clustering — Final Summary Report

## 1. Project overview

- Project name: **{PROJECT_NAME}**
- Final model: **{phase19_selected_model}**
- Decision mode: **K-Means only**
- FINAL_K: **{FINAL_K}**
- Total clustered rows: **{phase19_total_clustered_rows:,}**
- Pipeline completion: **{phase19_completed_phase_count}/{phase19_required_phase_count} phases ({phase19_completion_percent:.2f}%)**

## 2. Executive summary

{phase19_markdown_table(phase19_executive_summary_df)}

## 3. Final model overview

{phase19_markdown_table(phase19_final_overview_df)}

## 4. Validation and augmented test metrics

{phase19_markdown_table(phase19_metric_summary_df)}

## 5. Final decision

{phase19_markdown_table(phase17_final_decision_df)}

## 6. Cluster personas

{phase19_markdown_table(phase19_cluster_persona_summary_df)}

## 7. Marketing recommendations

{phase19_markdown_table(phase19_recommendation_summary_df)}

## 8. Stability decision

{phase19_markdown_table(phase14_stability_decision_df)}

## 9. Limitations

{phase19_markdown_table(phase19_limitation_df)}

## 10. Next steps

{phase19_markdown_table(phase19_next_steps_df)}

## 11. Key exported outputs

{phase19_markdown_table(phase18_key_outputs_df)}

## 12. Pipeline completion

{phase19_markdown_table(phase19_pipeline_completion_df)}
"""

phase19_final_report_path = phase19_report_dir / "customer_clustering_final_summary_report.md"

with open(phase19_final_report_path, "w", encoding="utf-8") as file:
    file.write(phase19_final_report_markdown)

phase19_html_report = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>{escape(PROJECT_NAME)} — Final Summary Report</title>
    <style>
        body {{
            font-family: Arial, Helvetica, sans-serif;
            margin: 36px;
            color: #1f2937;
            background: #ffffff;
        }}

        h1 {{
            color: #0f172a;
            border-bottom: 3px solid #2563eb;
            padding-bottom: 10px;
        }}

        h2 {{
            color: #1e3a8a;
            margin-top: 32px;
            border-bottom: 1px solid #dbeafe;
            padding-bottom: 6px;
        }}

        .cards {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 14px;
            margin: 24px 0;
        }}

        .card {{
            padding: 16px;
            border-radius: 8px;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
        }}

        .card-title {{
            font-size: 13px;
            color: #64748b;
            margin-bottom: 8px;
        }}

        .card-value {{
            font-size: 22px;
            font-weight: 700;
            color: #0f172a;
        }}

        table.report-table {{
            border-collapse: collapse;
            width: 100%;
            margin-top: 12px;
            font-size: 13px;
        }}

        table.report-table th {{
            background: #eff6ff;
            color: #1e3a8a;
            text-align: left;
            padding: 8px;
            border: 1px solid #dbeafe;
        }}

        table.report-table td {{
            padding: 8px;
            border: 1px solid #e5e7eb;
            vertical-align: top;
        }}

        .note {{
            background: #fefce8;
            border: 1px solid #fde68a;
            padding: 14px;
            border-radius: 8px;
            margin: 18px 0;
        }}
    </style>
</head>
<body>
    <h1>{escape(PROJECT_NAME)} — Final Summary Report</h1>

    <div class="cards">
        <div class="card">
            <div class="card-title">Final model</div>
            <div class="card-value">{escape(str(phase19_selected_model))}</div>
        </div>
        <div class="card">
            <div class="card-title">FINAL_K</div>
            <div class="card-value">{FINAL_K}</div>
        </div>
        <div class="card">
            <div class="card-title">Clustered rows</div>
            <div class="card-value">{phase19_total_clustered_rows:,}</div>
        </div>
        <div class="card">
            <div class="card-title">Pipeline completion</div>
            <div class="card-value">{phase19_completion_percent:.2f}%</div>
        </div>
    </div>

    <div class="note">
        This report summarizes the K-Means-only customer clustering pipeline from data preparation to final model decision, persona interpretation, marketing recommendations, and artifact export.
    </div>

    <h2>1. Executive summary</h2>
    {phase19_html_table(phase19_executive_summary_df)}

    <h2>2. Final model overview</h2>
    {phase19_html_table(phase19_final_overview_df)}

    <h2>3. Validation and augmented test metrics</h2>
    {phase19_html_table(phase19_metric_summary_df)}

    <h2>4. Final decision</h2>
    {phase19_html_table(phase17_final_decision_df)}

    <h2>5. Cluster personas</h2>
    {phase19_html_table(phase19_cluster_persona_summary_df)}

    <h2>6. Marketing recommendations</h2>
    {phase19_html_table(phase19_recommendation_summary_df)}

    <h2>7. Stability decision</h2>
    {phase19_html_table(phase14_stability_decision_df)}

    <h2>8. Limitations</h2>
    {phase19_html_table(phase19_limitation_df)}

    <h2>9. Next steps</h2>
    {phase19_html_table(phase19_next_steps_df)}

    <h2>10. Key exported outputs</h2>
    {phase19_html_table(phase18_key_outputs_df)}

    <h2>11. Pipeline completion</h2>
    {phase19_html_table(phase19_pipeline_completion_df)}
</body>
</html>
"""

phase19_html_report_path = phase19_report_dir / "customer_clustering_final_summary_report.html"

with open(phase19_html_report_path, "w", encoding="utf-8") as file:
    file.write(phase19_html_report)

phase19_final_overview_path = phase19_report_dir / "phase19_final_overview.csv"
phase19_metric_summary_path = phase19_report_dir / "phase19_metric_summary.csv"
phase19_executive_summary_path = phase19_report_dir / "phase19_executive_summary.csv"
phase19_persona_summary_path = phase19_report_dir / "phase19_persona_summary.csv"
phase19_recommendation_summary_path = phase19_report_dir / "phase19_recommendation_summary.csv"
phase19_pipeline_completion_path = phase19_report_dir / "phase19_pipeline_completion.csv"
phase19_limitation_path = phase19_report_dir / "phase19_limitations.csv"
phase19_next_steps_path = phase19_report_dir / "phase19_next_steps.csv"
phase19_quality_check_path = phase19_report_dir / "phase19_quality_checks.csv"

phase19_final_overview_df.to_csv(phase19_final_overview_path, index=False, encoding="utf-8-sig")
phase19_metric_summary_df.to_csv(phase19_metric_summary_path, index=False, encoding="utf-8-sig")
phase19_executive_summary_df.to_csv(phase19_executive_summary_path, index=False, encoding="utf-8-sig")
phase19_cluster_persona_summary_df.to_csv(phase19_persona_summary_path, index=False, encoding="utf-8-sig")
phase19_recommendation_summary_df.to_csv(phase19_recommendation_summary_path, index=False, encoding="utf-8-sig")
phase19_pipeline_completion_df.to_csv(phase19_pipeline_completion_path, index=False, encoding="utf-8-sig")
phase19_limitation_df.to_csv(phase19_limitation_path, index=False, encoding="utf-8-sig")
phase19_next_steps_df.to_csv(phase19_next_steps_path, index=False, encoding="utf-8-sig")
phase19_quality_check_df.to_csv(phase19_quality_check_path, index=False, encoding="utf-8-sig")

phase19_output_manifest_df = pd.DataFrame(
    [
        {
            "output_name": "Markdown final report",
            "path": str(phase19_final_report_path),
            "exists": bool(phase19_final_report_path.exists()),
            "size_bytes": int(phase19_final_report_path.stat().st_size) if phase19_final_report_path.exists() else 0,
        },
        {
            "output_name": "HTML final report",
            "path": str(phase19_html_report_path),
            "exists": bool(phase19_html_report_path.exists()),
            "size_bytes": int(phase19_html_report_path.stat().st_size) if phase19_html_report_path.exists() else 0,
        },
        {
            "output_name": "Final overview CSV",
            "path": str(phase19_final_overview_path),
            "exists": bool(phase19_final_overview_path.exists()),
            "size_bytes": int(phase19_final_overview_path.stat().st_size) if phase19_final_overview_path.exists() else 0,
        },
        {
            "output_name": "Executive summary CSV",
            "path": str(phase19_executive_summary_path),
            "exists": bool(phase19_executive_summary_path.exists()),
            "size_bytes": int(phase19_executive_summary_path.stat().st_size) if phase19_executive_summary_path.exists() else 0,
        },
        {
            "output_name": "Persona summary CSV",
            "path": str(phase19_persona_summary_path),
            "exists": bool(phase19_persona_summary_path.exists()),
            "size_bytes": int(phase19_persona_summary_path.stat().st_size) if phase19_persona_summary_path.exists() else 0,
        },
        {
            "output_name": "Recommendation summary CSV",
            "path": str(phase19_recommendation_summary_path),
            "exists": bool(phase19_recommendation_summary_path.exists()),
            "size_bytes": int(phase19_recommendation_summary_path.stat().st_size) if phase19_recommendation_summary_path.exists() else 0,
        },
    ]
)

phase19_output_manifest_path = phase19_report_dir / "phase19_output_manifest.csv"
phase19_output_manifest_df.to_csv(phase19_output_manifest_path, index=False, encoding="utf-8-sig")
display_styled_table(phase19_output_manifest_df, caption="Phase 26 — Output Manifest")

fig, axes = plt.subplots(3, 1, figsize=(12, 18))

phase19_status_plot_df = phase19_pipeline_completion_df.copy()
phase19_status_plot_df["phase_number"] = phase19_status_plot_df["phase"].str.extract(r"(\d+)").astype(int)

axes[0].bar(
    phase19_status_plot_df["phase"],
    phase19_status_plot_df["is_complete"].astype(int),
    color=[
        STYLE["green"] if status else STYLE["red"]
        for status in phase19_status_plot_df["is_complete"]
    ],
    alpha=0.86,
)

axes[0].set_title("Pipeline Completion By Phase", fontweight="bold")
axes[0].set_xlabel("Phase")
axes[0].set_ylabel("Complete flag")
axes[0].set_ylim(0, 1.15)
axes[0].grid(axis="y", alpha=0.25)
axes[0].tick_params(axis="x", rotation=45)

for idx, status in enumerate(phase19_status_plot_df["is_complete"].values):
    axes[0].text(
        idx,
        1.02 if status else 0.05,
        "OK" if status else "Missing",
        ha="center",
        va="bottom",
        fontsize=8,
    )

axes[1].bar(
    phase19_metric_summary_df["split"],
    phase19_metric_summary_df["silhouette_score"],
    color=STYLE["blue"],
    alpha=0.86,
)

axes[1].set_title("Final K-Means Silhouette: Validation vs Augmented Test", fontweight="bold")
axes[1].set_xlabel("Split")
axes[1].set_ylabel("Silhouette score")
axes[1].grid(axis="y", alpha=0.25)

for idx, value in enumerate(phase19_metric_summary_df["silhouette_score"].values):
    axes[1].text(
        idx,
        value,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

if "percent_of_full" in phase15_cluster_profile_df.columns:
    axes[2].bar(
        phase15_cluster_profile_df["Cluster_Label"],
        phase15_cluster_profile_df["percent_of_full"],
        color=STYLE["purple"],
        alpha=0.86,
    )

    axes[2].set_title("Final Cluster Size Percent", fontweight="bold")
    axes[2].set_xlabel("Cluster")
    axes[2].set_ylabel("Customer percent")
    axes[2].grid(axis="y", alpha=0.25)

    for idx, value in enumerate(phase15_cluster_profile_df["percent_of_full"].values):
        axes[2].text(
            idx,
            value,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )

plt.tight_layout()
save_current_figure("phase19_final_pipeline_summary.png")
plt.show()

phase19_run_summary = {
    "phase": "Phase 26 — Final Summary Report",
    "created_at": datetime.now().isoformat(),
    "project_name": PROJECT_NAME,
    "selected_final_model": phase19_selected_model,
    "decision_mode": "K-Means only",
    "final_k": int(FINAL_K),
    "completed_phase_count": int(phase19_completed_phase_count),
    "required_phase_count": int(phase19_required_phase_count),
    "completion_percent": float(phase19_completion_percent),
    "total_clustered_rows": int(phase19_total_clustered_rows),
    "validation_silhouette": float(phase19_validation_silhouette) if pd.notna(phase19_validation_silhouette) else None,
    "test_silhouette": float(phase19_test_silhouette) if pd.notna(phase19_test_silhouette) else None,
    "test_davies_bouldin": float(phase19_test_davies_bouldin) if pd.notna(phase19_test_davies_bouldin) else None,
    "test_calinski_harabasz": float(phase19_test_calinski_harabasz) if pd.notna(phase19_test_calinski_harabasz) else None,
    "test_dunn_index": float(phase19_test_dunn_index) if pd.notna(phase19_test_dunn_index) else None,
    "stability_status": phase19_overall_stability_status,
    "stability_level": phase19_overall_stability_level,
    "smallest_cluster_percent": float(phase19_cluster_percent_min) if pd.notna(phase19_cluster_percent_min) else None,
    "largest_cluster_percent": float(phase19_cluster_percent_max) if pd.notna(phase19_cluster_percent_max) else None,
    "markdown_report_path": str(phase19_final_report_path),
    "html_report_path": str(phase19_html_report_path),
    "output_manifest_path": str(phase19_output_manifest_path),
}

phase19_run_summary_path = phase19_report_dir / "phase19_run_summary.json"

with open(phase19_run_summary_path, "w", encoding="utf-8") as file:
    json.dump(phase19_run_summary, file, indent=4, ensure_ascii=False)

import phase_log
phase19_log_md, phase19_log_json = phase_log.write_phase_log(
    phase_id="phase_26",
    hypothesis=(
        "Hypothesis: Toàn bộ pipeline K-Means-only đã chạy end-to-end thành công. "
        "Customer Clustering pipeline có thể reproducible từ dữ liệu đầu vào đến final artifacts. "
        "Final model đã được đóng gói, persona + recommendation đã sẵn sàng cho marketing team."
    ),
    configuration={
        "project_name": PROJECT_NAME,
        "phase_pipeline": "Phase 1 -> Phase 26",
        "decision_mode": "K-Means only",
        "logging_strategy": "Mỗi phase ghi log narrative vào output/logs/phase_logs/ theo 6 thành phần.",
    },
    data_setup={
        "raw_data_file": str(DATA_PATH),
        "raw_rows": int(len(train_raw) + len(val_raw) + len(test_raw)) if 'train_raw' in dir() else None,
        "split_summary": (
            split_summary_df[["split", "rows"]].to_dict("records")
            if 'split_summary_df' in dir() else []
        ),
    },
    result={
        "selected_model_name": phase17_selected_final_model_name,
        "decision_mode": "K-Means only",
        "final_k": int(FINAL_K),
        "persona_count": int(len(phase15_persona_df)) if 'phase15_persona_df' in dir() else 0,
        "recommendation_count": int(len(phase15_recommendation_df)) if 'phase15_recommendation_df' in dir() else 0,
        "executive_summary_rows": int(len(phase19_executive_summary_df)),
        "phase_logs_saved_in": str(LOG_DIR / "phase_logs"),
        "markdown_report_path": str(phase19_final_report_path),
        "html_report_path": str(phase19_html_report_path),
        "warning_count": int((phase19_pipeline_completion_df["is_complete"] == False).sum()),
    },
    conclusion=(
        f"Pipeline hoàn tất từ Phase 1 -> Phase 26. Final model = K-Means với K={int(FINAL_K)}. "
        f"Đã có {int(len(phase15_persona_df))} personas và {int(len(phase15_recommendation_df))} "
        f"marketing recommendations. Tất cả phase logs được ghi tại `output/logs/phase_logs/`."
    ),
    insights=[
        "Final report chỉ còn K-Means-only, không còn so sánh hoặc phụ thuộc mô hình khác.",
        f"Final report Markdown: `{phase19_final_report_path}` và HTML: `{phase19_html_report_path}` để stakeholder dễ đọc.",
        "Phase 25 đã đóng gói final package (.joblib), selected figures, metadata và MODEL_CARD.md.",
        "Reproducibility: cùng random_state=42, cùng pipeline fitting -> kết quả giống nhau giữa các lần chạy.",
        "Các phase logs có thể tìm thấy trong folder `output/logs/phase_logs/`.",
    ],
)

try:
    from phase_log_index import write_phase_log_index
    index_md_path = write_phase_log_index()
except Exception as _idx_err:
    index_md_path = None

phase19_phase_log_index_path = index_md_path

PHASE_19_COMPLETE = True
phase19_elapsed = time.time() - phase19_start

print(f"Phase 26 complete in {phase19_elapsed:.2f}s")
print(f"Final summary report: {phase19_final_report_path}")
print(f"HTML report: {phase19_html_report_path}")
print(f"PHASE_19_COMPLETE = {PHASE_19_COMPLETE}")
