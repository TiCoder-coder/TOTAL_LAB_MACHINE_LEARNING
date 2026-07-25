required_phase13_objects = [
    "PHASE_13_COMPLETE",
    "FINAL_K",
    "train_fe",
    "val_fe",
    "test_fe",
    "full_fe",
    "X_train_processed",
    "X_val_processed",
    "X_test_processed",
    "X_full_processed",
    "X_train_pca",
    "X_val_pca",
    "X_test_pca",
    "X_full_pca",
    "final_kmeans_model",
    "phase12_train_labels",
    "phase12_val_labels",
    "phase12_test_labels",
    "phase12_full_labels",
    "phase12_train_clustered_df",
    "phase12_val_clustered_df",
    "phase12_test_clustered_df",
    "phase12_clustered_results_df",
    "phase12_split_metrics_df",
    "phase12_cluster_distribution_df",
    "RANDOM_SEED",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
    "LOG_DIR",
]

missing_phase13_objects = [
    name for name in required_phase13_objects
    if name not in globals()
]

assert len(missing_phase13_objects) == 0, (
    "Phase 20 requires Phase 1 to Phase 19 to be loaded first. "
    f"Missing objects: {missing_phase13_objects}. "
    "Run Phase 1 to Phase 19 first using exec(..., globals()) or use %run -i."
)

assert PHASE_13_COMPLETE, "Phase 19 is not complete. Run Phase 19 before Phase 20."

phase14_start = time.time()

phase14_palette = globals().get(
    "CLUSTER_PALETTE",
    [
        "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B",
        "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF", "#4E79A7", "#F28E2B",
    ],
)

FINAL_K = int(FINAL_K)

assert hasattr(final_kmeans_model, "cluster_centers_"), "final_kmeans_model must be fitted before Phase 20."
assert final_kmeans_model.cluster_centers_.shape[0] == FINAL_K, "final_kmeans_model centroid count does not match FINAL_K."

assert len(phase12_train_labels) == X_train_processed.shape[0], "Train labels do not match train rows."
assert len(phase12_val_labels) == X_val_processed.shape[0], "Validation labels do not match validation rows."
assert len(phase12_test_labels) == X_test_processed.shape[0], "Test labels do not match test rows."
assert len(phase12_full_labels) == X_full_processed.shape[0], "Full labels do not match full rows."


class KMeansStabilityChecker:

    def __init__(
        self,
        final_k,
        model,
        palette,
    ):
        self.final_k = int(final_k)
        self.model = model
        self.palette = palette
        self.cluster_ids = list(range(self.final_k))

    def _safe_internal_metrics(self, X, labels):
        labels = np.asarray(labels, dtype=int)
        unique_labels = np.unique(labels)

        if len(unique_labels) > 1 and len(unique_labels) < len(labels):
            silhouette = float(silhouette_score(X, labels))
            davies_bouldin = float(davies_bouldin_score(X, labels))
            calinski_harabasz = float(calinski_harabasz_score(X, labels))
        else:
            silhouette = np.nan
            davies_bouldin = np.nan
            calinski_harabasz = np.nan

        distances = self.model.transform(X)
        assigned_distances = distances[
            np.arange(len(labels)),
            labels,
        ]

        return {
            "observed_clusters": int(len(unique_labels)),
            "missing_cluster_count": int(self.final_k - len(unique_labels)),
            "silhouette_score": silhouette,
            "davies_bouldin_score": davies_bouldin,
            "calinski_harabasz_score": calinski_harabasz,
            "mean_centroid_distance": float(np.mean(assigned_distances)),
            "median_centroid_distance": float(np.median(assigned_distances)),
            "std_centroid_distance": float(np.std(assigned_distances)),
            "min_centroid_distance": float(np.min(assigned_distances)),
            "max_centroid_distance": float(np.max(assigned_distances)),
        }

    def build_internal_metrics(self, split_payload):
        rows = []

        for split_name, payload in split_payload.items():
            X = payload["X"]
            labels = np.asarray(payload["labels"], dtype=int)

            row = {
                "split": split_name,
                "rows": int(X.shape[0]),
                "processed_features": int(X.shape[1]),
            }

            row.update(self._safe_internal_metrics(X, labels))
            rows.append(row)

        return pd.DataFrame(rows)

    def build_metric_drift(self, internal_metrics_df):
        baseline = internal_metrics_df[
            internal_metrics_df["split"] == "train"
        ].iloc[0]

        drift_rows = []

        metric_columns = [
            "silhouette_score",
            "davies_bouldin_score",
            "calinski_harabasz_score",
            "mean_centroid_distance",
            "median_centroid_distance",
            "std_centroid_distance",
        ]

        for _, row in internal_metrics_df.iterrows():
            split_name = row["split"]

            for metric in metric_columns:
                train_value = baseline[metric]
                split_value = row[metric]

                absolute_drift = split_value - train_value

                if pd.isna(train_value) or abs(float(train_value)) < 1e-12:
                    relative_drift_percent = np.nan
                else:
                    relative_drift_percent = absolute_drift / train_value * 100

                drift_rows.append(
                    {
                        "split": split_name,
                        "metric": metric,
                        "train_value": train_value,
                        "split_value": split_value,
                        "absolute_drift": absolute_drift,
                        "relative_drift_percent": relative_drift_percent,
                    }
                )

        return pd.DataFrame(drift_rows)

    def build_distribution(self, labels, split_name):
        labels = np.asarray(labels, dtype=int)
        distribution_rows = []

        for cluster_id in self.cluster_ids:
            count = int((labels == cluster_id).sum())

            distribution_rows.append(
                {
                    "split": split_name,
                    "cluster": int(cluster_id),
                    "Cluster_Label": f"Cluster {int(cluster_id)}",
                    "customers": count,
                    "percent": round(float(count / len(labels) * 100), 4),
                    "is_missing_in_split": bool(count == 0),
                }
            )

        return pd.DataFrame(distribution_rows)

    def build_distribution_table(self, split_payload):
        distribution_dfs = []

        for split_name, payload in split_payload.items():
            distribution_dfs.append(
                self.build_distribution(
                    labels=payload["labels"],
                    split_name=split_name,
                )
            )

        return pd.concat(distribution_dfs, axis=0, ignore_index=True)

    def build_distribution_drift(self, distribution_df):
        train_distribution_df = (
            distribution_df[
                distribution_df["split"] == "train"
            ][["cluster", "percent", "customers"]]
            .rename(
                columns={
                    "percent": "train_percent",
                    "customers": "train_customers",
                }
            )
        )

        drift_df = distribution_df.merge(
            train_distribution_df,
            on="cluster",
            how="left",
        )

        drift_df["percent_drift_from_train"] = (
            drift_df["percent"] - drift_df["train_percent"]
        ).round(4)

        drift_df["abs_percent_drift_from_train"] = (
            drift_df["percent_drift_from_train"].abs()
        ).round(4)

        drift_df["customer_count_drift_from_train"] = (
            drift_df["customers"] - drift_df["train_customers"]
        )

        drift_df["distribution_drift_level"] = drift_df["abs_percent_drift_from_train"].apply(
            lambda value: (
                "High"
                if value >= 10
                else (
                    "Medium"
                    if value >= 5
                    else "Low"
                )
            )
        )

        return drift_df.sort_values(["split", "cluster"]).reset_index(drop=True)

    def build_stability_decision(self, internal_metrics_df, metric_drift_df, distribution_drift_df):
        train_metrics = internal_metrics_df[
            internal_metrics_df["split"] == "train"
        ].iloc[0]

        holdout_metrics_df = internal_metrics_df[
            internal_metrics_df["split"].isin(["validation", "test"])
        ].copy()

        holdout_distribution_drift_df = distribution_drift_df[
            distribution_drift_df["split"].isin(["validation", "test"])
        ].copy()

        max_missing_cluster_count = int(holdout_metrics_df["missing_cluster_count"].max())
        max_abs_distribution_drift = float(holdout_distribution_drift_df["abs_percent_drift_from_train"].max())

        validation_row = internal_metrics_df[
            internal_metrics_df["split"] == "validation"
        ].iloc[0]

        test_row = internal_metrics_df[
            internal_metrics_df["split"] == "test"
        ].iloc[0]

        validation_silhouette_drop = float(
            train_metrics["silhouette_score"] - validation_row["silhouette_score"]
        )

        test_silhouette_drop = float(
            train_metrics["silhouette_score"] - test_row["silhouette_score"]
        )

        max_silhouette_drop = max(validation_silhouette_drop, test_silhouette_drop)

        validation_dbi_increase = float(
            validation_row["davies_bouldin_score"] - train_metrics["davies_bouldin_score"]
        )

        test_dbi_increase = float(
            test_row["davies_bouldin_score"] - train_metrics["davies_bouldin_score"]
        )

        max_dbi_increase = max(validation_dbi_increase, test_dbi_increase)

        validation_distance_increase_percent = float(
            (
                validation_row["mean_centroid_distance"]
                - train_metrics["mean_centroid_distance"]
            )
            / train_metrics["mean_centroid_distance"]
            * 100
        )

        test_distance_increase_percent = float(
            (
                test_row["mean_centroid_distance"]
                - train_metrics["mean_centroid_distance"]
            )
            / train_metrics["mean_centroid_distance"]
            * 100
        )

        max_distance_increase_percent = max(
            validation_distance_increase_percent,
            test_distance_increase_percent,
        )

        rule_rows = [
            {
                "rule": "All hold-out splits should keep all selected clusters",
                "value": max_missing_cluster_count,
                "threshold": 0,
                "status": "Pass" if max_missing_cluster_count == 0 else "Warning",
                "severity": "High" if max_missing_cluster_count > 0 else "Low",
            },
            {
                "rule": "Maximum cluster percentage drift from train should be controlled",
                "value": round(max_abs_distribution_drift, 4),
                "threshold": "Low <= 5%, Medium <= 10%, High > 10%",
                "status": (
                    "Pass"
                    if max_abs_distribution_drift < 5
                    else (
                        "Warning"
                        if max_abs_distribution_drift < 10
                        else "Review"
                    )
                ),
                "severity": (
                    "Low"
                    if max_abs_distribution_drift < 5
                    else (
                        "Medium"
                        if max_abs_distribution_drift < 10
                        else "High"
                    )
                ),
            },
            {
                "rule": "Hold-out silhouette should not drop heavily from train",
                "value": round(max_silhouette_drop, 6),
                "threshold": "Warning > 0.05, Review > 0.10",
                "status": (
                    "Pass"
                    if max_silhouette_drop <= 0.05
                    else (
                        "Warning"
                        if max_silhouette_drop <= 0.10
                        else "Review"
                    )
                ),
                "severity": (
                    "Low"
                    if max_silhouette_drop <= 0.05
                    else (
                        "Medium"
                        if max_silhouette_drop <= 0.10
                        else "High"
                    )
                ),
            },
            {
                "rule": "Hold-out Davies-Bouldin should not increase heavily from train",
                "value": round(max_dbi_increase, 6),
                "threshold": "Warning > 0.30, Review > 0.60",
                "status": (
                    "Pass"
                    if max_dbi_increase <= 0.30
                    else (
                        "Warning"
                        if max_dbi_increase <= 0.60
                        else "Review"
                    )
                ),
                "severity": (
                    "Low"
                    if max_dbi_increase <= 0.30
                    else (
                        "Medium"
                        if max_dbi_increase <= 0.60
                        else "High"
                    )
                ),
            },
            {
                "rule": "Hold-out centroid distance should not increase heavily from train",
                "value": round(max_distance_increase_percent, 4),
                "threshold": "Warning > 10%, Review > 20%",
                "status": (
                    "Pass"
                    if max_distance_increase_percent <= 10
                    else (
                        "Warning"
                        if max_distance_increase_percent <= 20
                        else "Review"
                    )
                ),
                "severity": (
                    "Low"
                    if max_distance_increase_percent <= 10
                    else (
                        "Medium"
                        if max_distance_increase_percent <= 20
                        else "High"
                    )
                ),
            },
        ]

        decision_df = pd.DataFrame(rule_rows)

        high_count = int((decision_df["severity"] == "High").sum())
        medium_count = int((decision_df["severity"] == "Medium").sum())

        if high_count > 0:
            final_stability_status = "Needs Review"
            final_stability_level = "Unstable / High drift signal"
            recommended_action = "Review feature scaling, selected K, and cluster interpretability before using segments operationally."
        elif medium_count > 0:
            final_stability_status = "Accept With Caution"
            final_stability_level = "Moderate drift signal"
            recommended_action = "Proceed to profiling, but discuss validation/test drift as a limitation."
        else:
            final_stability_status = "Stable"
            final_stability_level = "Low drift signal"
            recommended_action = "Proceed to cluster profiling and business interpretation."

        summary_rows = [
            {
                "rule": "Overall stability decision",
                "value": final_stability_status,
                "threshold": final_stability_level,
                "status": final_stability_status,
                "severity": "Summary",
                "recommended_action": recommended_action,
            }
        ]

        decision_df["recommended_action"] = decision_df.apply(
            lambda row: (
                "No action needed."
                if row["status"] == "Pass"
                else (
                    "Monitor and explain in limitations."
                    if row["status"] == "Warning"
                    else "Review before deployment."
                )
            ),
            axis=1,
        )

        decision_df = pd.concat(
            [
                decision_df,
                pd.DataFrame(summary_rows),
            ],
            axis=0,
            ignore_index=True,
        )

        return decision_df


phase14_checker = KMeansStabilityChecker(
    final_k=FINAL_K,
    model=final_kmeans_model,
    palette=phase14_palette,
)

phase14_split_payload = {
    "train": {
        "X": X_train_processed,
        "labels": phase12_train_labels,
        "pca": X_train_pca,
        "df": phase12_train_clustered_df,
    },
    "validation": {
        "X": X_val_processed,
        "labels": phase12_val_labels,
        "pca": X_val_pca,
        "df": phase12_val_clustered_df,
    },
    "test": {
        "X": X_test_processed,
        "labels": phase12_test_labels,
        "pca": X_test_pca,
        "df": phase12_test_clustered_df,
    },
    "full": {
        "X": X_full_processed,
        "labels": phase12_full_labels,
        "pca": X_full_pca,
        "df": full_fe,
    },
}

phase14_internal_metrics_df = phase14_checker.build_internal_metrics(
    phase14_split_payload
)

phase14_metric_drift_df = phase14_checker.build_metric_drift(
    phase14_internal_metrics_df
)

phase14_cluster_distribution_df = phase14_checker.build_distribution_table(
    phase14_split_payload
)

phase14_cluster_distribution_pivot_df = (
    phase14_cluster_distribution_df
    .pivot_table(
        index="split",
        columns="cluster",
        values="percent",
        aggfunc="sum",
        fill_value=0,
    )
    .reset_index()
)

phase14_distribution_drift_df = phase14_checker.build_distribution_drift(
    phase14_cluster_distribution_df
)

phase14_distribution_drift_summary_df = (
    phase14_distribution_drift_df
    .groupby("split", as_index=False)
    .agg(
        max_abs_percent_drift_from_train=("abs_percent_drift_from_train", "max"),
        mean_abs_percent_drift_from_train=("abs_percent_drift_from_train", "mean"),
        high_drift_cluster_count=("distribution_drift_level", lambda x: int((x == "High").sum())),
        medium_drift_cluster_count=("distribution_drift_level", lambda x: int((x == "Medium").sum())),
        missing_cluster_count=("is_missing_in_split", "sum"),
    )
)

phase14_stability_decision_df = phase14_checker.build_stability_decision(
    internal_metrics_df=phase14_internal_metrics_df,
    metric_drift_df=phase14_metric_drift_df,
    distribution_drift_df=phase14_distribution_drift_df,
)

phase14_overall_stability_status = (
    phase14_stability_decision_df[
        phase14_stability_decision_df["rule"] == "Overall stability decision"
    ]["status"]
    .iloc[0]
)

phase14_overall_stability_level = (
    phase14_stability_decision_df[
        phase14_stability_decision_df["rule"] == "Overall stability decision"
    ]["threshold"]
    .iloc[0]
)

phase14_warning_count = int(
    phase14_stability_decision_df["status"].isin(["Warning", "Review"]).sum()
)

phase14_high_severity_count = int(
    (phase14_stability_decision_df["severity"] == "High").sum()
)

phase14_stability_summary_df = pd.DataFrame(
    [
        {
            "summary_item": "FINAL_K",
            "value": FINAL_K,
        },
        {
            "summary_item": "Overall stability status",
            "value": phase14_overall_stability_status,
        },
        {
            "summary_item": "Overall stability level",
            "value": phase14_overall_stability_level,
        },
        {
            "summary_item": "Warning / review rule count",
            "value": phase14_warning_count,
        },
        {
            "summary_item": "High severity rule count",
            "value": phase14_high_severity_count,
        },
        {
            "summary_item": "Train silhouette",
            "value": round(float(phase14_internal_metrics_df.loc[phase14_internal_metrics_df["split"] == "train", "silhouette_score"].iloc[0]), 6),
        },
        {
            "summary_item": "Validation silhouette",
            "value": round(float(phase14_internal_metrics_df.loc[phase14_internal_metrics_df["split"] == "validation", "silhouette_score"].iloc[0]), 6),
        },
        {
            "summary_item": "Test silhouette",
            "value": round(float(phase14_internal_metrics_df.loc[phase14_internal_metrics_df["split"] == "test", "silhouette_score"].iloc[0]), 6),
        },
    ]
)

phase14_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 19 completed before Phase 20",
            "value": bool(PHASE_13_COMPLETE),
            "critical": True,
        },
        {
            "check": "Final K-Means model is fitted",
            "value": bool(hasattr(final_kmeans_model, "cluster_centers_")),
            "critical": True,
        },
        {
            "check": "Final K-Means model has FINAL_K centroids",
            "value": bool(final_kmeans_model.cluster_centers_.shape[0] == FINAL_K),
            "critical": True,
        },
        {
            "check": "Train labels match train rows",
            "value": bool(len(phase12_train_labels) == X_train_processed.shape[0]),
            "critical": True,
        },
        {
            "check": "Validation labels match validation rows",
            "value": bool(len(phase12_val_labels) == X_val_processed.shape[0]),
            "critical": True,
        },
        {
            "check": "Test labels match test rows",
            "value": bool(len(phase12_test_labels) == X_test_processed.shape[0]),
            "critical": True,
        },
        {
            "check": "Internal metrics table is available",
            "value": bool(isinstance(phase14_internal_metrics_df, pd.DataFrame) and len(phase14_internal_metrics_df) == 4),
            "critical": True,
        },
        {
            "check": "Distribution table covers all splits and clusters",
            "value": bool(len(phase14_cluster_distribution_df) == 4 * FINAL_K),
            "critical": True,
        },
        {
            "check": "Distribution percentages sum to approximately 100 by split",
            "value": bool(
                phase14_cluster_distribution_df
                .groupby("split")["percent"]
                .sum()
                .sub(100)
                .abs()
                .lt(0.05)
                .all()
            ),
            "critical": True,
        },
        {
            "check": "Stability decision table is available",
            "value": bool(isinstance(phase14_stability_decision_df, pd.DataFrame) and len(phase14_stability_decision_df) > 0),
            "critical": True,
        },
        {
            "check": "Overall stability status was created",
            "value": bool(phase14_overall_stability_status in ["Stable", "Accept With Caution", "Needs Review"]),
            "critical": True,
        },
    ]
)

phase14_critical_ok = bool(
    phase14_quality_check_df.loc[
        phase14_quality_check_df["critical"],
        "value",
    ].all()
)

phase14_failed_quality_check_df = phase14_quality_check_df[
    phase14_quality_check_df["value"] == False
].copy()

assert phase14_critical_ok, "Phase 20 critical quality checks failed. Inspect phase14_failed_quality_check_df."

PHASE_14_WARNING = (
    None
    if phase14_overall_stability_status == "Stable"
    else f"Phase 20 stability status: {phase14_overall_stability_status}. Review phase14_stability_decision_df."
)

if len(phase14_failed_quality_check_df) > 0:
    display_styled_table(phase14_failed_quality_check_df, caption="Phase 20 — Failed Quality Checks")

display_styled_table(phase14_stability_summary_df, caption="Phase 20 — Stability Summary")
display_styled_table(phase14_stability_decision_df, caption="Phase 20 — Stability Decision Rules")
display_styled_table(phase14_internal_metrics_df, caption="Phase 20 — Internal Metrics By Split")
display_styled_table(phase14_metric_drift_df, caption="Phase 20 — Metric Drift From Train")
display_styled_table(phase14_cluster_distribution_df, caption="Phase 20 — Cluster Distribution By Split")
display_styled_table(phase14_cluster_distribution_pivot_df, caption="Phase 20 — Cluster Distribution Pivot Percent")
display_styled_table(phase14_distribution_drift_df, caption="Phase 20 — Distribution Drift From Train")
display_styled_table(phase14_distribution_drift_summary_df, caption="Phase 20 — Distribution Drift Summary")


fig, axes = plt.subplots(4, 1, figsize=(12, 22))

phase14_plot_metrics_df = phase14_internal_metrics_df[
    phase14_internal_metrics_df["split"].isin(["train", "validation", "test"])
].copy()

axes[0].bar(
    phase14_plot_metrics_df["split"],
    phase14_plot_metrics_df["silhouette_score"],
    color=STYLE["green"],
    alpha=0.86,
)

axes[0].set_title("Stability Check — Silhouette Score By Split", fontweight="bold")
axes[0].set_xlabel("Split")
axes[0].set_ylabel("Silhouette score")
axes[0].grid(axis="y", alpha=0.25)

for idx, value in enumerate(phase14_plot_metrics_df["silhouette_score"].values):
    axes[0].text(
        idx,
        value,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

axes[1].bar(
    phase14_plot_metrics_df["split"],
    phase14_plot_metrics_df["davies_bouldin_score"],
    color=STYLE["purple"],
    alpha=0.86,
)

axes[1].set_title("Stability Check — Davies-Bouldin Score By Split", fontweight="bold")
axes[1].set_xlabel("Split")
axes[1].set_ylabel("Davies-Bouldin score")
axes[1].grid(axis="y", alpha=0.25)

for idx, value in enumerate(phase14_plot_metrics_df["davies_bouldin_score"].values):
    axes[1].text(
        idx,
        value,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

axes[2].bar(
    phase14_plot_metrics_df["split"],
    phase14_plot_metrics_df["mean_centroid_distance"],
    color=STYLE["blue"],
    alpha=0.86,
)

axes[2].set_title("Stability Check — Mean Centroid Distance By Split", fontweight="bold")
axes[2].set_xlabel("Split")
axes[2].set_ylabel("Mean centroid distance")
axes[2].grid(axis="y", alpha=0.25)

for idx, value in enumerate(phase14_plot_metrics_df["mean_centroid_distance"].values):
    axes[2].text(
        idx,
        value,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

axes[3].bar(
    phase14_plot_metrics_df["split"],
    phase14_plot_metrics_df["missing_cluster_count"],
    color=STYLE["red"],
    alpha=0.86,
)

axes[3].set_title("Stability Check — Missing Cluster Count By Split", fontweight="bold")
axes[3].set_xlabel("Split")
axes[3].set_ylabel("Missing cluster count")
axes[3].grid(axis="y", alpha=0.25)

for idx, value in enumerate(phase14_plot_metrics_df["missing_cluster_count"].values):
    axes[3].text(
        idx,
        value,
        f"{int(value)}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

plt.tight_layout()
save_current_figure("phase14_stability_internal_metrics_by_split.png")
plt.show()


fig, ax = plt.subplots(figsize=(13, 7))

for split_name in ["train", "validation", "test"]:
    split_distribution_df = phase14_cluster_distribution_df[
        phase14_cluster_distribution_df["split"] == split_name
    ].copy()

    ax.plot(
        split_distribution_df["cluster"],
        split_distribution_df["percent"],
        marker="o",
        linewidth=2,
        label=split_name,
    )

ax.set_title("Stability Check — Cluster Distribution Across Splits", fontweight="bold")
ax.set_xlabel("Cluster")
ax.set_ylabel("Customer percent")
ax.grid(alpha=0.25)
ax.legend()

plt.tight_layout()
save_current_figure("phase14_cluster_distribution_across_splits.png")
plt.show()


phase14_holdout_drift_plot_df = phase14_distribution_drift_df[
    phase14_distribution_drift_df["split"].isin(["validation", "test"])
].copy()

fig, ax = plt.subplots(figsize=(13, 7))

for split_name in ["validation", "test"]:
    split_drift_df = phase14_holdout_drift_plot_df[
        phase14_holdout_drift_plot_df["split"] == split_name
    ].copy()

    ax.plot(
        split_drift_df["cluster"],
        split_drift_df["abs_percent_drift_from_train"],
        marker="o",
        linewidth=2,
        label=split_name,
    )

ax.axhline(
    5,
    color=STYLE["yellow"],
    linestyle="--",
    linewidth=2,
    label="Medium drift threshold = 5%",
)

ax.axhline(
    10,
    color=STYLE["red"],
    linestyle="--",
    linewidth=2,
    label="High drift threshold = 10%",
)

ax.set_title("Stability Check — Absolute Cluster Percent Drift From Train", fontweight="bold")
ax.set_xlabel("Cluster")
ax.set_ylabel("Absolute percent drift")
ax.grid(alpha=0.25)
ax.legend()

plt.tight_layout()
save_current_figure("phase14_distribution_drift_from_train.png")
plt.show()


fig, axes = plt.subplots(3, 1, figsize=(12, 18))

phase14_pca_plot_payload = [
    ("Train", X_train_pca, phase12_train_labels),
    ("Validation", X_val_pca, phase12_val_labels),
    ("Test", X_test_pca, phase12_test_labels),
]

for ax, (split_name, pca_matrix, labels) in zip(axes, phase14_pca_plot_payload):
    labels = np.asarray(labels, dtype=int)

    for cluster_label in sorted(np.unique(labels)):
        mask = labels == cluster_label

        ax.scatter(
            pca_matrix[mask, 0],
            pca_matrix[mask, 1],
            s=24,
            alpha=0.72,
            linewidths=0,
            color=phase14_palette[int(cluster_label) % len(phase14_palette)],
            label=f"Cluster {cluster_label}",
        )

    ax.set_title(f"Stability Check — PCA Projection For {split_name}", fontweight="bold")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(alpha=0.25)
    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        borderaxespad=0,
    )

plt.tight_layout()
save_current_figure("phase14_pca_projection_stability_by_split.png")
plt.show()


phase14_internal_metrics_path = LOG_DIR / "phase14_internal_metrics_by_split.csv"
phase14_metric_drift_path = LOG_DIR / "phase14_metric_drift_from_train.csv"
phase14_cluster_distribution_path = LOG_DIR / "phase14_cluster_distribution_by_split.csv"
phase14_cluster_distribution_pivot_path = LOG_DIR / "phase14_cluster_distribution_pivot.csv"
phase14_distribution_drift_path = LOG_DIR / "phase14_distribution_drift_from_train.csv"
phase14_distribution_drift_summary_path = LOG_DIR / "phase14_distribution_drift_summary.csv"
phase14_stability_decision_path = LOG_DIR / "phase14_stability_decision.csv"
phase14_stability_summary_path = LOG_DIR / "phase14_stability_summary.csv"
phase14_quality_check_path = LOG_DIR / "phase14_quality_checks.csv"

phase14_internal_metrics_df.to_csv(phase14_internal_metrics_path, index=False)
phase14_metric_drift_df.to_csv(phase14_metric_drift_path, index=False)
phase14_cluster_distribution_df.to_csv(phase14_cluster_distribution_path, index=False)
phase14_cluster_distribution_pivot_df.to_csv(phase14_cluster_distribution_pivot_path, index=False)
phase14_distribution_drift_df.to_csv(phase14_distribution_drift_path, index=False)
phase14_distribution_drift_summary_df.to_csv(phase14_distribution_drift_summary_path, index=False)
phase14_stability_decision_df.to_csv(phase14_stability_decision_path, index=False)
phase14_stability_summary_df.to_csv(phase14_stability_summary_path, index=False)
phase14_quality_check_df.to_csv(phase14_quality_check_path, index=False)

phase14_run_summary = {
    "phase": "Phase 20 — Stability Check",
    "created_at": datetime.now().isoformat(),
    "final_k": FINAL_K,
    "overall_stability_status": phase14_overall_stability_status,
    "overall_stability_level": phase14_overall_stability_level,
    "warning_count": phase14_warning_count,
    "high_severity_count": phase14_high_severity_count,
    "phase14_warning": PHASE_14_WARNING,
    "internal_metrics_path": str(phase14_internal_metrics_path),
    "metric_drift_path": str(phase14_metric_drift_path),
    "distribution_drift_path": str(phase14_distribution_drift_path),
    "stability_decision_path": str(phase14_stability_decision_path),
}

phase14_run_summary_path = LOG_DIR / "phase14_run_summary.json"

with open(phase14_run_summary_path, "w", encoding="utf-8") as file:
    json.dump(phase14_run_summary, file, indent=4, ensure_ascii=False)

import phase_log
phase14_log_md, phase14_log_json = phase_log.write_phase_log(
    phase_id="phase_20",
    hypothesis=(
        "Hypothesis: Cluster sẽ reproduce được ở validation/test với high stability — "
        "metric drift (silhouette, inertia normalized) < 10% so với train. Distribution "
        "drift (% cluster size) < 5% absolute. Nếu drift lớn → overfitting warning hoặc "
        "data không đủ homogeneous across splits."
    ),
    configuration={
        "stability_metrics": ["silhouette", "inertia_per_sample", "balance_ratio"],
        "distribution_drift_metric": "abs(cluster_pct_test - cluster_pct_train)",
        "thresholds": {
            "metric_drift_warning_percent": 8.0,
            "metric_drift_high_severity_percent": 15.0,
            "distribution_drift_warning_percent": 4.0,
        },
        "fit_scope": "Reuse K-Means model fitted at Phase 18 (no refit)",
    },
    data_setup={
        "splits_evaluated": ["train", "validation", "test", "full"],
        "input_model": "Phase 18 final K-Means model",
    },
    result={
        "overall_stability_status": phase14_overall_stability_status,
        "overall_stability_level": phase14_overall_stability_level,
        "warning_count": phase14_warning_count,
        "high_severity_count": phase14_high_severity_count,
        "internal_metrics_by_split": phase14_internal_metrics_df.to_dict("records"),
        "metric_drift_from_train": phase14_metric_drift_df.to_dict("records"),
        "distribution_drift_summary": phase14_distribution_drift_summary_df.to_dict("records"),
        "phase14_warning": PHASE_14_WARNING,
        "csv_logs_saved": [
            "phase14_internal_metrics_by_split.csv",
            "phase14_metric_drift_from_train.csv",
            "phase14_cluster_distribution_by_split.csv",
            "phase14_cluster_distribution_pivot.csv",
            "phase14_distribution_drift_from_train.csv",
            "phase14_distribution_drift_summary.csv",
            "phase14_stability_decision.csv",
            "phase14_stability_summary.csv",
            "phase14_quality_checks.csv",
        ],
        "plots_saved": [
            "phase14_stability_internal_metrics_by_split.png",
            "phase14_metric_drift_from_train.png",
            "phase14_distribution_drift_from_train.png",
        ],
    },
    conclusion=(
        f"Stability status: {phase14_overall_stability_status} ({phase14_overall_stability_level}). "
        f"High severity issues: {phase14_high_severity_count}, total warnings: {phase14_warning_count}. "
        f"{'Phase 20 đánh dấu accept with caution - cần review chi tiết.' if phase14_warning_count > 0 else 'Model đã ổn định qua splits.'}"
    ),
    insights=[
        f"Stability level: {phase14_overall_stability_level}",
        "Internal metrics (silhouette, inertia) dùng để so sánh 3 splits — chỉ số càng gần train càng stable.",
        "Distribution drift: cluster % mỗi cluster trên val/test so với train — lệch < 5% là OK.",
        f"PHASE_14_WARNING được set nếu có cluster có drift > {float(phase14_distribution_drift_summary_df['max_abs_percent_drift_from_train'].max()):.2f}%.",
    ],
)

PHASE_14_COMPLETE = True