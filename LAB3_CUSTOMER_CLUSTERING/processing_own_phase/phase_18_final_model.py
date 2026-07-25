required_phase20_objects = [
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
    "processed_feature_names",
    "CLUSTERING_FEATURES",
    "RANDOM_SEED",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
    "ARTIFACT_DIR",
    "LOG_DIR",
]

missing_phase20_objects = [
    name for name in required_phase20_objects
    if name not in globals()
]

assert len(missing_phase20_objects) == 0, (
    "Phase 18 requires Phase 17 K-evolution outputs and all processed matrices. "
    f"Missing objects: {missing_phase20_objects}. "
    "Run Phase 1 to Phase 17 first using exec(..., globals()) or use %run -i."
)

phase20_has_phase19_complete = bool(
    globals().get("PHASE_19_COMPLETE", False)
    or globals().get("PHASE_11_COMPLETE", False)
)

assert phase20_has_phase19_complete, (
    "Phase 18 requires Phase 17 to be complete. "
    "Expected PHASE_19_COMPLETE=True or legacy PHASE_11_COMPLETE=True."
)

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from IPython.display import Markdown, display
from datetime import datetime
import importlib
import joblib

try:
    phase_log
    phase20_logging_available = True
except NameError:
    try:
        import phase_log
        phase20_logging_available = True
    except Exception:
        phase_log = None
        phase20_logging_available = False


phase20_start = time.time()

phase20_palette = globals().get(
    "CLUSTER_PALETTE",
    [
        "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B",
        "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF", "#4E79A7", "#F28E2B",
    ],
)

FINAL_K = int(FINAL_K)

assert isinstance(X_train_processed, np.ndarray), "X_train_processed must be a numpy array."
assert isinstance(X_val_processed, np.ndarray), "X_val_processed must be a numpy array."
assert isinstance(X_test_processed, np.ndarray), "X_test_processed must be a numpy array."
assert isinstance(X_full_processed, np.ndarray), "X_full_processed must be a numpy array."
assert X_train_processed.shape[0] > FINAL_K, "Train rows must be greater than FINAL_K."
assert X_train_processed.shape[1] == len(processed_feature_names), (
    "X_train_processed columns must match processed_feature_names."
)


def phase20_style(key, default):
    return STYLE[key] if isinstance(STYLE, dict) and key in STYLE else default


print("=" * 70)
print("PHASE 18 — Final K-Means Model")
print("=" * 70)
print(f"FINAL_K: {FINAL_K}")
print(f"Train matrix shape: {X_train_processed.shape}")
print(f"Processed feature count: {len(processed_feature_names)}")
print()


class FinalKMeansModelBuilder:
    """
    Build, validate, predict, and package the final K-Means model.

    Fit scope:
    - Fit only on training processed matrix.

    Validation scope:
    - Phase 18 evaluates model quality on validation only.

    Prediction scope:
    - Predict cluster labels for train / validation / test / full for downstream phases.
    - Test-only final evaluation is deferred to Phase 23.
    """

    def __init__(
        self,
        final_k,
        random_seed,
        processed_feature_names,
        clustering_features,
    ):
        self.final_k = int(final_k)
        self.random_seed = int(random_seed)
        self.processed_feature_names = list(processed_feature_names)
        self.clustering_features = list(clustering_features)

        self.model = None

        self.train_labels = None
        self.val_labels = None
        self.test_labels = None
        self.full_labels = None

        self.train_distances = None
        self.val_distances = None
        self.test_distances = None
        self.full_distances = None

        self.train_assigned_distance = None
        self.val_assigned_distance = None
        self.test_assigned_distance = None
        self.full_assigned_distance = None

        self.fitted = False

    def fit(self, X_train):
        assert isinstance(X_train, np.ndarray), "X_train must be a numpy array."
        assert X_train.shape[0] > self.final_k, "Train rows must be greater than FINAL_K."
        assert X_train.shape[1] == len(self.processed_feature_names), (
            "X_train columns must match processed_feature_names."
        )

        self.model = KMeans(
            n_clusters=self.final_k,
            init="k-means++",
            n_init=50,
            max_iter=500,
            random_state=self.random_seed,
            algorithm="lloyd",
        )

        self.train_labels = self.model.fit_predict(X_train)
        self.train_distances = self.model.transform(X_train)
        self.train_assigned_distance = self._extract_assigned_distance(
            self.train_distances,
            self.train_labels,
        )

        self.fitted = True
        return self

    def predict(self, X):
        assert self.fitted, "FinalKMeansModelBuilder must be fitted before predict."
        assert isinstance(X, np.ndarray), "X must be a numpy array."
        assert X.shape[1] == len(self.processed_feature_names), (
            "X columns must match processed_feature_names."
        )

        labels = self.model.predict(X)
        distances = self.model.transform(X)
        assigned_distance = self._extract_assigned_distance(distances, labels)

        return labels, distances, assigned_distance

    def predict_all(self, X_val, X_test, X_full):
        self.val_labels, self.val_distances, self.val_assigned_distance = self.predict(X_val)
        self.test_labels, self.test_distances, self.test_assigned_distance = self.predict(X_test)
        self.full_labels, self.full_distances, self.full_assigned_distance = self.predict(X_full)

        return self

    def _extract_assigned_distance(self, distances, labels):
        labels = np.asarray(labels, dtype=int)

        return distances[
            np.arange(len(labels)),
            labels,
        ]

    def build_clustered_dataframe(self, df, labels, assigned_distance, split_name):
        output_df = df.copy()

        output_df["Split"] = split_name
        output_df["Cluster"] = labels.astype(int)
        output_df["Cluster_Label"] = output_df["Cluster"].map(
            lambda x: f"Cluster {int(x)}"
        )
        output_df["Centroid_Distance"] = assigned_distance.astype(float)

        return output_df

    def compute_metrics(self, X, labels, split_name):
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
        assigned_distance = self._extract_assigned_distance(distances, labels)

        return {
            "split": split_name,
            "rows": int(X.shape[0]),
            "processed_features": int(X.shape[1]),
            "observed_clusters": int(len(unique_labels)),
            "silhouette_score": silhouette,
            "davies_bouldin_score": davies_bouldin,
            "calinski_harabasz_score": calinski_harabasz,
            "mean_centroid_distance": float(np.mean(assigned_distance)),
            "median_centroid_distance": float(np.median(assigned_distance)),
            "std_centroid_distance": float(np.std(assigned_distance)),
            "min_centroid_distance": float(np.min(assigned_distance)),
            "max_centroid_distance": float(np.max(assigned_distance)),
        }

    def build_distribution_table(self, clustered_df):
        distribution_df = (
            clustered_df
            .groupby(["Split", "Cluster"], as_index=False)
            .agg(
                customers=("Cluster", "size"),
                mean_centroid_distance=("Centroid_Distance", "mean"),
                median_centroid_distance=("Centroid_Distance", "median"),
            )
        )

        split_sizes = (
            clustered_df
            .groupby("Split")
            .size()
            .to_dict()
        )

        distribution_df["percent"] = distribution_df.apply(
            lambda row: round(float(row["customers"] / split_sizes[row["Split"]] * 100), 4),
            axis=1,
        )

        distribution_df["Cluster_Label"] = distribution_df["Cluster"].map(
            lambda x: f"Cluster {int(x)}"
        )

        return distribution_df.sort_values(["Split", "Cluster"]).reset_index(drop=True)

    def build_centroid_table(self):
        assert self.fitted, "Model must be fitted before building centroid table."

        centroid_df = pd.DataFrame(
            self.model.cluster_centers_,
            columns=self.processed_feature_names,
        )

        centroid_df.insert(
            0,
            "Cluster",
            np.arange(self.final_k),
        )

        centroid_df.insert(
            1,
            "Cluster_Label",
            centroid_df["Cluster"].map(lambda x: f"Cluster {int(x)}"),
        )

        return centroid_df

    def build_model_summary(self):
        assert self.fitted, "Model must be fitted before building model summary."

        return pd.DataFrame(
            [
                {
                    "item": "Final model",
                    "value": "KMeans",
                },
                {
                    "item": "FINAL_K",
                    "value": int(self.final_k),
                },
                {
                    "item": "n_init",
                    "value": 50,
                },
                {
                    "item": "max_iter",
                    "value": 500,
                },
                {
                    "item": "algorithm",
                    "value": "lloyd",
                },
                {
                    "item": "random_state",
                    "value": int(self.random_seed),
                },
                {
                    "item": "actual_iterations",
                    "value": int(self.model.n_iter_),
                },
                {
                    "item": "train_inertia",
                    "value": round(float(self.model.inertia_), 6),
                },
                {
                    "item": "processed_feature_count",
                    "value": len(self.processed_feature_names),
                },
                {
                    "item": "raw_clustering_feature_count",
                    "value": len(self.clustering_features),
                },
                {
                    "item": "fit_scope",
                    "value": "Train only",
                },
                {
                    "item": "prediction_scope",
                    "value": "Train / Validation / Test / Full",
                },
            ]
        )

phase20_model_builder = FinalKMeansModelBuilder(
    final_k=FINAL_K,
    random_seed=RANDOM_SEED,
    processed_feature_names=processed_feature_names,
    clustering_features=CLUSTERING_FEATURES,
)

phase20_model_builder.fit(X_train_processed)

phase20_model_builder.predict_all(
    X_val=X_val_processed,
    X_test=X_test_processed,
    X_full=X_full_processed,
)

final_kmeans_model = phase20_model_builder.model
customer_clustering_final_kmeans_model = final_kmeans_model

phase20_train_labels = phase20_model_builder.train_labels
phase20_val_labels = phase20_model_builder.val_labels
phase20_test_labels = phase20_model_builder.test_labels
phase20_full_labels = phase20_model_builder.full_labels

phase20_train_clustered_df = phase20_model_builder.build_clustered_dataframe(
    train_fe,
    phase20_train_labels,
    phase20_model_builder.train_assigned_distance,
    "train",
)

phase20_val_clustered_df = phase20_model_builder.build_clustered_dataframe(
    val_fe,
    phase20_val_labels,
    phase20_model_builder.val_assigned_distance,
    "validation",
)

phase20_test_clustered_df = phase20_model_builder.build_clustered_dataframe(
    test_fe,
    phase20_test_labels,
    phase20_model_builder.test_assigned_distance,
    "test",
)

phase20_full_clustered_df = phase20_model_builder.build_clustered_dataframe(
    full_fe,
    phase20_full_labels,
    phase20_model_builder.full_assigned_distance,
    "full",
)

phase20_clustered_results_df = pd.concat(
    [
        phase20_train_clustered_df,
        phase20_val_clustered_df,
        phase20_test_clustered_df,
    ],
    axis=0,
    ignore_index=True,
)

phase20_validation_metrics_df = pd.DataFrame(
    [
        phase20_model_builder.compute_metrics(
            X_val_processed,
            phase20_val_labels,
            "validation",
        )
    ]
)

phase20_split_metrics_df = phase20_validation_metrics_df.copy()
phase20_prediction_metrics_df = phase20_validation_metrics_df.copy()

phase20_cluster_distribution_df = phase20_model_builder.build_distribution_table(
    phase20_clustered_results_df
)

phase20_full_cluster_distribution_df = phase20_model_builder.build_distribution_table(
    phase20_full_clustered_df
)

phase20_validation_cluster_distribution_df = (
    phase20_cluster_distribution_df[
        phase20_cluster_distribution_df["Split"] == "validation"
    ]
    .copy()
    .reset_index(drop=True)
)

phase20_centroid_df = phase20_model_builder.build_centroid_table()
phase20_model_summary_df = phase20_model_builder.build_model_summary()

phase20_geometry_rating_df = pd.DataFrame()

try:
    phase20_rating_module = importlib.import_module("internal_geometry_metrics")

    phase20_geometry_rows = []

    for split_name in ["validation"]:
        split_row_df = phase20_validation_metrics_df[
            phase20_validation_metrics_df["split"] == split_name
        ]

        if len(split_row_df) == 0:
            continue

        split_row = split_row_df.iloc[0]

        silhouette_value = float(split_row["silhouette_score"])
        dbi_value = float(split_row["davies_bouldin_score"])
        ch_value = float(split_row["calinski_harabasz_score"])
        n_samples = int(split_row["rows"])

        phase20_geometry_rows.append(
            {
                "split": split_name,
                "n_samples": n_samples,
                "silhouette_score": round(silhouette_value, 6),
                "silhouette_rating": phase20_rating_module.rate_silhouette(silhouette_value),
                "davies_bouldin_score": round(dbi_value, 6),
                "davies_bouldin_rating": phase20_rating_module.rate_davies_bouldin(dbi_value),
                "calinski_harabasz_score": round(ch_value, 6),
                "calinski_harabasz_rating": phase20_rating_module.rate_calinski_harabasz(
                    ch_value,
                    n_samples,
                    int(FINAL_K),
                ),
            }
        )

    phase20_geometry_rating_df = pd.DataFrame(phase20_geometry_rows)

    display_styled_table(
        phase20_geometry_rating_df,
        caption=f"Phase 18 — Validation 5-tier Internal Metric Rating (FINAL_K={int(FINAL_K)})",
    )

    phase20_geometry_rating_path = LOG_DIR / "phase20_geometry_rating.csv"
    phase20_geometry_rating_df.to_csv(phase20_geometry_rating_path, index=False)

    print(f"Saved Phase 18 internal metric rating: {phase20_geometry_rating_path}")

except Exception as exc:
    print(f"[Phase 18] NOTE: internal_geometry_metrics module not found or failed — skip rating. Reason: {exc}")
    phase20_geometry_rating_path = None


phase20_prediction_shape_df = pd.DataFrame(
    {
        "split": ["train", "validation", "test", "full"],
        "input_rows": [
            X_train_processed.shape[0],
            X_val_processed.shape[0],
            X_test_processed.shape[0],
            X_full_processed.shape[0],
        ],
        "label_rows": [
            len(phase20_train_labels),
            len(phase20_val_labels),
            len(phase20_test_labels),
            len(phase20_full_labels),
        ],
        "processed_features": [
            X_train_processed.shape[1],
            X_val_processed.shape[1],
            X_test_processed.shape[1],
            X_full_processed.shape[1],
        ],
        "observed_clusters": [
            len(np.unique(phase20_train_labels)),
            len(np.unique(phase20_val_labels)),
            len(np.unique(phase20_test_labels)),
            len(np.unique(phase20_full_labels)),
        ],
    }
)

phase20_selected_columns = [
    col for col in [
        "ID",
        "Split",
        "Cluster",
        "Cluster_Label",
        "Centroid_Distance",
        "Age",
        "Income",
        "Recency",
        "Customer_Tenure_Days",
        "Children",
        "Family_Size",
        "Is_Parent",
        "TotalSpent",
        "TotalPurchases",
        "AvgSpendPerPurchase",
        "WebPurchaseRatio",
        "NumWebVisitsMonth",
        "TotalAcceptedCmp",
        "Education_Group",
        "Marital_Group",
        "Response",
    ]
    if col in phase20_clustered_results_df.columns
]

phase20_clustered_preview_df = phase20_clustered_results_df[
    phase20_selected_columns
].head(15).copy()

phase20_train_cluster_distribution_df = (
    phase20_cluster_distribution_df[
        phase20_cluster_distribution_df["Split"] == "train"
    ]
    .copy()
    .reset_index(drop=True)
)

phase20_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 17 completed before Phase 18",
            "value": bool(phase20_has_phase19_complete),
            "critical": True,
        },
        {
            "check": "FINAL_K is valid",
            "value": bool(isinstance(FINAL_K, int) and FINAL_K >= 2),
            "critical": True,
        },
        {
            "check": "Final K-Means model fitted",
            "value": bool(hasattr(final_kmeans_model, "cluster_centers_")),
            "critical": True,
        },
        {
            "check": "Final model has FINAL_K centroids",
            "value": bool(final_kmeans_model.cluster_centers_.shape[0] == FINAL_K),
            "critical": True,
        },
        {
            "check": "Train labels match train rows",
            "value": bool(len(phase20_train_labels) == len(train_fe)),
            "critical": True,
        },
        {
            "check": "Validation labels match validation rows",
            "value": bool(len(phase20_val_labels) == len(val_fe)),
            "critical": True,
        },
        {
            "check": "Test labels match test rows",
            "value": bool(len(phase20_test_labels) == len(test_fe)),
            "critical": True,
        },
        {
            "check": "Full labels match full rows",
            "value": bool(len(phase20_full_labels) == len(full_fe)),
            "critical": True,
        },
        {
            "check": "Phase 18 metric table is validation-only",
            "value": bool(phase20_split_metrics_df["split"].astype(str).tolist() == ["validation"]),
            "critical": True,
        },
        {
            "check": "Clustered result rows cover train validation test",
            "value": bool(
                len(phase20_clustered_results_df)
                == len(train_fe) + len(val_fe) + len(test_fe)
            ),
            "critical": True,
        },
        {
            "check": "Train split contains FINAL_K observed clusters",
            "value": bool(len(np.unique(phase20_train_labels)) == FINAL_K),
            "critical": True,
        },
        {
            "check": "No missing cluster labels",
            "value": bool(
                phase20_clustered_results_df["Cluster"].isna().sum() == 0
            ),
            "critical": True,
        },
        {
            "check": "No missing centroid distances",
            "value": bool(
                phase20_clustered_results_df["Centroid_Distance"].isna().sum() == 0
            ),
            "critical": True,
        },
        {
            "check": "Centroid table matches processed feature count",
            "value": bool(
                phase20_centroid_df.shape[1] == len(processed_feature_names) + 2
            ),
            "critical": True,
        },
    ]
)

phase20_critical_ok = bool(
    phase20_quality_check_df.loc[
        phase20_quality_check_df["critical"],
        "value",
    ].all()
)

phase20_failed_quality_check_df = phase20_quality_check_df[
    phase20_quality_check_df["value"] == False
].copy()

phase20_scope_note_df = pd.DataFrame(
    [
        {
            "data_role": "train",
            "phase20_usage": "Fit input only",
            "evaluation_status": "Not evaluated in Phase 18",
            "next_usage": "Baseline/reference for later stability and profiling phases.",
        },
        {
            "data_role": "validation",
            "phase20_usage": "Validation holdout",
            "evaluation_status": "Evaluated in Phase 18",
            "next_usage": "Validate the final K-Means model after fitting on train.",
        },
        {
            "data_role": "test",
            "phase20_usage": "Prediction prepared only",
            "evaluation_status": "Deferred",
            "next_usage": "Evaluated separately in Phase 23 on the augmented test set.",
        },
        {
            "data_role": "full",
            "phase20_usage": "Prediction/reporting support",
            "evaluation_status": "Not evaluated in Phase 18",
            "next_usage": "Supports profiling, export, and reporting tables.",
        },
    ]
)

assert phase20_critical_ok, (
    "Phase 18 critical quality checks failed. "
    "Inspect phase20_failed_quality_check_df."
)

if len(phase20_failed_quality_check_df) > 0:
    display_styled_table(
        phase20_failed_quality_check_df,
        caption="Phase 18 — Failed Quality Checks",
    )


display_styled_table(
    phase20_model_summary_df,
    caption="Phase 18 — Final K-Means Model Summary",
)

display_styled_table(
    phase20_split_metrics_df,
    caption="Phase 18 — Validation Metrics Only",
)

display_styled_table(
    phase20_validation_cluster_distribution_df,
    caption="Phase 18 — Validation Cluster Distribution",
)

display_styled_table(
    phase20_full_cluster_distribution_df,
    caption="Phase 18 — Full Data Cluster Distribution",
)

display_styled_table(
    phase20_centroid_df,
    caption="Phase 18 — Final K-Means Centroids",
)

display_styled_table(
    phase20_clustered_preview_df,
    caption="Phase 18 — Clustered Customer Preview",
)

fig, axes = plt.subplots(2, 1, figsize=(12, 12))

axes[0].bar(
    phase20_validation_cluster_distribution_df["Cluster"].astype(str),
    phase20_validation_cluster_distribution_df["percent"],
    color=[
        phase20_palette[int(cluster) % len(phase20_palette)]
        for cluster in phase20_validation_cluster_distribution_df["Cluster"]
    ],
    alpha=0.86,
)

axes[0].set_title(
    f"Validation Cluster Distribution — FINAL_K = {FINAL_K}",
    fontweight="bold",
)
axes[0].set_xlabel("Cluster")
axes[0].set_ylabel("Customer percent")
axes[0].grid(axis="y", alpha=0.25)

for idx, value in enumerate(phase20_validation_cluster_distribution_df["percent"].values):
    axes[0].text(
        idx,
        value,
        f"{value:.2f}%",
        ha="center",
        va="bottom",
        fontsize=10,
    )

phase20_validation_metric_values_df = pd.DataFrame(
    [
        {
            "metric": "Silhouette",
            "value": phase20_validation_metrics_df["silhouette_score"].iloc[0],
            "direction": "higher better",
        },
        {
            "metric": "Davies-Bouldin",
            "value": phase20_validation_metrics_df["davies_bouldin_score"].iloc[0],
            "direction": "lower better",
        },
        {
            "metric": "Calinski-Harabasz / n",
            "value": (
                phase20_validation_metrics_df["calinski_harabasz_score"].iloc[0]
                / phase20_validation_metrics_df["rows"].iloc[0]
            ),
            "direction": "higher better",
        },
    ]
)

axes[1].bar(
    phase20_validation_metric_values_df["metric"],
    phase20_validation_metric_values_df["value"],
    color=[
        phase20_style("green", "#1B9E77"),
        phase20_style("purple", "#6A3D9A"),
        phase20_style("yellow", "#F2C94C"),
    ],
    alpha=0.86,
)

axes[1].set_title("Validation Internal Metrics", fontweight="bold")
axes[1].set_xlabel("Metric")
axes[1].set_ylabel("Value")
axes[1].grid(axis="y", alpha=0.25)

for idx, value in enumerate(phase20_validation_metric_values_df["value"].values):
    axes[1].text(
        idx,
        value,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

plt.tight_layout()
save_current_figure("phase20_validation_kmeans_distribution_and_metrics.png")
plt.show()

fig, ax = plt.subplots(figsize=(12, 7))

for cluster_label in sorted(np.unique(phase20_val_labels)):
    mask = phase20_val_labels == cluster_label

    ax.scatter(
        X_val_pca[mask, 0],
        X_val_pca[mask, 1],
        s=34,
        alpha=0.76,
        linewidths=0,
        color=phase20_palette[int(cluster_label) % len(phase20_palette)],
        label=f"Cluster {cluster_label}",
    )

ax.set_title(
    "Final K-Means PCA Projection — Validation Only",
    fontweight="bold",
)
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.grid(alpha=0.25)
ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    borderaxespad=0,
)

plt.tight_layout()
save_current_figure("phase20_validation_kmeans_pca_projection.png")
plt.show()

phase20_artifact_path = ARTIFACT_DIR / "phase20_final_kmeans_model.joblib"
phase20_train_clustered_path = LOG_DIR / "phase20_train_clustered.csv"
phase20_val_clustered_path = LOG_DIR / "phase20_validation_clustered.csv"
phase20_test_clustered_path = LOG_DIR / "phase20_test_clustered.csv"
phase20_clustered_results_path = LOG_DIR / "phase20_clustered_results.csv"
phase20_split_metrics_path = LOG_DIR / "phase20_validation_metrics.csv"
phase20_prediction_metrics_path = LOG_DIR / "phase20_validation_metrics_only.csv"
phase20_cluster_distribution_path = LOG_DIR / "phase20_cluster_distribution.csv"
phase20_validation_cluster_distribution_path = LOG_DIR / "phase20_validation_cluster_distribution.csv"
phase20_centroid_path = LOG_DIR / "phase20_final_kmeans_centroids.csv"
phase20_model_summary_path = LOG_DIR / "phase20_model_summary.csv"

phase20_artifact = {
    "phase": "Phase 18 — Final K-Means Model",
    "created_at": datetime.now().isoformat(),
    "final_k": FINAL_K,
    "random_seed": RANDOM_SEED,
    "model": final_kmeans_model,
    "processed_feature_names": processed_feature_names,
    "clustering_features": CLUSTERING_FEATURES,
    "train_labels": phase20_train_labels,
    "validation_labels": phase20_val_labels,
    "test_labels": phase20_test_labels,
    "full_labels": phase20_full_labels,
    "validation_metrics": phase20_validation_metrics_df,
    "validation_metrics_only": phase20_prediction_metrics_df,
    "cluster_distribution": phase20_cluster_distribution_df,
    "validation_cluster_distribution": phase20_validation_cluster_distribution_df,
    "model_summary": phase20_model_summary_df,
}

joblib.dump(phase20_artifact, phase20_artifact_path)

phase20_train_clustered_df.to_csv(phase20_train_clustered_path, index=False)
phase20_val_clustered_df.to_csv(phase20_val_clustered_path, index=False)
phase20_test_clustered_df.to_csv(phase20_test_clustered_path, index=False)
phase20_clustered_results_df.to_csv(phase20_clustered_results_path, index=False)
phase20_split_metrics_df.to_csv(phase20_split_metrics_path, index=False)
phase20_prediction_metrics_df.to_csv(phase20_prediction_metrics_path, index=False)
phase20_cluster_distribution_df.to_csv(phase20_cluster_distribution_path, index=False)
phase20_validation_cluster_distribution_df.to_csv(
    phase20_validation_cluster_distribution_path,
    index=False,
)
phase20_centroid_df.to_csv(phase20_centroid_path, index=False)
phase20_model_summary_df.to_csv(phase20_model_summary_path, index=False)


def phase20_split_metric(split_name, metric_name):
    metric_values = phase20_split_metrics_df.loc[
        phase20_split_metrics_df["split"] == split_name,
        metric_name,
    ]

    if metric_values.empty:
        return float("nan")

    return float(metric_values.iloc[0])


def phase20_prediction_metric(split_name, metric_name):
    metric_values = phase20_prediction_metrics_df.loc[
        phase20_prediction_metrics_df["split"] == split_name,
        metric_name,
    ]

    if metric_values.empty:
        return float("nan")

    return float(metric_values.iloc[0])


phase20_internal_train_silhouette = np.nan
phase20_val_silhouette = phase20_split_metric("validation", "silhouette_score")
phase20_internal_test_silhouette = np.nan
phase20_val_davies_bouldin = phase20_split_metric("validation", "davies_bouldin_score")
phase20_val_calinski_harabasz = phase20_split_metric("validation", "calinski_harabasz_score")
phase20_train_inertia = float(final_kmeans_model.inertia_)


display(
    Markdown(
        f"""
### Phase 18 — Final K-Means Model Summary

- **FINAL_K**: `{FINAL_K}`
- **Validation silhouette**: `{phase20_val_silhouette:.4f}`
- **Validation Davies-Bouldin**: `{phase20_val_davies_bouldin:.4f}`
- **Validation Calinski-Harabasz**: `{phase20_val_calinski_harabasz:.4f}`
- **Train inertia**: `{phase20_train_inertia:.2f}`
- **Model artifact**: `{phase20_artifact_path}`

Phase này fit mô hình K-Means cuối cùng trên training set và chỉ dùng validation set để validate mô hình. Test set cuối cùng được predict sẵn nhưng phần đánh giá chính thức được tách riêng ở Phase 23.
"""
    )
)

if phase20_logging_available:
    phase20_log_md, phase20_log_json = phase_log.write_phase_log(
        phase_id="phase_18",
        hypothesis=(
            "K-Means cuối cùng được re-fit với n_init=50 và max_iter=500 trên training matrix tại FINAL_K. "
            "Phase 18 dùng validation set để validate mô hình; test-only evaluation được tách sang Phase 23."
        ),
        configuration={
            "kmeans_params": {
                "n_clusters": FINAL_K,
                "init": "k-means++",
                "n_init": 50,
                "max_iter": 500,
                "random_state": RANDOM_SEED,
                "algorithm": "lloyd",
            },
            "fit_scope": "Train only",
            "validation_scope": "Validation only",
            "prediction_scope": "Train / Validation / Test / Full",
            "test_evaluation_scope": "Deferred to Phase 23",
        },
        data_setup={
            "input_matrix": "X_train_processed",
            "train_shape": tuple(X_train_processed.shape),
            "validation_shape": tuple(X_val_processed.shape),
            "test_shape": tuple(X_test_processed.shape),
            "full_shape": tuple(X_full_processed.shape),
            "selected_final_k": int(FINAL_K),
        },
        result={
            "final_model_n_iter": int(final_kmeans_model.n_iter_),
            "final_model_inertia": float(final_kmeans_model.inertia_),
            "validation_metrics": phase20_validation_metrics_df.to_dict("records"),
            "validation_cluster_distribution": (
                phase20_validation_cluster_distribution_df[
                    ["Split", "Cluster", "customers", "percent"]
                ].to_dict("records")
            ),
            "test_evaluation_deferred_to": "phase_23",
            "artifact_saved": str(phase20_artifact_path),
            "csv_logs_saved": [
                "phase20_train_clustered.csv",
                "phase20_validation_clustered.csv",
                "phase20_test_clustered.csv",
                "phase20_clustered_results.csv",
                "phase20_validation_metrics.csv",
                "phase20_validation_metrics_only.csv",
                "phase20_cluster_distribution.csv",
                "phase20_validation_cluster_distribution.csv",
                "phase20_final_kmeans_centroids.csv",
                "phase20_model_summary.csv",
            ],
            "plots_saved": [
                "phase20_validation_kmeans_distribution_and_metrics.png",
                "phase20_validation_kmeans_pca_projection.png",
            ],
        },
        conclusion=(
            f"K-Means final model đã fit xong với FINAL_K={FINAL_K}. "
            f"validation silhouette={phase20_val_silhouette:.4f}, "
            f"validation Davies-Bouldin={phase20_val_davies_bouldin:.4f}. "
            f"Train được dùng để fit; test sẽ được đánh giá riêng ở Phase 23. "
            f"Model artifact saved tại `{phase20_artifact_path}`."
        ),
        insights=[
            f"Trên VALIDATION: silhouette = {phase20_val_silhouette:.4f}.",
            f"Train inertia = {phase20_train_inertia:.0f} chỉ là fit diagnostic của mô hình K-Means.",
            "Test labels được chuẩn bị để Phase 23 đánh giá trên augmented test set.",
            "Cluster distribution giữa train/validation/test vẫn được Phase 20 dùng cho stability check.",
        ],
    )

    display(
        Markdown(
            f"""
### Phase 18 log files

- `{phase20_log_md.name}`
- `{phase20_log_json.name}`
"""
        )
    )
else:
    phase20_log_md = None
    phase20_log_json = None

    display(
        Markdown(
            """
### Phase 18 log

Không ghi phase log vì module `phase_log` chưa được import hoặc chưa khả dụng.
"""
        )
    )


phase20_runtime = round(time.time() - phase20_start, 2)

phase20_runtime_df = pd.DataFrame(
    [
        {
            "phase": "Phase 18",
            "runtime_seconds": phase20_runtime,
            "status": "Complete",
        }
    ]
)

display_styled_table(
    phase20_runtime_df,
    caption="Phase 18 — Runtime Summary",
)

phase12_start = phase20_start
phase12_palette = phase20_palette
phase12_model_builder = phase20_model_builder

phase12_train_labels = phase20_train_labels
phase12_val_labels = phase20_val_labels
phase12_test_labels = phase20_test_labels
phase12_full_labels = phase20_full_labels

phase12_train_clustered_df = phase20_train_clustered_df
phase12_val_clustered_df = phase20_val_clustered_df
phase12_test_clustered_df = phase20_test_clustered_df
phase12_full_clustered_df = phase20_full_clustered_df
phase12_clustered_results_df = phase20_clustered_results_df

phase12_split_metrics_df = phase20_split_metrics_df
phase12_validation_metrics_df = phase20_validation_metrics_df
phase12_cluster_distribution_df = phase20_cluster_distribution_df
phase12_validation_cluster_distribution_df = phase20_validation_cluster_distribution_df
phase12_full_cluster_distribution_df = phase20_full_cluster_distribution_df
phase12_centroid_df = phase20_centroid_df
phase12_model_summary_df = phase20_model_summary_df
phase12_geometry_rating_df = phase20_geometry_rating_df
phase12_prediction_shape_df = phase20_prediction_shape_df
phase12_clustered_preview_df = phase20_clustered_preview_df
phase12_train_cluster_distribution_df = phase20_train_cluster_distribution_df
phase12_quality_check_df = phase20_quality_check_df
phase12_failed_quality_check_df = phase20_failed_quality_check_df

phase12_artifact_path = phase20_artifact_path
phase12_train_clustered_path = phase20_train_clustered_path
phase12_val_clustered_path = phase20_val_clustered_path
phase12_test_clustered_path = phase20_test_clustered_path
phase12_clustered_results_path = phase20_clustered_results_path
phase12_split_metrics_path = phase20_split_metrics_path
phase12_validation_metrics_path = phase20_split_metrics_path
phase12_cluster_distribution_path = phase20_cluster_distribution_path
phase12_validation_cluster_distribution_path = phase20_validation_cluster_distribution_path
phase12_centroid_path = phase20_centroid_path
phase12_model_summary_path = phase20_model_summary_path
phase12_artifact = phase20_artifact

_phase12_split_metric = phase20_split_metric
_phase12_prediction_metric = phase20_split_metric
phase12_train_silhouette = phase20_internal_train_silhouette
phase12_val_silhouette = phase20_val_silhouette
phase12_test_silhouette = phase20_internal_test_silhouette
phase12_train_inertia = phase20_train_inertia

phase12_log_md = phase20_log_md
phase12_log_json = phase20_log_json
phase12_runtime = phase20_runtime

PHASE_20_COMPLETE = True

PHASE_12_COMPLETE = True

print(f"\nPhase 18 loaded successfully.")
print(f"[Phase 18 runtime: {phase20_runtime}s]")
