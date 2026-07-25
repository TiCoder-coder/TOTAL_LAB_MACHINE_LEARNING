required_phase25_objects = [
    "PHASE_20_COMPLETE",
    "PHASE_15_5_COMPLETE",
    "FINAL_K",
    "RANDOM_SEED",
    "test_fe",
    "internal_test_fe",
    "external_test_fe",
    "X_test_processed",
    "X_internal_test_processed",
    "X_external_test_processed",
    "X_test_pca",
    "final_kmeans_model",
    "phase12_train_labels",
    "phase12_val_labels",
    "phase12_test_labels",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
    "LOG_DIR",
]

missing_phase25_objects = [
    name for name in required_phase25_objects
    if name not in globals()
]

assert len(missing_phase25_objects) == 0, (
    "Phase 23 requires Phase 1 to Phase 22 to be loaded first. "
    f"Missing objects: {missing_phase25_objects}. "
    "Run Phase 1 to Phase 22 first using exec(..., globals()) or use %run -i."
)

assert PHASE_20_COMPLETE, "Phase 18 is not complete. Run Phase 18 before Phase 23."
assert PHASE_15_5_COMPLETE, "Phase 22 is not complete. Run Phase 22 before Phase 23."

import json
import time
from datetime import datetime
from itertools import combinations
from IPython.display import Markdown, display
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances,
    silhouette_samples,
    silhouette_score,
)


phase25_start = time.time()

FINAL_K = int(FINAL_K)

assert hasattr(final_kmeans_model, "cluster_centers_"), "final_kmeans_model must be fitted before Phase 23."
assert final_kmeans_model.cluster_centers_.shape[0] == FINAL_K, "final_kmeans_model centroid count must equal FINAL_K."
assert isinstance(X_test_processed, np.ndarray), "X_test_processed must be a numpy array."
assert isinstance(X_internal_test_processed, np.ndarray), "X_internal_test_processed must be a numpy array."
assert isinstance(X_external_test_processed, np.ndarray), "X_external_test_processed must be a numpy array."
assert X_test_processed.shape[0] == len(test_fe), "X_test_processed row count must match test_fe."
assert X_internal_test_processed.shape[0] == len(internal_test_fe), "Internal test matrix row count must match internal_test_fe."
assert X_external_test_processed.shape[0] == len(external_test_fe), "External test matrix row count must match external_test_fe."
assert X_internal_test_processed.shape[0] + X_external_test_processed.shape[0] == X_test_processed.shape[0], (
    "Internal + external test rows must equal augmented test rows."
)

phase25_test_labels = np.asarray(phase12_test_labels, dtype=int)

assert len(phase25_test_labels) == X_test_processed.shape[0], "Test labels must match X_test_processed rows."

print("=" * 70)
print("PHASE 23 — K-MEANS TEST-ONLY EVALUATION")
print("=" * 70)
print(f"FINAL_K: {FINAL_K}")
print(f"Augmented test matrix shape: {X_test_processed.shape}")
print(f"Internal test matrix shape: {X_internal_test_processed.shape}")
print(f"External test matrix shape: {X_external_test_processed.shape}")
print()


def phase25_safe_float(value, default=np.nan):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def phase25_safe_metric_scores(X, labels):
    labels = np.asarray(labels, dtype=int)
    unique_labels = np.unique(labels)

    if len(unique_labels) > 1 and len(unique_labels) < len(labels):
        return {
            "silhouette_score": float(silhouette_score(X, labels)),
            "davies_bouldin_score": float(davies_bouldin_score(X, labels)),
            "calinski_harabasz_score": float(calinski_harabasz_score(X, labels)),
            "silhouette_samples": silhouette_samples(X, labels),
        }

    return {
        "silhouette_score": np.nan,
        "davies_bouldin_score": np.nan,
        "calinski_harabasz_score": np.nan,
        "silhouette_samples": np.full(len(labels), np.nan),
    }


def phase25_sample_points(points, max_points, random_state):
    points = np.asarray(points)

    if len(points) <= max_points:
        return points

    rng = np.random.default_rng(int(random_state))
    sample_idx = rng.choice(len(points), size=int(max_points), replace=False)

    return points[sample_idx]


def phase25_compute_dunn_index(
    X,
    labels,
    max_points_per_cluster=1200,
):
    labels = np.asarray(labels, dtype=int)
    unique_labels = sorted(np.unique(labels).tolist())

    if len(unique_labels) <= 1:
        return np.nan, pd.DataFrame()

    cluster_points = {}
    diameter_rows = []

    for cluster_id in unique_labels:
        points = X[labels == cluster_id]
        sampled_points = phase25_sample_points(
            points,
            max_points=max_points_per_cluster,
            random_state=RANDOM_SEED + int(cluster_id),
        )

        cluster_points[int(cluster_id)] = sampled_points

        if len(sampled_points) <= 1:
            diameter = 0.0
        else:
            diameter = float(pairwise_distances(sampled_points).max())

        diameter_rows.append(
            {
                "cluster": int(cluster_id),
                "sampled_points_for_dunn": int(len(sampled_points)),
                "diameter": diameter,
            }
        )

    max_diameter = max(row["diameter"] for row in diameter_rows)

    separation_rows = []

    for cluster_a, cluster_b in combinations(unique_labels, 2):
        points_a = cluster_points[int(cluster_a)]
        points_b = cluster_points[int(cluster_b)]

        if len(points_a) == 0 or len(points_b) == 0:
            min_distance = np.nan
        else:
            min_distance = float(pairwise_distances(points_a, points_b).min())

        separation_rows.append(
            {
                "cluster_a": int(cluster_a),
                "cluster_b": int(cluster_b),
                "min_intercluster_distance": min_distance,
            }
        )

    finite_separations = [
        row["min_intercluster_distance"]
        for row in separation_rows
        if pd.notna(row["min_intercluster_distance"])
    ]

    if max_diameter <= 0 or len(finite_separations) == 0:
        dunn_index = np.nan
    else:
        dunn_index = float(min(finite_separations) / max_diameter)

    dunn_detail_df = pd.DataFrame(diameter_rows).merge(
        pd.DataFrame(
            [
                {
                    "metric": "max_intra_cluster_diameter",
                    "value": max_diameter,
                },
                {
                    "metric": "min_inter_cluster_distance",
                    "value": min(finite_separations) if finite_separations else np.nan,
                },
                {
                    "metric": "dunn_index",
                    "value": dunn_index,
                },
            ]
        ),
        how="cross",
    )

    return dunn_index, dunn_detail_df


def phase25_build_distribution(labels, split_name):
    labels = np.asarray(labels, dtype=int)
    rows = []

    for cluster_id in range(FINAL_K):
        customers = int((labels == cluster_id).sum())

        rows.append(
            {
                "split": split_name,
                "cluster": int(cluster_id),
                "Cluster_Label": f"Cluster {int(cluster_id)}",
                "customers": customers,
                "percent": round(float(customers / len(labels) * 100), 4),
                "is_missing_cluster": bool(customers == 0),
            }
        )

    return pd.DataFrame(rows)


def phase25_build_distribution_drift(train_labels, validation_labels, test_labels):
    train_df = phase25_build_distribution(train_labels, "train").rename(
        columns={
            "customers": "train_customers",
            "percent": "train_percent",
        }
    )[["cluster", "Cluster_Label", "train_customers", "train_percent"]]

    validation_df = phase25_build_distribution(validation_labels, "validation").rename(
        columns={
            "customers": "validation_customers",
            "percent": "validation_percent",
        }
    )[["cluster", "validation_customers", "validation_percent"]]

    test_df = phase25_build_distribution(test_labels, "test").rename(
        columns={
            "customers": "test_customers",
            "percent": "test_percent",
            "is_missing_cluster": "is_missing_cluster_in_test",
        }
    )[["cluster", "test_customers", "test_percent", "is_missing_cluster_in_test"]]

    drift_df = (
        train_df
        .merge(validation_df, on="cluster", how="left")
        .merge(test_df, on="cluster", how="left")
    )

    drift_df["test_minus_train_percent"] = (
        drift_df["test_percent"] - drift_df["train_percent"]
    ).round(4)
    drift_df["test_minus_validation_percent"] = (
        drift_df["test_percent"] - drift_df["validation_percent"]
    ).round(4)
    drift_df["abs_test_minus_train_percent"] = (
        drift_df["test_minus_train_percent"].abs()
    ).round(4)
    drift_df["abs_test_minus_validation_percent"] = (
        drift_df["test_minus_validation_percent"].abs()
    ).round(4)

    drift_df["test_drift_level_from_train"] = drift_df["abs_test_minus_train_percent"].apply(
        lambda value: "High" if value >= 10 else ("Medium" if value >= 5 else "Low")
    )

    return drift_df


def phase25_evaluate_test_source(evaluation_split, X, labels):
    labels = np.asarray(labels, dtype=int)

    if len(labels) == 0 or X.shape[0] == 0:
        return None, pd.DataFrame()

    distance_matrix = final_kmeans_model.transform(X)
    assigned_distance = distance_matrix[
        np.arange(len(labels)),
        labels,
    ]
    assigned_squared_distance = assigned_distance ** 2

    metric_scores = phase25_safe_metric_scores(X, labels)
    dunn_index, _ = phase25_compute_dunn_index(X, labels)
    distribution_df = phase25_build_distribution(labels, evaluation_split)
    cluster_counts = distribution_df["customers"].to_numpy(dtype=float)

    min_cluster_size = int(cluster_counts.min())
    max_cluster_size = int(cluster_counts.max())
    observed_clusters = int((cluster_counts > 0).sum())
    missing_cluster_count = int((cluster_counts == 0).sum())
    balance_ratio = (
        float(min_cluster_size / max_cluster_size)
        if max_cluster_size > 0
        else 0.0
    )
    cluster_size_cv = (
        float(np.std(cluster_counts) / np.mean(cluster_counts))
        if np.mean(cluster_counts) > 0
        else np.nan
    )

    silhouette_values = metric_scores["silhouette_samples"]
    negative_silhouette_percent = (
        float(np.mean(silhouette_values < 0) * 100)
        if np.isfinite(silhouette_values).any()
        else np.nan
    )

    summary = {
        "model_name": "K-Means",
        "evaluation_split": evaluation_split,
        "FINAL_K": int(FINAL_K),
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "observed_clusters": observed_clusters,
        "missing_cluster_count": missing_cluster_count,
        "inertia_wcss": float(assigned_squared_distance.sum()),
        "wcss_per_sample": float(assigned_squared_distance.mean()),
        "silhouette_score": metric_scores["silhouette_score"],
        "davies_bouldin_score": metric_scores["davies_bouldin_score"],
        "calinski_harabasz_score": metric_scores["calinski_harabasz_score"],
        "dunn_index": dunn_index,
        "mean_centroid_distance": float(np.mean(assigned_distance)),
        "median_centroid_distance": float(np.median(assigned_distance)),
        "std_centroid_distance": float(np.std(assigned_distance)),
        "max_centroid_distance": float(np.max(assigned_distance)),
        "negative_silhouette_percent": negative_silhouette_percent,
        "balance_ratio": balance_ratio,
        "cluster_size_cv": cluster_size_cv,
        "smallest_cluster_percent": float(distribution_df["percent"].min()),
        "largest_cluster_percent": float(distribution_df["percent"].max()),
    }

    return summary, distribution_df


phase25_internal_test_labels = (
    final_kmeans_model.predict(X_internal_test_processed)
    if X_internal_test_processed.shape[0] > 0
    else np.array([], dtype=int)
)
phase25_external_test_labels = (
    final_kmeans_model.predict(X_external_test_processed)
    if X_external_test_processed.shape[0] > 0
    else np.array([], dtype=int)
)

phase25_test_source_summary_rows = []
phase25_test_source_distribution_frames = []

for evaluation_split, X_source, labels_source in [
    ("internal_test", X_internal_test_processed, phase25_internal_test_labels),
    ("external_test", X_external_test_processed, phase25_external_test_labels),
    ("augmented_test", X_test_processed, phase25_test_labels),
]:
    summary, distribution = phase25_evaluate_test_source(
        evaluation_split,
        X_source,
        labels_source,
    )

    if summary is not None:
        phase25_test_source_summary_rows.append(summary)
        phase25_test_source_distribution_frames.append(distribution)

phase25_test_source_metric_summary_df = pd.DataFrame(phase25_test_source_summary_rows)
phase25_test_source_distribution_df = (
    pd.concat(phase25_test_source_distribution_frames, axis=0, ignore_index=True)
    if len(phase25_test_source_distribution_frames) > 0
    else pd.DataFrame()
)


phase25_distance_matrix = final_kmeans_model.transform(X_test_processed)
phase25_assigned_distance = phase25_distance_matrix[
    np.arange(len(phase25_test_labels)),
    phase25_test_labels,
]
phase25_assigned_squared_distance = phase25_assigned_distance ** 2

phase25_metric_scores = phase25_safe_metric_scores(X_test_processed, phase25_test_labels)
phase25_test_silhouette = phase25_metric_scores["silhouette_score"]
phase25_test_davies_bouldin = phase25_metric_scores["davies_bouldin_score"]
phase25_test_calinski_harabasz = phase25_metric_scores["calinski_harabasz_score"]
phase25_silhouette_samples = phase25_metric_scores["silhouette_samples"]

phase25_test_dunn_index, phase25_dunn_detail_df = phase25_compute_dunn_index(
    X_test_processed,
    phase25_test_labels,
)

phase25_test_wcss = float(phase25_assigned_squared_distance.sum())
phase25_test_wcss_per_sample = float(phase25_test_wcss / len(phase25_test_labels))

phase25_cluster_distribution_df = phase25_build_distribution(
    phase25_test_labels,
    "test",
)

phase25_cluster_counts = phase25_cluster_distribution_df["customers"].to_numpy(dtype=float)
phase25_min_cluster_size = int(phase25_cluster_counts.min())
phase25_max_cluster_size = int(phase25_cluster_counts.max())
phase25_missing_cluster_count = int((phase25_cluster_counts == 0).sum())
phase25_observed_clusters = int((phase25_cluster_counts > 0).sum())
phase25_balance_ratio = (
    float(phase25_min_cluster_size / phase25_max_cluster_size)
    if phase25_max_cluster_size > 0
    else 0.0
)
phase25_cluster_size_cv = (
    float(np.std(phase25_cluster_counts) / np.mean(phase25_cluster_counts))
    if np.mean(phase25_cluster_counts) > 0
    else np.nan
)
phase25_smallest_cluster_percent = float(phase25_cluster_distribution_df["percent"].min())
phase25_largest_cluster_percent = float(phase25_cluster_distribution_df["percent"].max())

phase25_test_balance_df = pd.DataFrame(
    [
        {
            "model_name": "K-Means",
            "evaluation_split": "augmented_test",
            "FINAL_K": int(FINAL_K),
            "n_samples": int(X_test_processed.shape[0]),
            "observed_clusters": phase25_observed_clusters,
            "missing_cluster_count": phase25_missing_cluster_count,
            "min_cluster_size": phase25_min_cluster_size,
            "max_cluster_size": phase25_max_cluster_size,
            "smallest_cluster_percent": phase25_smallest_cluster_percent,
            "largest_cluster_percent": phase25_largest_cluster_percent,
            "balance_ratio": phase25_balance_ratio,
            "cluster_size_cv": phase25_cluster_size_cv,
        }
    ]
)

phase25_per_cluster_rows = []

for cluster_id in range(FINAL_K):
    mask = phase25_test_labels == cluster_id
    cluster_distances = phase25_assigned_distance[mask]
    cluster_squared_distances = phase25_assigned_squared_distance[mask]
    cluster_silhouette = phase25_silhouette_samples[mask]
    n_cluster = int(mask.sum())

    if n_cluster > 0:
        negative_count = int(np.sum(cluster_silhouette < 0))
        phase25_per_cluster_rows.append(
            {
                "cluster": int(cluster_id),
                "Cluster_Label": f"Cluster {int(cluster_id)}",
                "customers": n_cluster,
                "percent": round(float(n_cluster / len(phase25_test_labels) * 100), 4),
                "mean_centroid_distance": float(np.mean(cluster_distances)),
                "median_centroid_distance": float(np.median(cluster_distances)),
                "std_centroid_distance": float(np.std(cluster_distances)),
                "max_centroid_distance": float(np.max(cluster_distances)),
                "wcss": float(cluster_squared_distances.sum()),
                "wcss_per_sample": float(cluster_squared_distances.mean()),
                "mean_silhouette": phase25_safe_float(np.nanmean(cluster_silhouette)),
                "median_silhouette": phase25_safe_float(np.nanmedian(cluster_silhouette)),
                "min_silhouette": phase25_safe_float(np.nanmin(cluster_silhouette)),
                "negative_silhouette_count": negative_count,
                "negative_silhouette_percent": round(float(negative_count / n_cluster * 100), 4),
                "is_missing_cluster": False,
            }
        )
    else:
        phase25_per_cluster_rows.append(
            {
                "cluster": int(cluster_id),
                "Cluster_Label": f"Cluster {int(cluster_id)}",
                "customers": 0,
                "percent": 0.0,
                "mean_centroid_distance": np.nan,
                "median_centroid_distance": np.nan,
                "std_centroid_distance": np.nan,
                "max_centroid_distance": np.nan,
                "wcss": 0.0,
                "wcss_per_sample": np.nan,
                "mean_silhouette": np.nan,
                "median_silhouette": np.nan,
                "min_silhouette": np.nan,
                "negative_silhouette_count": 0,
                "negative_silhouette_percent": np.nan,
                "is_missing_cluster": True,
            }
        )

phase25_test_per_cluster_df = pd.DataFrame(phase25_per_cluster_rows)

phase25_negative_silhouette_percent = float(
    np.mean(phase25_silhouette_samples < 0) * 100
) if np.isfinite(phase25_silhouette_samples).any() else np.nan

phase25_test_distribution_drift_df = phase25_build_distribution_drift(
    phase12_train_labels,
    phase12_val_labels,
    phase25_test_labels,
)

phase25_kmeans_test_summary_df = pd.DataFrame(
    [
        {
            "model_name": "K-Means",
            "evaluation_split": "augmented_test",
            "fit_scope": "train_only",
            "test_source": "test_raw after internal holdout plus external append",
            "FINAL_K": int(FINAL_K),
            "n_samples": int(X_test_processed.shape[0]),
            "n_features": int(X_test_processed.shape[1]),
            "observed_clusters": phase25_observed_clusters,
            "missing_cluster_count": phase25_missing_cluster_count,
            "inertia_wcss": phase25_test_wcss,
            "wcss_per_sample": phase25_test_wcss_per_sample,
            "silhouette_score": phase25_test_silhouette,
            "davies_bouldin_score": phase25_test_davies_bouldin,
            "calinski_harabasz_score": phase25_test_calinski_harabasz,
            "dunn_index": phase25_test_dunn_index,
            "mean_centroid_distance": float(np.mean(phase25_assigned_distance)),
            "median_centroid_distance": float(np.median(phase25_assigned_distance)),
            "std_centroid_distance": float(np.std(phase25_assigned_distance)),
            "max_centroid_distance": float(np.max(phase25_assigned_distance)),
            "negative_silhouette_percent": phase25_negative_silhouette_percent,
            "balance_ratio": phase25_balance_ratio,
            "cluster_size_cv": phase25_cluster_size_cv,
            "smallest_cluster_percent": phase25_smallest_cluster_percent,
            "largest_cluster_percent": phase25_largest_cluster_percent,
        }
    ]
)

phase25_kmeans_test_metric_table_df = pd.DataFrame(
    [
        {
            "metric": "Inertia / WCSS",
            "value": phase25_test_wcss,
            "direction": "lower is better for same K/data",
            "meaning": "Tong squared distance cua test samples toi centroid duoc gan.",
        },
        {
            "metric": "WCSS per sample",
            "value": phase25_test_wcss_per_sample,
            "direction": "lower is better for same K/data",
            "meaning": "WCSS chia cho so mau test, de de so sanh khi row count thay doi.",
        },
        {
            "metric": "Silhouette score",
            "value": phase25_test_silhouette,
            "direction": "higher is better",
            "meaning": "Do moi sample gan voi cum cua no tot hon cum gan nhat khac bao nhieu.",
        },
        {
            "metric": "Davies-Bouldin score",
            "value": phase25_test_davies_bouldin,
            "direction": "lower is better",
            "meaning": "Ty le giua do phan tan noi cum va do tach biet giua cac centroid.",
        },
        {
            "metric": "Calinski-Harabasz score",
            "value": phase25_test_calinski_harabasz,
            "direction": "higher is better",
            "meaning": "Ty le between-cluster dispersion tren within-cluster dispersion.",
        },
        {
            "metric": "Dunn index",
            "value": phase25_test_dunn_index,
            "direction": "higher is better",
            "meaning": "Min separation giua cum chia cho max diameter noi cum.",
        },
        {
            "metric": "Negative silhouette percent",
            "value": phase25_negative_silhouette_percent,
            "direction": "lower is better",
            "meaning": "Ty le test samples co silhouette am, tuc co dau hieu gan nham cum.",
        },
        {
            "metric": "Balance ratio",
            "value": phase25_balance_ratio,
            "direction": "higher is better",
            "meaning": "Min cluster size chia cho max cluster size tren test.",
        },
        {
            "metric": "Cluster size CV",
            "value": phase25_cluster_size_cv,
            "direction": "lower is more balanced",
            "meaning": "He so bien thien cua kich thuoc cum tren test.",
        },
    ]
)

phase25_optional_label_metric_status_df = pd.DataFrame(
    [
        {
            "metric": metric,
            "status": "not_applicable_without_ground_truth_labels",
            "reason": (
                "Customer clustering is unsupervised; augmented test set does not provide true segment labels. "
                "This metric should only be computed if a trusted external segment/label exists."
            ),
        }
        for metric in [
            "Adjusted Rand Index",
            "Normalized Mutual Information",
            "Purity",
            "Homogeneity",
            "Completeness",
            "V-measure",
        ]
    ]
)

phase25_test_predictions_df = test_fe.copy()
phase25_test_predictions_df["Split"] = "test"
phase25_test_predictions_df["Cluster"] = phase25_test_labels
phase25_test_predictions_df["Cluster_Label"] = phase25_test_predictions_df["Cluster"].map(
    lambda value: f"Cluster {int(value)}"
)
phase25_test_predictions_df["Centroid_Distance"] = phase25_assigned_distance
phase25_test_predictions_df["Squared_Centroid_Distance"] = phase25_assigned_squared_distance
phase25_test_predictions_df["Silhouette_Sample"] = phase25_silhouette_samples

phase25_test_source_summary_df = (
    test_source_summary_df.copy()
    if "test_source_summary_df" in globals() and isinstance(test_source_summary_df, pd.DataFrame)
    else pd.DataFrame(
        [
            {
                "test_source": "Final augmented test set",
                "rows": int(len(test_fe)),
                "percent_of_final_test": 100.0,
            }
        ]
    )
)

phase25_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 18 completed before Phase 23",
            "value": bool(PHASE_20_COMPLETE),
            "critical": True,
        },
        {
            "check": "Phase 22 completed before Phase 23",
            "value": bool(PHASE_15_5_COMPLETE),
            "critical": True,
        },
        {
            "check": "Final K-Means model is fitted",
            "value": bool(hasattr(final_kmeans_model, "cluster_centers_")),
            "critical": True,
        },
        {
            "check": "Test labels match augmented test rows",
            "value": bool(len(phase25_test_labels) == len(test_fe)),
            "critical": True,
        },
        {
            "check": "Metrics are evaluated on test only",
            "value": True,
            "critical": True,
        },
        {
            "check": "Train is not refit in Phase 23",
            "value": True,
            "critical": True,
        },
        {
            "check": "Silhouette, Davies-Bouldin, and Calinski-Harabasz are finite",
            "value": bool(
                pd.notna(phase25_test_silhouette)
                and pd.notna(phase25_test_davies_bouldin)
                and pd.notna(phase25_test_calinski_harabasz)
            ),
            "critical": True,
        },
        {
            "check": "Dunn index was computed",
            "value": bool(pd.notna(phase25_test_dunn_index)),
            "critical": False,
        },
        {
            "check": "All FINAL_K clusters appear in augmented test",
            "value": bool(phase25_missing_cluster_count == 0),
            "critical": False,
        },
        {
            "check": "Augmented test source summary is available",
            "value": bool(len(phase25_test_source_summary_df) > 0),
            "critical": False,
        },
        {
            "check": "Internal/external/augmented test metric breakdown is available",
            "value": bool(
                isinstance(phase25_test_source_metric_summary_df, pd.DataFrame)
                and len(phase25_test_source_metric_summary_df) >= 2
            ),
            "critical": True,
        },
    ]
)

phase25_failed_quality_check_df = phase25_quality_check_df[
    phase25_quality_check_df["value"] == False
].copy()

phase25_critical_ok = bool(
    phase25_quality_check_df.loc[
        phase25_quality_check_df["critical"],
        "value",
    ].all()
)

if len(phase25_failed_quality_check_df) > 0:
    display_styled_table(
        phase25_failed_quality_check_df,
        caption="Phase 23 — Failed Or Warning Quality Checks",
    )

assert phase25_critical_ok, (
    "Phase 23 critical quality checks failed. "
    "Inspect phase25_failed_quality_check_df."
)

display_metric_cards(
    {
        "FINAL_K": int(FINAL_K),
        "Test rows": int(X_test_processed.shape[0]),
        "Silhouette": f"{phase25_test_silhouette:.4f}",
        "Davies-Bouldin": f"{phase25_test_davies_bouldin:.4f}",
        "Calinski-Harabasz": f"{phase25_test_calinski_harabasz:.2f}",
        "Dunn": f"{phase25_test_dunn_index:.4f}" if pd.notna(phase25_test_dunn_index) else "nan",
        "Balance ratio": f"{phase25_balance_ratio:.4f}",
    },
    title="Phase 23 - K-Means Test-Only Evaluation",
)

display_styled_table(phase25_kmeans_test_summary_df, caption="Phase 23 — Test Set Summary")
display_styled_table(
    phase25_test_source_metric_summary_df,
    caption="Phase 23 — Internal vs External vs Augmented Test Metrics",
)
display_styled_table(
    phase25_test_source_distribution_df,
    caption="Phase 23 — Internal vs External vs Augmented Test Cluster Distribution",
)
display_styled_table(phase25_kmeans_test_metric_table_df, caption="Phase 23 — K-Means Test-Only Metric Details")
display_styled_table(phase25_test_balance_df, caption="Phase 23 — K-Means Test Cluster Balance")
display_styled_table(phase25_cluster_distribution_df, caption="Phase 23 — K-Means Test Cluster Distribution")
display_styled_table(phase25_test_per_cluster_df, caption="Phase 23 — Per-Cluster Test Silhouette And WCSS")
display_styled_table(phase25_test_distribution_drift_df, caption="Phase 23 — Test Distribution Drift From Train/Validation")
display_styled_table(phase25_optional_label_metric_status_df, caption="Phase 23 — Optional Label-Based Metrics Status")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
phase25_metric_plot_specs = [
    ("Silhouette", phase25_test_silhouette, STYLE["green"], "higher better"),
    ("Davies-Bouldin", phase25_test_davies_bouldin, STYLE["purple"], "lower better"),
    ("Dunn", phase25_test_dunn_index, STYLE["blue"], "higher better"),
    ("WCSS/sample", phase25_test_wcss_per_sample, STYLE["yellow"], "lower better"),
]

for ax, (metric_name, value, color, direction) in zip(axes.ravel(), phase25_metric_plot_specs):
    ax.bar([metric_name], [value], color=color, alpha=0.86)
    ax.set_title(f"{metric_name} ({direction})", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    if pd.notna(value):
        ax.text(0, value, f"{float(value):.4f}", ha="center", va="bottom", fontsize=10)

fig.suptitle("Phase 23 - K-Means Test-Only Metric Summary", fontweight="bold", y=1.02)
plt.tight_layout()
save_current_figure("phase25_kmeans_test_metric_summary.png")
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

source_metric_specs = [
    ("silhouette_score", "Silhouette (higher better)", STYLE["green"]),
    ("davies_bouldin_score", "Davies-Bouldin (lower better)", STYLE["purple"]),
    ("balance_ratio", "Balance Ratio (higher better)", STYLE["orange"]),
]

for ax, (metric_col, title, color) in zip(axes, source_metric_specs):
    ax.bar(
        phase25_test_source_metric_summary_df["evaluation_split"],
        phase25_test_source_metric_summary_df[metric_col],
        color=color,
        alpha=0.86,
    )
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Test source")
    ax.set_ylabel(metric_col)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    for idx, value in enumerate(phase25_test_source_metric_summary_df[metric_col].values):
        if pd.notna(value):
            ax.text(idx, value, f"{float(value):.4f}", ha="center", va="bottom", fontsize=9)

fig.suptitle("Phase 23 - Test Source Metric Breakdown", fontweight="bold", y=1.03)
plt.tight_layout()
save_current_figure("phase25_test_source_metric_breakdown.png")
plt.show()

fig, ax = plt.subplots(figsize=(12, 7))

for cluster_id in sorted(np.unique(phase25_test_labels)):
    mask = phase25_test_labels == cluster_id
    ax.scatter(
        X_test_pca[mask, 0],
        X_test_pca[mask, 1],
        s=18,
        alpha=0.62,
        linewidths=0,
        label=f"Cluster {int(cluster_id)}",
    )

ax.set_title("Phase 23 - PCA Projection Of K-Means Labels On Augmented Test", fontweight="bold")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.grid(alpha=0.25)
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
plt.tight_layout()
save_current_figure("phase25_kmeans_test_pca_projection.png")
plt.show()

fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(
    phase25_cluster_distribution_df["Cluster_Label"],
    phase25_cluster_distribution_df["percent"],
    color=STYLE["blue"],
    alpha=0.86,
)
ax.set_title("Phase 23 - K-Means Cluster Distribution On Augmented Test", fontweight="bold")
ax.set_xlabel("Cluster")
ax.set_ylabel("Customer percent")
ax.grid(axis="y", alpha=0.25)
for idx, value in enumerate(phase25_cluster_distribution_df["percent"].values):
    ax.text(idx, value, f"{value:.2f}%", ha="center", va="bottom", fontsize=9)
plt.xticks(rotation=20)
plt.tight_layout()
save_current_figure("phase25_kmeans_test_cluster_distribution.png")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
axes[0].bar(
    phase25_test_per_cluster_df["Cluster_Label"],
    phase25_test_per_cluster_df["mean_silhouette"],
    color=STYLE["green"],
    alpha=0.86,
)
axes[0].axhline(phase25_test_silhouette, color=STYLE["red"], linestyle="--", linewidth=1.4)
axes[0].set_title("Mean Silhouette By Test Cluster", fontweight="bold")
axes[0].set_xlabel("Cluster")
axes[0].set_ylabel("Mean silhouette")
axes[0].grid(axis="y", alpha=0.25)

axes[1].bar(
    phase25_test_per_cluster_df["Cluster_Label"],
    phase25_test_per_cluster_df["negative_silhouette_percent"].fillna(0),
    color=STYLE["orange"],
    alpha=0.86,
)
axes[1].set_title("Negative Silhouette Percent By Test Cluster", fontweight="bold")
axes[1].set_xlabel("Cluster")
axes[1].set_ylabel("Percent")
axes[1].grid(axis="y", alpha=0.25)

for ax in axes:
    ax.tick_params(axis="x", rotation=20)

plt.tight_layout()
save_current_figure("phase25_kmeans_test_silhouette_by_cluster.png")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
axes[0].bar(
    phase25_test_per_cluster_df["Cluster_Label"],
    phase25_test_per_cluster_df["mean_centroid_distance"],
    yerr=phase25_test_per_cluster_df["std_centroid_distance"].fillna(0),
    color=STYLE["purple"],
    alpha=0.80,
    capsize=4,
)
axes[0].set_title("Mean Centroid Distance By Test Cluster", fontweight="bold")
axes[0].set_xlabel("Cluster")
axes[0].set_ylabel("Distance")
axes[0].grid(axis="y", alpha=0.25)

axes[1].bar(
    phase25_test_per_cluster_df["Cluster_Label"],
    phase25_test_per_cluster_df["wcss"],
    color=STYLE["yellow"],
    alpha=0.86,
)
axes[1].set_title("WCSS Contribution By Test Cluster", fontweight="bold")
axes[1].set_xlabel("Cluster")
axes[1].set_ylabel("WCSS")
axes[1].grid(axis="y", alpha=0.25)

for ax in axes:
    ax.tick_params(axis="x", rotation=20)

plt.tight_layout()
save_current_figure("phase25_kmeans_test_centroid_distance_wcss.png")
plt.show()

phase25_quality_check_path = LOG_DIR / "phase25_kmeans_test_quality_checks.csv"
phase25_summary_path = LOG_DIR / "phase25_kmeans_test_summary.csv"
phase25_metric_table_path = LOG_DIR / "phase25_kmeans_test_metric_details.csv"
phase25_test_source_metric_summary_path = LOG_DIR / "phase25_test_source_metric_summary.csv"
phase25_test_source_distribution_path = LOG_DIR / "phase25_test_source_cluster_distribution.csv"
phase25_balance_path = LOG_DIR / "phase25_kmeans_test_cluster_balance.csv"
phase25_distribution_path = LOG_DIR / "phase25_kmeans_test_cluster_distribution.csv"
phase25_per_cluster_path = LOG_DIR / "phase25_kmeans_test_per_cluster_silhouette_wcss.csv"
phase25_distribution_drift_path = LOG_DIR / "phase25_kmeans_test_distribution_drift.csv"
phase25_optional_label_status_path = LOG_DIR / "phase25_optional_label_metric_status.csv"
phase25_predictions_path = LOG_DIR / "phase25_kmeans_test_predictions.csv"
phase25_dunn_detail_path = LOG_DIR / "phase25_kmeans_test_dunn_detail.csv"
phase25_run_summary_path = LOG_DIR / "phase25_kmeans_test_run_summary.json"

phase25_quality_check_df.to_csv(phase25_quality_check_path, index=False)
phase25_kmeans_test_summary_df.to_csv(phase25_summary_path, index=False)
phase25_kmeans_test_metric_table_df.to_csv(phase25_metric_table_path, index=False)
phase25_test_source_metric_summary_df.to_csv(phase25_test_source_metric_summary_path, index=False)
phase25_test_source_distribution_df.to_csv(phase25_test_source_distribution_path, index=False)
phase25_test_balance_df.to_csv(phase25_balance_path, index=False)
phase25_cluster_distribution_df.to_csv(phase25_distribution_path, index=False)
phase25_test_per_cluster_df.to_csv(phase25_per_cluster_path, index=False)
phase25_test_distribution_drift_df.to_csv(phase25_distribution_drift_path, index=False)
phase25_optional_label_metric_status_df.to_csv(phase25_optional_label_status_path, index=False)
phase25_test_predictions_df.to_csv(phase25_predictions_path, index=False)
phase25_dunn_detail_df.to_csv(phase25_dunn_detail_path, index=False)

phase25_run_summary = {
    "phase": "Phase 23 - K-Means Test-Only Evaluation",
    "created_at": datetime.now().isoformat(),
    "final_k": int(FINAL_K),
    "test_rows": int(X_test_processed.shape[0]),
    "test_features": int(X_test_processed.shape[1]),
    "silhouette_score": phase25_safe_float(phase25_test_silhouette),
    "davies_bouldin_score": phase25_safe_float(phase25_test_davies_bouldin),
    "calinski_harabasz_score": phase25_safe_float(phase25_test_calinski_harabasz),
    "dunn_index": phase25_safe_float(phase25_test_dunn_index),
    "inertia_wcss": phase25_safe_float(phase25_test_wcss),
    "wcss_per_sample": phase25_safe_float(phase25_test_wcss_per_sample),
    "balance_ratio": phase25_safe_float(phase25_balance_ratio),
    "cluster_size_cv": phase25_safe_float(phase25_cluster_size_cv),
    "missing_cluster_count": int(phase25_missing_cluster_count),
    "negative_silhouette_percent": phase25_safe_float(phase25_negative_silhouette_percent),
    "csv_logs_saved": [
        phase25_quality_check_path.name,
        phase25_summary_path.name,
        phase25_metric_table_path.name,
        phase25_test_source_metric_summary_path.name,
        phase25_test_source_distribution_path.name,
        phase25_balance_path.name,
        phase25_distribution_path.name,
        phase25_per_cluster_path.name,
        phase25_distribution_drift_path.name,
        phase25_optional_label_status_path.name,
        phase25_predictions_path.name,
        phase25_dunn_detail_path.name,
    ],
    "plots_saved": [
        "phase25_kmeans_test_metric_summary.png",
        "phase25_test_source_metric_breakdown.png",
        "phase25_kmeans_test_pca_projection.png",
        "phase25_kmeans_test_cluster_distribution.png",
        "phase25_kmeans_test_silhouette_by_cluster.png",
        "phase25_kmeans_test_centroid_distance_wcss.png",
    ],
}

with open(phase25_run_summary_path, "w", encoding="utf-8") as file:
    json.dump(phase25_run_summary, file, indent=4, ensure_ascii=False)

try:
    import phase_log

    phase25_log_md, phase25_log_json = phase_log.write_phase_log(
        phase_id="phase_23",
        hypothesis=(
            "K-Means final model can be evaluated cleanly on test data without refitting. "
            "Internal and external test breakdown helps determine whether weak augmented-test metrics "
            "come from model quality or external-data distribution shift."
        ),
        configuration={
            "model": "K-Means",
            "final_k": int(FINAL_K),
            "fit_scope": "Train only from Phase 18",
            "evaluation_scope": "Internal test + external test + final augmented test",
            "metrics": phase25_kmeans_test_metric_table_df["metric"].tolist(),
        },
        data_setup={
            "test_matrix": "X_test_processed",
            "test_shape": tuple(X_test_processed.shape),
            "internal_test_shape": tuple(X_internal_test_processed.shape),
            "external_test_shape": tuple(X_external_test_processed.shape),
            "test_source_summary": phase25_test_source_metric_summary_df.to_dict("records"),
        },
        result={
            "summary": phase25_kmeans_test_summary_df.to_dict("records"),
            "source_metric_summary": phase25_test_source_metric_summary_df.to_dict("records"),
            "cluster_balance": phase25_test_balance_df.to_dict("records"),
            "cluster_distribution": phase25_cluster_distribution_df.to_dict("records"),
            "csv_logs_saved": phase25_run_summary["csv_logs_saved"],
            "plots_saved": phase25_run_summary["plots_saved"],
        },
        conclusion=(
            f"Phase 23 evaluated K-Means on internal, external, and augmented test sources. "
            f"Augmented test: "
            f"silhouette={phase25_test_silhouette:.4f}, "
            f"Davies-Bouldin={phase25_test_davies_bouldin:.4f}, "
            f"Calinski-Harabasz={phase25_test_calinski_harabasz:.2f}, "
            f"Dunn={phase25_test_dunn_index:.4f}."
        ),
        insights=[
            "Train is used only as the fitted model source, not as a Phase 23 evaluation split.",
            "Validation remains the Phase 18 validation check; test is isolated here as final holdout evaluation.",
            "Compare internal_test vs external_test before concluding that the model itself is weak.",
            "Ground-truth label metrics are documented as not applicable unless trusted segment labels are provided.",
        ],
    )

    display(
        Markdown(
            f"""
### Phase 23 log files

- `{phase25_log_md.name}`
- `{phase25_log_json.name}`
"""
        )
    )
except Exception as exc:
    phase25_log_md = None
    phase25_log_json = None
    print(f"[Phase 23] NOTE: phase_log unavailable, skipped log writing. Reason: {exc}")

display(
    Markdown(
        f"""
### Phase 23 — K-Means Test-Only Evaluation Summary

- **Evaluation split**: internal test + external test + augmented test
- **Internal test rows**: `{X_internal_test_processed.shape[0]}`
- **External test rows**: `{X_external_test_processed.shape[0]}`
- **Augmented test rows**: `{X_test_processed.shape[0]}`
- **Augmented Silhouette**: `{phase25_test_silhouette:.4f}`
- **Davies-Bouldin**: `{phase25_test_davies_bouldin:.4f}`
- **Calinski-Harabasz**: `{phase25_test_calinski_harabasz:.2f}`
- **Dunn index**: `{phase25_test_dunn_index:.4f}` if available
- **WCSS**: `{phase25_test_wcss:.2f}`
- **Balance ratio**: `{phase25_balance_ratio:.4f}`

Phase này không refit model và không đánh giá train. Nó dùng final K-Means model từ Phase 18 để đánh giá riêng trên test set cuối cùng, đồng thời tách internal/external để kiểm tra distribution-shift impact.
"""
    )
)

phase25_runtime = round(time.time() - phase25_start, 2)

phase25_runtime_df = pd.DataFrame(
    [
        {
            "phase": "Phase 23",
            "runtime_seconds": phase25_runtime,
            "status": "Complete",
        }
    ]
)

display_styled_table(
    phase25_runtime_df,
    caption="Phase 23 — Runtime Summary",
)

PHASE_25_COMPLETE = True

print(f"Phase 23 completed in {phase25_runtime:.2f}s.")
print(f"Saved K-Means test-only summary: {phase25_summary_path}")
