required_phase8_objects = [
    "PHASE_8_COMPLETE",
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

missing_phase8_objects = [
    name for name in required_phase8_objects if name not in globals()
]

assert len(missing_phase8_objects) == 0, (
    "Phase 13 requires Phase 1 to Phase 8 to be loaded first. "
    f"Missing objects: {missing_phase8_objects}. "
    "Run Phase 1 to Phase 8 first using exec(..., globals()) or use %run -i."
)

assert PHASE_8_COMPLETE, "Phase 8 is not complete. Run Phase 8 before Phase 13."

import sys as _sys_86
from pathlib import Path as _Path_86

_phase8_6_module_dir = (
    _Path_86(PROJECT_ROOT) / "processing_own_phase"
    if "PROJECT_ROOT" in globals()
    else _Path_86("/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/processing_own_phase")
)
_sys_86.path.insert(0, str(_phase8_6_module_dir))

from internal_geometry_metrics import (
    rate_silhouette,
    rate_davies_bouldin,
    rate_calinski_harabasz,
    evaluate_cohesion,
    evaluate_separation,
    plot_silhouette,
    plot_separation_heatmap,
    plot_cohesion_bars,
    outlier_analysis_per_cluster,
    geometry_evaluation_report,
    rating_thresholds_reference_df,
    SILHOUETTE_RATING_THRESHOLDS,
    DAVIES_BOULDIN_RATING_THRESHOLDS,
    CALINSKI_HARABASZ_RATING_THRESHOLDS,
)

from sklearn.cluster import KMeans
from IPython.display import Markdown, display


phase8_6_start = time.time()

phase8_6_n_features = int(X_train_processed.shape[1])
phase8_6_n_train = int(X_train_processed.shape[0])
phase8_6_n_val = int(X_val_processed.shape[0])
phase8_6_n_test = int(X_test_processed.shape[0])
phase8_6_n_full = int(X_full_processed.shape[0])

print("=" * 70)
print("Phase 13 - GEOMETRY-BASED EVALUATION")
print("=" * 70)

phase8_6_rating_ref_df = rating_thresholds_reference_df()
display_styled_table(
    phase8_6_rating_ref_df,
    caption="Phase 13 - Bang tham chieu 5-tier rating (theo yeu cau sep)",
)

phase8_6_K_TEST_VALUES = [2, 5, 12]

phase8_6_geometry_reports = {}
phase8_6_metric_ratings = []

for _k_test in phase8_6_K_TEST_VALUES:
    print(f"\n--- Geometry cho K={_k_test} ---")
    _km_test = KMeans(
        n_clusters=_k_test,
        init="k-means++",
        n_init=10,
        max_iter=300,
        random_state=RANDOM_SEED,
        algorithm="lloyd",
    )
    _labels_k = _km_test.fit_predict(X_train_processed)
    _report_k = geometry_evaluation_report(
        X_train_processed, _labels_k, X_name=f"train_K{_k_test}",
    )
    phase8_6_geometry_reports[f"K{_k_test}"] = _report_k

    phase8_6_metric_ratings.append({
        "k": int(_k_test),
        "n_samples": _report_k["n_samples"],
        "n_clusters": _report_k["n_clusters"],
        "silhouette_score": _report_k["silhouette_score"],
        "silhouette_rating": _report_k["silhouette_rating"],
        "davies_bouldin_score": _report_k["davies_bouldin_score"],
        "davies_bouldin_rating": _report_k["davies_bouldin_rating"],
        "calinski_harabasz_score": _report_k["calinski_harabasz_score"],
        "calinski_harabasz_rating": _report_k["calinski_harabasz_rating"],
        "avg_intra_cluster_dist": _report_k["avg_intra_cluster_dist"],
        "min_inter_cluster_dist": _report_k["min_inter_cluster_dist"],
        "avg_inter_cluster_dist": _report_k["avg_inter_cluster_dist"],
    })

phase8_6_metric_ratings_df = pd.DataFrame(phase8_6_metric_ratings)
display_styled_table(
    phase8_6_metric_ratings_df,
    caption="Phase 13 - Geometry Metric Ratings (K=2, 5, 12 tren TRAIN)",
)

print("\n[3A] Ve Silhouette plot cho 3 K values\n")

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

for _idx, _k_test in enumerate(phase8_6_K_TEST_VALUES):
    _report_k = phase8_6_geometry_reports[f"K{_k_test}"]
    _km_test = KMeans(
        n_clusters=_k_test, init="k-means++", n_init=10, max_iter=300,
        random_state=RANDOM_SEED, algorithm="lloyd",
    )
    _labels_k = _km_test.fit_predict(X_train_processed)

    plot_silhouette(
        X_train_processed, _labels_k, ax=axes[_idx],
        n_clusters=_k_test, split_name=f"K={_k_test}",
    )

fig.suptitle(
    "Phase 13 - Silhouette Plots cho K=2, 5, 12 (per-sample Rousseeuw 1987)",
    fontsize=14, fontweight="bold", y=1.02,
)
fig.tight_layout()
phase8_6_silhouette_plot_path = save_current_figure("phase8_6_silhouette_plots_K2_5_12.png")
plt.show()
plt.close(fig)
print(f"Saved silhouette plot: {phase8_6_silhouette_plot_path}")

print("\n[3B] Ve Cohesion bars + Separation heatmap cho K=5 reference example (khong phai FINAL_K)\n")

_report_K5 = phase8_6_geometry_reports["K5"]

_km_K5 = KMeans(
    n_clusters=5, init="k-means++", n_init=10, max_iter=300,
    random_state=RANDOM_SEED, algorithm="lloyd",
)
_labels_K5 = _km_K5.fit_predict(X_train_processed)


_cohesion_K5_df, _sil_samples_K5_df = evaluate_cohesion(
    X_train_processed, _labels_K5,
)

fig, axes = plt.subplots(1, 2, figsize=(20, 6))
plot_cohesion_bars(
    _cohesion_K5_df, ax=axes[0], split_name="train K=5",
)

_centroid_dist_K5 = _report_K5["centroid_distances"]
_unique_labels_K5 = sorted(set(_labels_K5.tolist()))
plot_separation_heatmap(
    _centroid_dist_K5, _unique_labels_K5,
    ax=axes[1], split_name="train K=5",
)

fig.suptitle(
    "Phase 13 - Cohesion (NOI TAI) + Separation (NGOAI LAI) Heatmap for K=5 Reference",
    fontsize=14, fontweight="bold", y=1.02,
)
fig.tight_layout()
phase8_6_cohesion_separation_path = save_current_figure(
    "phase8_6_cohesion_separation_K5.png"
)
plt.show()
plt.close(fig)
print(f"Saved cohesion+separation: {phase8_6_cohesion_separation_path}")

display_styled_table(
    _cohesion_K5_df,
    caption="Phase 13 - COHESION (NOI TAI) per cluster (K=5 reference example)",
)
display_styled_table(
    _report_K5["separation_df"],
    caption="Phase 13 - SEPARATION (NGOAI LAI) inter-cluster distances (K=5 reference example)",
)

print("\n[3C] Geometry evaluation tren 3 splits (train, val, test) cho K=5 reference example\n")

phase8_6_applied_K = 5

_km_train_K5 = KMeans(
    n_clusters=phase8_6_applied_K, init="k-means++", n_init=10, max_iter=300,
    random_state=RANDOM_SEED, algorithm="lloyd",
)
_labels_train_K5 = _km_train_K5.fit_predict(X_train_processed)
_labels_val_K5 = _km_train_K5.predict(X_val_processed)
_labels_test_K5 = _km_train_K5.predict(X_test_processed)

_report_train_K5 = geometry_evaluation_report(
    X_train_processed, _labels_train_K5, X_name="train_K5",
)
_report_val_K5 = geometry_evaluation_report(
    X_val_processed, _labels_val_K5, X_name="val_K5",
)
_report_test_K5 = geometry_evaluation_report(
    X_test_processed, _labels_test_K5, X_name="test_K5",
)

phase8_6_split_metrics_K5 = []
for _split_name, _rep in [
    ("train", _report_train_K5), ("validation", _report_val_K5), ("test", _report_test_K5)
]:
    phase8_6_split_metrics_K5.append({
        "split": _split_name,
        "n_samples": _rep["n_samples"],
        "n_clusters": _rep["n_clusters"],
        "silhouette_score": _rep["silhouette_score"],
        "silhouette_rating": _rep["silhouette_rating"],
        "davies_bouldin_score": _rep["davies_bouldin_score"],
        "davies_bouldin_rating": _rep["davies_bouldin_rating"],
        "calinski_harabasz_score": _rep["calinski_harabasz_score"],
        "calinski_harabasz_rating": _rep["calinski_harabasz_rating"],
        "avg_intra_cluster_dist": _rep["avg_intra_cluster_dist"],
        "min_inter_cluster_dist": _rep["min_inter_cluster_dist"],
        "avg_inter_cluster_dist": _rep["avg_inter_cluster_dist"],
    })

phase8_6_split_metrics_K5_df = pd.DataFrame(phase8_6_split_metrics_K5)
display_styled_table(
    phase8_6_split_metrics_K5_df,
    caption=f"Phase 13 - Geometry metrics tren 3 splits (K={phase8_6_applied_K} reference example)",
)

print("\n[3D] Outlier analysis per cluster (train K=5, threshold P95)\n")

phase8_6_outlier_per_cluster_df = outlier_analysis_per_cluster(
    X_train_processed, _labels_train_K5, threshold_pct=95.0,
)
display_styled_table(
    phase8_6_outlier_per_cluster_df,
    caption="Phase 13 - Outlier analysis per cluster (P95 distance to centroid threshold)",
)

print("\n[4] Visual dashboard cho K=5 reference example tren 3 splits\n")

fig, axes = plt.subplots(2, 3, figsize=(22, 12))

_splits_for_dashboard = [
    ("train", X_train_processed, _labels_train_K5),
    ("validation", X_val_processed, _labels_val_K5),
    ("test", X_test_processed, _labels_test_K5),
]

for _idx, (_split_name, _X_split, _labels_split) in enumerate(_splits_for_dashboard):
    plot_silhouette(
        _X_split, _labels_split, ax=axes[0, _idx],
        n_clusters=phase8_6_applied_K, split_name=_split_name,
    )
    _cohesion_split_df, _ = evaluate_cohesion(_X_split, _labels_split)
    plot_cohesion_bars(
        _cohesion_split_df, ax=axes[1, _idx], split_name=_split_name,
    )

fig.suptitle(
    f"Phase 13 - Visual Dashboard cho K={phase8_6_applied_K} reference example (top: silhouette, bottom: cohesion)",
    fontsize=14, fontweight="bold", y=1.0,
)
fig.tight_layout()
phase8_6_dashboard_path = save_current_figure(
    "phase8_6_dashboard_K5_train_val_test.png"
)
plt.show()
plt.close(fig)
print(f"Saved dashboard: {phase8_6_dashboard_path}")


phase8_6_geometry_dir = LOG_DIR / "phase_logs"
phase8_6_geometry_dir.mkdir(parents=True, exist_ok=True)

phase8_6_metric_ratings_csv = phase8_6_geometry_dir / "phase8_6_metric_ratings_K2_5_12.csv"
phase8_6_metric_ratings_df.to_csv(phase8_6_metric_ratings_csv, index=False)

phase8_6_split_metrics_csv = phase8_6_geometry_dir / "phase8_6_split_metrics_K5.csv"
phase8_6_split_metrics_K5_df.to_csv(phase8_6_split_metrics_csv, index=False)

phase8_6_cohesion_csv = phase8_6_geometry_dir / "phase8_6_cohesion_per_cluster_K5.csv"
_cohesion_K5_df.to_csv(phase8_6_cohesion_csv, index=False)

phase8_6_separation_csv = phase8_6_geometry_dir / "phase8_6_separation_pairs_K5.csv"
_report_K5["separation_df"].to_csv(phase8_6_separation_csv, index=False)

phase8_6_outlier_csv = phase8_6_geometry_dir / "phase8_6_outlier_per_cluster_K5.csv"
phase8_6_outlier_per_cluster_df.to_csv(phase8_6_outlier_csv, index=False)

phase8_6_rating_ref_csv = phase8_6_geometry_dir / "phase8_6_rating_thresholds.csv"
phase8_6_rating_ref_df.to_csv(phase8_6_rating_ref_csv, index=False)

print(f"\nSaved 6 CSVs:")
print(f"  - {phase8_6_metric_ratings_csv}")
print(f"  - {phase8_6_split_metrics_csv}")
print(f"  - {phase8_6_cohesion_csv}")
print(f"  - {phase8_6_separation_csv}")
print(f"  - {phase8_6_outlier_csv}")
print(f"  - {phase8_6_rating_ref_csv}")

_best_k_metric_row = phase8_6_metric_ratings_df.loc[
    phase8_6_metric_ratings_df["silhouette_score"].idxmax()
]


PHASE_8_6_COMPLETE = True
phase8_6_elapsed = time.time() - phase8_6_start

print(f"\nPhase 13 hoan tat trong {phase8_6_elapsed:.2f}s.")
print(f"PHASE_8_6_COMPLETE = {PHASE_8_6_COMPLETE}")
