required_phase6_objects = [
    "PHASE_6_COMPLETE",
    "PHASE_7_COMPLETE",
    "X_train_processed",
    "X_val_processed",
    "X_test_processed",
    "X_full_processed",
    "processed_feature_names",
    "CLUSTERING_NUMERIC_FEATURES",
    "CLUSTERING_CATEGORICAL_FEATURES",
    "CLUSTERING_FEATURES",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
]

missing_phase6_objects = [
    name for name in required_phase6_objects if name not in globals()
]

assert len(missing_phase6_objects) == 0, (
    "Phase 9 requires Phase 1 to Phase 8 to be loaded first. "
    f"Missing objects: {missing_phase6_objects}. "
    "Run Phase 1 to Phase 8 first using exec(..., globals()) or use %run -i."
)

assert PHASE_6_COMPLETE, "Phase 7 is not complete. Run Phase 7 before Phase 9."
assert PHASE_7_COMPLETE, "Phase 8 is not complete. Run Phase 8 before Phase 9."

import time as _time_65
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from IPython.display import Markdown, display

import sys as _sys_65
from pathlib import Path as _Path_65

_phase6_5_module_dir = (
    _Path_65(PROJECT_ROOT) / "processing_own_phase"
    if "PROJECT_ROOT" in globals()
    else _Path_65("/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/processing_own_phase")
)
_sys_65.path.insert(0, str(_phase6_5_module_dir))

try:
    from internal_geometry_metrics import (
        rate_silhouette,
        rate_davies_bouldin,
        rate_calinski_harabasz,
    )
    _phase6_5_rating_available = True
except Exception:
    _phase6_5_rating_available = False


phase6_5_start = _time_65.time()

phase6_5_default_config = {
    "n_clusters": 8,
    "init": "k-means++",
    "n_init": 10,
    "max_iter": 300,
    "tol": 1e-4,
    "algorithm": "lloyd",
}

print("=" * 70)
print("PHASE 9 — BASELINE K-MEANS with DEFAULT config (sklearn)")

X_train = X_train_processed
n_train, n_features = X_train.shape

baseline_t0 = _time_65.time()
baseline_t_memory_start = X_train.nbytes

phase6_5_default_kmeans = KMeans(**phase6_5_default_config)
phase6_5_default_labels = phase6_5_default_kmeans.fit_predict(X_train)

phase6_5_default_fit_time_sec = _time_65.time() - baseline_t0
phase6_5_default_inertia = float(phase6_5_default_kmeans.inertia_)

phase6_5_default_silhouette = float(silhouette_score(X_train, phase6_5_default_labels))
phase6_5_default_davies_bouldin = float(davies_bouldin_score(X_train, phase6_5_default_labels))
phase6_5_default_calinski_harabasz = float(calinski_harabasz_score(X_train, phase6_5_default_labels))

phase6_5_default_stability_aris = []
phase6_5_default_ari_seed_used = []
for _seed in [11, 22, 33, 44, 55]:
    from sklearn.metrics import adjusted_rand_score
    _km_seed = KMeans(
        **{**phase6_5_default_config, "random_state": _seed}
    )
    _labels_seed = _km_seed.fit_predict(X_train)
    _ari = float(adjusted_rand_score(phase6_5_default_labels, _labels_seed))
    phase6_5_default_stability_aris.append(_ari)
    phase6_5_default_ari_seed_used.append(_seed)

phase6_5_default_ari_mean = float(np.mean(phase6_5_default_stability_aris))
phase6_5_default_ari_std = float(np.std(phase6_5_default_stability_aris))


phase6_5_default_memory_mb = float(X_train.nbytes / (1024 * 1024))
phase6_5_default_centroids_nbytes = int(
    phase6_5_default_kmeans.cluster_centers_.nbytes
)


if _phase6_5_rating_available:
    phase6_5_default_sil_rating = rate_silhouette(phase6_5_default_silhouette)
    phase6_5_default_db_rating = rate_davies_bouldin(phase6_5_default_davies_bouldin)
    phase6_5_default_ch_rating = rate_calinski_harabasz(
        phase6_5_default_calinski_harabasz, n_train,
        phase6_5_default_config["n_clusters"],
    )
else:
    phase6_5_default_sil_rating = "n/a"
    phase6_5_default_db_rating = "n/a"
    phase6_5_default_ch_rating = "n/a"

phase6_5_default_summary_df = pd.DataFrame([
    {"metric": "n_clusters (default)", "value": phase6_5_default_config["n_clusters"],
     "interpretation": "sklearn KMeans default = 8 (KHONG phai FINAL_K)."},
    {"metric": "init (default)", "value": phase6_5_default_config["init"],
     "interpretation": "k-means++ initialization."},
    {"metric": "n_init (default)", "value": phase6_5_default_config["n_init"],
     "interpretation": "10 trials, keep best (lowest inertia)."},
    {"metric": "max_iter (default)", "value": phase6_5_default_config["max_iter"],
     "interpretation": "300 iterations."},
    {"metric": "n_train_samples", "value": int(n_train),
     "interpretation": "Train set size."},
    {"metric": "n_features (after preprocess)", "value": int(n_features),
     "interpretation": "Numeric-only features after median imputation + StandardScaler."},
    {"metric": "fit_time_sec", "value": round(phase6_5_default_fit_time_sec, 4),
     "interpretation": "Runtime diagnostic; lower is more resource-efficient."},
    {"metric": "memory_mb (X_train)", "value": round(phase6_5_default_memory_mb, 4),
     "interpretation": "Input matrix memory."},
    {"metric": "silhouette_score", "value": round(phase6_5_default_silhouette, 6),
     "interpretation": f"Rating: {phase6_5_default_sil_rating}"},
    {"metric": "silhouette_rating", "value": phase6_5_default_sil_rating,
     "interpretation": "Descriptive 5-tier project threshold rubric."},
    {"metric": "davies_bouldin_score", "value": round(phase6_5_default_davies_bouldin, 6),
     "interpretation": f"Rating: {phase6_5_default_db_rating}"},
    {"metric": "davies_bouldin_rating", "value": phase6_5_default_db_rating,
     "interpretation": "Descriptive 5-tier project threshold rubric."},
    {"metric": "calinski_harabasz_score", "value": round(phase6_5_default_calinski_harabasz, 6),
     "interpretation": f"Rating: {phase6_5_default_ch_rating}"},
    {"metric": "calinski_harabasz_rating", "value": phase6_5_default_ch_rating,
     "interpretation": "Descriptive 5-tier project threshold rubric."},
    {"metric": "inertia", "value": round(phase6_5_default_inertia, 4),
     "interpretation": "Within-cluster sum of squared distances."},
    {"metric": "stability_ari_mean", "value": round(phase6_5_default_ari_mean, 4),
     "interpretation": "Mean ARI across 5 random seeds; higher is more stable."},
    {"metric": "stability_ari_std", "value": round(phase6_5_default_ari_std, 4),
     "interpretation": "Stability of KMeans default (lower = more stable)."},
])

display_styled_table(
    phase6_5_default_summary_df,
    caption="Phase 9 — Baseline KMeans with DEFAULT sklearn config (CHUAN MUC TOI THIEU)",
)


# ============================================================================
# Cluster distribution
# ============================================================================

phase6_5_default_distribution = (
    pd.Series(phase6_5_default_labels)
    .value_counts()
    .sort_index()
    .reset_index()
)
phase6_5_default_distribution.columns = ["cluster", "n_samples"]
phase6_5_default_distribution["percent"] = (
    phase6_5_default_distribution["n_samples"]
    / phase6_5_default_distribution["n_samples"].sum() * 100
).round(2)

display_styled_table(
    phase6_5_default_distribution,
    caption="Phase 9 — Default KMeans cluster distribution (train set)",
)

phase6_5_logs_dir = LOG_DIR / "phase_logs"
phase6_5_logs_dir.mkdir(parents=True, exist_ok=True)

phase6_5_default_csv = phase6_5_logs_dir / "phase6_5_default_kmeans_summary.csv"
phase6_5_default_summary_df.to_csv(phase6_5_default_csv, index=False)

phase6_5_distribution_csv = phase6_5_logs_dir / "phase6_5_default_distribution.csv"
phase6_5_default_distribution.to_csv(phase6_5_distribution_csv, index=False)

print(f"\nSaved CSVs:")
print(f"  - {phase6_5_default_csv}")
print(f"  - {phase6_5_distribution_csv}")


PHASE_6_5_COMPLETE = True
phase6_5_elapsed = _time_65.time() - phase6_5_start
print(f"\nPhase 9 hoan tat trong {phase6_5_elapsed:.2f}s.")
print(f"PHASE_6_5_COMPLETE = {PHASE_6_5_COMPLETE}")
