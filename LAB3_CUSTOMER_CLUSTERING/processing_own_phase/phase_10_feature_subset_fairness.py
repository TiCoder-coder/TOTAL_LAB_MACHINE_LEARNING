required_phase6_5_objects = [
    "PHASE_6_5_COMPLETE",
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

missing_phase6_5_objects = [
    name for name in required_phase6_5_objects if name not in globals()
]

assert len(missing_phase6_5_objects) == 0, (
    "Phase 10 requires Phase 1 to Phase 9 to be loaded first. "
    f"Missing objects: {missing_phase6_5_objects}."
)

assert PHASE_6_5_COMPLETE, "Phase 9 is not complete. Run Phase 9 before Phase 10."

import time as _time_66
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)
from IPython.display import Markdown, display

import sys as _sys_66
from pathlib import Path as _Path_66

_phase6_6_module_dir = (
    _Path_66(PROJECT_ROOT) / "processing_own_phase"
    if "PROJECT_ROOT" in globals()
    else _Path_66("/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/processing_own_phase")
)
_sys_66.path.insert(0, str(_phase6_6_module_dir))

try:
    from internal_geometry_metrics import (
        rate_silhouette,
        rate_davies_bouldin,
        rate_calinski_harabasz,
    )
    _phase6_6_rating_available = True
except Exception:
    _phase6_6_rating_available = False


phase6_6_start = _time_66.time()

print("=" * 70)
print("PHASE 10 — FEATURE SUBSET COMPARISON (3 subsets, KMeans default)")
print("=" * 70)
print(f"Processed feature names: {len(processed_feature_names)} cols")
print(f"X_train_processed shape: {X_train_processed.shape}")
print()

_phase6_6_processed_names = [str(name) for name in processed_feature_names]
_phase6_6_is_pca_space = bool(
    globals().get("phase7_use_pca_for_clustering", False)
    or (
        len(_phase6_6_processed_names) > 0
        and all(name.upper().startswith("PC") for name in _phase6_6_processed_names)
    )
)
_phase6_6_feature_space_mode = (
    "pca_component_space"
    if _phase6_6_is_pca_space
    else "processed_original_feature_space"
)

print(f"Phase 10 feature-space mode: {_phase6_6_feature_space_mode}")


def _phase6_6_original_feature_name(processed_name):
    _name = str(processed_name)
    if _name.startswith("numeric__"):
        return _name.replace("numeric__", "", 1)
    if _name.startswith("categorical__"):
        _cat_part = _name.replace("categorical__", "", 1)
        for _cat_col in CLUSTERING_CATEGORICAL_FEATURES:
            if _cat_part == _cat_col or _cat_part.startswith(_cat_col + "_"):
                return _cat_col
        return _cat_part
    return _name

_phase6_6_numeric_idx = []
_phase6_6_categorical_idx = []
_phase6_6_component_idx = [
    (_name, _i)
    for _i, _name in enumerate(_phase6_6_processed_names)
]

if _phase6_6_is_pca_space:
    print(
        "[Phase 10] PCA space detected: evaluating subsets of PCA components "
        "instead of mapping PCs back to raw columns."
    )
else:
    for _i, _pname in enumerate(processed_feature_names):
        _original_name = _phase6_6_original_feature_name(_pname)
        if _original_name in CLUSTERING_NUMERIC_FEATURES:
            _phase6_6_numeric_idx.append((_original_name, _i))
        elif _original_name in CLUSTERING_CATEGORICAL_FEATURES:
            _phase6_6_categorical_idx.append((_original_name, _i))
        else:
            print(f"[Phase 10] WARNING: cannot map feature '{_pname}' to any original column.")

print(f"Mapped numeric: {len(_phase6_6_numeric_idx)} cols")
print(f"Mapped categorical: {len(_phase6_6_categorical_idx)} cols")
print(f"Mapped PCA/components: {len(_phase6_6_component_idx) if _phase6_6_is_pca_space else 0} cols")


def _get_subset_indices(subset_numeric_names, include_categorical=False):
    """Lay indices trong X_train_processed tu list feature/component names."""
    if _phase6_6_is_pca_space:
        requested = set(map(str, subset_numeric_names))
        return [
            _i
            for _name, _i in _phase6_6_component_idx
            if _name in requested
        ]

    idx_list = []
    for _name, _i in _phase6_6_numeric_idx:
        if _name in subset_numeric_names:
            idx_list.append(_i)
    if include_categorical:
        idx_list.extend([_i for _, _i in _phase6_6_categorical_idx])
    return idx_list


def _phase4_top_k_features(k, fallback):
    if f"phase4_top{k}_clustering_features" in globals():
        return globals()[f"phase4_top{k}_clustering_features"]
    if "phase4_clustering_feature_ranking_df" in globals():
        return phase4_clustering_feature_ranking_df.head(k)["feature"].tolist()
    return fallback

if _phase6_6_is_pca_space:
    _phase6_6_all_components = _phase6_6_processed_names
    _phase6_6_first_component = _phase6_6_all_components[:1]
    _phase6_6_first_two_components = _phase6_6_all_components[: min(2, len(_phase6_6_all_components))]

    phase6_6_SUBSET_CONFIGS = {
        "P1_pc1_only": {
            "features": _phase6_6_first_component,
            "include_categorical": False,
            "description": "PC1 only from Phase 8 selected PCA space.",
        },
        "P2_pc1_pc2": {
            "features": _phase6_6_first_two_components,
            "include_categorical": False,
            "description": f"First {len(_phase6_6_first_two_components)} PCA components from Phase 8 selected space.",
        },
        "PALL_all_pcs": {
            "features": _phase6_6_all_components,
            "include_categorical": False,
            "description": f"All {len(_phase6_6_all_components)} PCA components used by Phase 8.",
        },
    }
else:
    _phase6_6_top2 = _phase4_top_k_features(2, ["TotalSpent", "Income"])
    _phase6_6_top3 = _phase4_top_k_features(3, ["TotalSpent", "Income", "Recency"])
    _phase6_6_top4 = _phase4_top_k_features(4, ["TotalSpent", "Income", "Recency", "NumWebPurchases"])

    if len(_phase6_6_top4) < 4:
        _phase6_6_top4 = _phase6_6_top3 + [
            c for c in CLUSTERING_NUMERIC_FEATURES
            if c not in _phase6_6_top3
        ][: (4 - len(_phase6_6_top3))]

    phase6_6_SUBSET_CONFIGS = {
        "S2_minimal": {
            "features": _phase6_6_top2,
            "include_categorical": False,
            "description": f"Top 2 from Phase 4 heatmap ({', '.join(_phase6_6_top2)}).",
        },
        "S3_sep_top3": {
            "features": _phase6_6_top3,
            "include_categorical": False,
            "description": f"Top 3 from Phase 4 heatmap ({', '.join(_phase6_6_top3)}).",
        },
        "S4_top4": {
            "features": _phase6_6_top4,
            "include_categorical": False,
            "description": f"Top 4 from Phase 4 heatmap ({', '.join(_phase6_6_top4)}).",
        },
    }

phase6_6_subset_summary_df = pd.DataFrame([
    {
        "subset_id": sid,
        "n_features_input": len(cfg["features"]),
        "feature_space_mode": _phase6_6_feature_space_mode,
        "include_categorical": cfg["include_categorical"],
        "features": ", ".join(cfg["features"][:5])
            + ("..." if len(cfg["features"]) > 5 else ""),
        "description": cfg["description"],
    }
    for sid, cfg in phase6_6_SUBSET_CONFIGS.items()
])

display_styled_table(
    phase6_6_subset_summary_df,
    caption="Phase 10 — 3 feature subsets for fairness evaluation",
)

phase6_6_default_config = {
    "n_clusters": 8,
    "init": "k-means++",
    "n_init": 10,
    "max_iter": 300,
    "tol": 1e-4,
    "algorithm": "lloyd",
}

n_train = X_train_processed.shape[0]

phase6_6_fairness_results = []

for _subset_id, _cfg in phase6_6_SUBSET_CONFIGS.items():
    _feats = _cfg["features"]
    _include_cat = _cfg["include_categorical"]

    _indices = _get_subset_indices(_feats, include_categorical=_include_cat)
    _n_actual = len(_indices)

    _min_required_features = 1 if _phase6_6_is_pca_space else 2

    if _n_actual < _min_required_features:
        print(f"[Phase 10] Skipping {_subset_id}: only {_n_actual} features mapped.")
        continue

    _X_sub = X_train_processed[:, _indices]

    _t0 = _time_66.time()
    _memory_mb = float(_X_sub.nbytes / (1024 * 1024))
    _km = KMeans(**phase6_6_default_config)
    _labels = _km.fit_predict(_X_sub)
    _fit_time = _time_66.time() - _t0

    _sil = float(silhouette_score(_X_sub, _labels))
    _db = float(davies_bouldin_score(_X_sub, _labels))
    _ch = float(calinski_harabasz_score(_X_sub, _labels))
    _inertia = float(_km.inertia_)

    _aris = []
    for _seed in [11, 22, 33, 44, 55]:
        _km_seed = KMeans(**{**phase6_6_default_config, "random_state": _seed})
        _labels_seed = _km_seed.fit_predict(_X_sub)
        _aris.append(float(adjusted_rand_score(_labels, _labels_seed)))

    _ari_mean = float(np.mean(_aris))
    _ari_std = float(np.std(_aris))

    if _phase6_6_rating_available:
        _sil_rating = rate_silhouette(_sil)
        _db_rating = rate_davies_bouldin(_db)
        _ch_rating = rate_calinski_harabasz(_ch, n_train, phase6_6_default_config["n_clusters"])
    else:
        _sil_rating = _db_rating = _ch_rating = "n/a"

    phase6_6_fairness_results.append({
        "subset_id": _subset_id,
        "n_features_input": len(_feats),
        "n_features_actual": _n_actual,
        "feature_space_mode": _phase6_6_feature_space_mode,
        "include_categorical": _include_cat,
        "features": ", ".join(_feats[:3]) + ("..." if len(_feats) > 3 else ""),
        "n_clusters": phase6_6_default_config["n_clusters"],
        "fit_time_sec": round(_fit_time, 4),
        "memory_mb": round(_memory_mb, 4),
        "silhouette_score": round(_sil, 6),
        "silhouette_rating": _sil_rating,
        "davies_bouldin_score": round(_db, 6),
        "davies_bouldin_rating": _db_rating,
        "calinski_harabasz_score": round(_ch, 6),
        "calinski_harabasz_rating": _ch_rating,
        "inertia": round(_inertia, 4),
        "stability_ari_mean": round(_ari_mean, 4),
        "stability_ari_std": round(_ari_std, 4),
    })

phase6_6_fairness_columns = [
    "subset_id",
    "n_features_input",
    "n_features_actual",
    "feature_space_mode",
    "include_categorical",
    "features",
    "n_clusters",
    "fit_time_sec",
    "memory_mb",
    "silhouette_score",
    "silhouette_rating",
    "davies_bouldin_score",
    "davies_bouldin_rating",
    "calinski_harabasz_score",
    "calinski_harabasz_rating",
    "inertia",
    "stability_ari_mean",
    "stability_ari_std",
]
phase6_6_fairness_df = pd.DataFrame(
    phase6_6_fairness_results,
    columns=phase6_6_fairness_columns,
)
assert not phase6_6_fairness_df.empty, (
    "Phase 10 could not evaluate any subset. "
    "Check processed_feature_names mapping against CLUSTERING_NUMERIC_FEATURES "
    "and CLUSTERING_CATEGORICAL_FEATURES."
)

display_styled_table(
    phase6_6_fairness_df,
    caption=(
        "Phase 10 — Feature subset comparison across 3 subsets (KMeans default, 5-tier rating)"
    ),
)


# ============================================================================
# VISUAL: 4-panel comparison
# ============================================================================

fig, axes = plt.subplots(2, 2, figsize=(16, 11))

_subset_ids = phase6_6_fairness_df["subset_id"].tolist()
_n_features = phase6_6_fairness_df["n_features_actual"].tolist()

# Panel 1: Silhouette
ax = axes[0, 0]
_bars = ax.bar(_subset_ids, phase6_6_fairness_df["silhouette_score"],
               color=plt.cm.viridis(np.linspace(0, 1, len(_subset_ids))),
               alpha=0.85, edgecolor="black", linewidth=0.5)
ax.set_title("Silhouette Score (higher = better)", fontweight="bold")
ax.set_ylabel("Silhouette")
ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", alpha=0.25)
for _bar, _val, _rating in zip(
    _bars, phase6_6_fairness_df["silhouette_score"],
    phase6_6_fairness_df["silhouette_rating"],
):
    ax.text(_bar.get_x() + _bar.get_width() / 2, _bar.get_height() + 0.005,
            f"{_val:.3f}\n({_rating[:8]})", ha="center", va="bottom", fontsize=7)

# Panel 2: Davies-Bouldin
ax = axes[0, 1]
_bars = ax.bar(_subset_ids, phase6_6_fairness_df["davies_bouldin_score"],
               color=plt.cm.plasma(np.linspace(0, 1, len(_subset_ids))),
               alpha=0.85, edgecolor="black", linewidth=0.5)
ax.set_title("Davies-Bouldin (lower = better)", fontweight="bold")
ax.set_ylabel("Davies-Bouldin")
ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", alpha=0.25)
for _bar, _val, _rating in zip(
    _bars, phase6_6_fairness_df["davies_bouldin_score"],
    phase6_6_fairness_df["davies_bouldin_rating"],
):
    ax.text(_bar.get_x() + _bar.get_width() / 2, _bar.get_height() + 0.005,
            f"{_val:.3f}\n({_rating[:8]})", ha="center", va="bottom", fontsize=7)

# Panel 3: Fit time (resource)
ax = axes[1, 0]
_bars = ax.bar(_subset_ids, phase6_6_fairness_df["fit_time_sec"],
               color=STYLE["orange"], alpha=0.85, edgecolor="black", linewidth=0.5)
ax.set_title("Fit Time (lower = TIET KIEM TAI NGUYEN)", fontweight="bold")
ax.set_ylabel("Fit time (sec)")
ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", alpha=0.25)
for _bar, _val in zip(_bars, phase6_6_fairness_df["fit_time_sec"]):
    ax.text(_bar.get_x() + _bar.get_width() / 2, _bar.get_height() + 0.0005,
            f"{_val:.3f}s", ha="center", va="bottom", fontsize=8)

# Panel 4: Stability ARI (foundation)
ax = axes[1, 1]
_bars = ax.bar(_subset_ids, phase6_6_fairness_df["stability_ari_mean"],
               yerr=phase6_6_fairness_df["stability_ari_std"],
               color=STYLE["purple"], alpha=0.85, edgecolor="black",
               linewidth=0.5, capsize=4)
ax.set_title("Stability ARI (higher = NEN TANG CAI TIEN)", fontweight="bold")
ax.set_ylabel("Mean ARI (5 seeds)")
ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", alpha=0.25)
for _bar, _val, _std in zip(
    _bars, phase6_6_fairness_df["stability_ari_mean"],
    phase6_6_fairness_df["stability_ari_std"],
):
    ax.text(_bar.get_x() + _bar.get_width() / 2, _bar.get_height() + _std + 0.02,
            f"{_val:.2f}±{_std:.2f}", ha="center", va="bottom", fontsize=8)

fig.suptitle(
    "Phase 10 — Feature Subset Comparison Across 3 Subsets (KMeans default)",
    fontsize=14, fontweight="bold", y=1.0,
)
fig.tight_layout()
phase6_6_fairness_plot = save_current_figure("phase6_6_feature_subset_comparison_3_subsets.png")
plt.show()
plt.close(fig)
print(f"Saved fairness plot: {phase6_6_fairness_plot}")

_best_sil_idx = phase6_6_fairness_df["silhouette_score"].idxmax()
_best_subset_id = phase6_6_fairness_df.loc[_best_sil_idx, "subset_id"]

def _phase6_6_metric_value(subset_id, metric_name):
    _rows = phase6_6_fairness_df.loc[
        phase6_6_fairness_df["subset_id"] == subset_id,
        metric_name,
    ]
    if _rows.empty:
        return None
    return float(_rows.iloc[0])


def _phase6_6_metric_text(value, digits=4, suffix=""):
    if value is None:
        return "not evaluated"
    return f"{value:.{digits}f}{suffix}"


_s2_silhouette = _phase6_6_metric_value("S2_minimal", "silhouette_score")
_s2_db = _phase6_6_metric_value("S2_minimal", "davies_bouldin_score")
_s2_ch = _phase6_6_metric_value("S2_minimal", "calinski_harabasz_score")
_s2_fit_time = _phase6_6_metric_value("S2_minimal", "fit_time_sec")

_s3_silhouette = _phase6_6_metric_value("S3_sep_top3", "silhouette_score")
_s3_db = _phase6_6_metric_value("S3_sep_top3", "davies_bouldin_score")
_s3_ch = _phase6_6_metric_value("S3_sep_top3", "calinski_harabasz_score")

phase6_6_logs_dir = LOG_DIR / "phase_logs"
phase6_6_logs_dir.mkdir(parents=True, exist_ok=True)

phase6_6_fairness_csv = phase6_6_logs_dir / "phase6_6_feature_subset_comparison_3_subsets.csv"
phase6_6_fairness_df.to_csv(phase6_6_fairness_csv, index=False)

# Backward-compatible alias for older report cells that referenced the legacy name.
phase6_6_legacy_fairness_csv = phase6_6_logs_dir / "phase6_6_fairness_7_subsets.csv"
phase6_6_fairness_df.to_csv(phase6_6_legacy_fairness_csv, index=False)

phase6_6_subset_cfg_csv = phase6_6_logs_dir / "phase6_6_subset_configs.csv"
phase6_6_subset_summary_df.to_csv(phase6_6_subset_cfg_csv, index=False)

print(f"\nSaved CSVs:")
print(f"  - {phase6_6_fairness_csv}")
print(f"  - {phase6_6_legacy_fairness_csv} (legacy alias)")
print(f"  - {phase6_6_subset_cfg_csv}")


PHASE_6_6_COMPLETE = True
phase6_6_elapsed = _time_66.time() - phase6_6_start
print(f"\nPhase 10 hoan tat trong {phase6_6_elapsed:.2f}s.")
print(f"PHASE_6_6_COMPLETE = {PHASE_6_6_COMPLETE}")
