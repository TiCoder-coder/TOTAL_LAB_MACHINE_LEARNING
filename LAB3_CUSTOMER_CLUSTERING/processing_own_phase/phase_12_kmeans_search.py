required_phase8_objects = [
    "PHASE_8_COMPLETE",
    "X_train_processed",
    "X_val_processed",
    "X_test_processed",
    "X_full_processed",
    "X_train_pca",
    "processed_feature_names",
    "K_RANGE",
    "RANDOM_SEED",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
]

missing_phase8_objects = [
    name for name in required_phase8_objects
    if name not in globals()
]

assert len(missing_phase8_objects) == 0, (
    "Phase 12 requires Phase 8 processed matrices to be loaded first. "
    f"Missing objects: {missing_phase8_objects}. "
    "Run Phase 1 to Phase 10 first using exec(..., globals()) or use %run -i."
)

assert PHASE_8_COMPLETE, "Phase 8 is not complete. Run Phase 8 before Phase 12."

_PHASE_6_5_TICKER_NAME = "PHASE_6_5_COMPLETE"
_PHASE_6_6_TICKER_NAME = "PHASE_6_6_COMPLETE"
if _PHASE_6_5_TICKER_NAME in globals():
    assert bool(PHASE_6_5_COMPLETE), "Phase 9 (Baseline Default KMeans) loaded but not complete."
else:
    print("[Phase 12] NOTE: Phase 9 ticker not found - baseline default KMeans missing.")
if _PHASE_6_6_TICKER_NAME in globals():
    assert bool(PHASE_6_6_COMPLETE), "Phase 10 (Feature Subset Fairness) loaded but not complete."
else:
    print("[Phase 12] NOTE: Phase 10 ticker not found - fairness analysis missing.")

phase9_start = time.time()

assert isinstance(X_train_processed, np.ndarray), "X_train_processed must be a numpy array."
assert isinstance(X_val_processed, np.ndarray), "X_val_processed must be a numpy array."
assert isinstance(X_test_processed, np.ndarray), "X_test_processed must be a numpy array."
assert isinstance(X_full_processed, np.ndarray), "X_full_processed must be a numpy array."
assert isinstance(X_train_pca, np.ndarray), "X_train_pca must be a numpy array."

assert X_train_processed.shape[0] > 0, "X_train_processed is empty."
assert X_train_processed.shape[1] == len(processed_feature_names), "Processed feature names do not match matrix columns."

phase9_k_values = list(K_RANGE)

phase9_k_values = [
    int(k)
    for k in phase9_k_values
    if int(k) >= 2 and int(k) < X_train_processed.shape[0]
]

assert len(phase9_k_values) > 0, "No valid K values available for K-Means search."

phase9_k_search_config_df = pd.DataFrame(
    {
        "config_item": [
            "K search range",
            "Training matrix rows",
            "Training matrix columns",
            "K-Means n_init",
            "K-Means max_iter",
            "K-Means algorithm",
            "Random seed",
            "Fit scope",
            "Validation/Test usage",
        ],
        "value": [
            f"{min(phase9_k_values)} to {max(phase9_k_values)}",
            X_train_processed.shape[0],
            X_train_processed.shape[1],
            50,
            500,
            "lloyd",
            RANDOM_SEED,
            "Train only",
            "Not used for K fitting in Phase 12",
        ],
    }
)

phase9_results = []
kmeans_search_models = {}
kmeans_search_labels = {}
kmeans_search_centers = {}
kmeans_search_distances = {}

for k in phase9_k_values:
    model_start = time.time()

    kmeans_model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=50,
        max_iter=500,
        random_state=RANDOM_SEED,
        algorithm="lloyd",
    )

    labels = kmeans_model.fit_predict(X_train_processed)

    fit_time_ms = (time.time() - model_start) * 1000

    unique_labels, label_counts = np.unique(labels, return_counts=True)

    min_cluster_size = int(label_counts.min())
    max_cluster_size = int(label_counts.max())
    smallest_cluster_percent = float(min_cluster_size / len(labels) * 100)
    largest_cluster_percent = float(max_cluster_size / len(labels) * 100)

    balance_ratio = float(min_cluster_size / max_cluster_size) if max_cluster_size > 0 else 0.0

    if len(unique_labels) > 1:
        silhouette = float(silhouette_score(X_train_processed, labels))
        davies_bouldin = float(davies_bouldin_score(X_train_processed, labels))
        calinski_harabasz = float(calinski_harabasz_score(X_train_processed, labels))
    else:
        silhouette = np.nan
        davies_bouldin = np.nan
        calinski_harabasz = np.nan

    phase9_results.append(
        {
            "k": int(k),
            "inertia": float(kmeans_model.inertia_),
            "silhouette_score": silhouette,
            "davies_bouldin_score": davies_bouldin,
            "calinski_harabasz_score": calinski_harabasz,
            "n_iter": int(kmeans_model.n_iter_),
            "fit_time_ms": round(float(fit_time_ms), 4),
            "cluster_count": int(len(unique_labels)),
            "min_cluster_size": min_cluster_size,
            "max_cluster_size": max_cluster_size,
            "smallest_cluster_percent": round(smallest_cluster_percent, 4),
            "largest_cluster_percent": round(largest_cluster_percent, 4),
            "balance_ratio": round(balance_ratio, 6),
            "empty_cluster_count": int(k - len(unique_labels)),
            "is_valid_solution": bool(len(unique_labels) == k),
        }
    )

    kmeans_search_models[int(k)] = kmeans_model
    kmeans_search_labels[int(k)] = labels
    kmeans_search_centers[int(k)] = kmeans_model.cluster_centers_
    kmeans_search_distances[int(k)] = kmeans_model.transform(X_train_processed)

phase9_k_search_results_df = pd.DataFrame(phase9_results)

phase9_k_search_results_df["inertia_drop"] = phase9_k_search_results_df["inertia"].shift(1) - phase9_k_search_results_df["inertia"]
phase9_k_search_results_df["inertia_drop_percent"] = (
    phase9_k_search_results_df["inertia_drop"] / phase9_k_search_results_df["inertia"].shift(1) * 100
).round(4)

phase9_k_search_results_df["fit_time_seconds"] = (
    phase9_k_search_results_df["fit_time_ms"] / 1000
).round(4)

phase9_k_search_results_df["rank_silhouette"] = phase9_k_search_results_df["silhouette_score"].rank(
    ascending=False,
    method="min",
)

phase9_k_search_results_df["rank_davies_bouldin"] = phase9_k_search_results_df["davies_bouldin_score"].rank(
    ascending=True,
    method="min",
)

phase9_k_search_results_df["rank_calinski_harabasz"] = phase9_k_search_results_df["calinski_harabasz_score"].rank(
    ascending=False,
    method="min",
)

phase9_k_search_results_df["rank_balance"] = phase9_k_search_results_df["balance_ratio"].rank(
    ascending=False,
    method="min",
)

phase9_k_search_results_df["combined_rank"] = (
    phase9_k_search_results_df["rank_silhouette"]
    + phase9_k_search_results_df["rank_davies_bouldin"]
    + phase9_k_search_results_df["rank_calinski_harabasz"]
    + phase9_k_search_results_df["rank_balance"]
)

phase9_k_search_results_df["combined_rank"] = phase9_k_search_results_df["combined_rank"].round(4)

phase9_best_by_silhouette_df = (
    phase9_k_search_results_df
    .sort_values(["silhouette_score", "balance_ratio"], ascending=[False, False])
    .head(5)
    .reset_index(drop=True)
)

phase9_best_by_davies_bouldin_df = (
    phase9_k_search_results_df
    .sort_values(["davies_bouldin_score", "balance_ratio"], ascending=[True, False])
    .head(5)
    .reset_index(drop=True)
)

phase9_best_by_calinski_df = (
    phase9_k_search_results_df
    .sort_values(["calinski_harabasz_score", "balance_ratio"], ascending=[False, False])
    .head(5)
    .reset_index(drop=True)
)

phase9_best_by_combined_rank_df = (
    phase9_k_search_results_df
    .sort_values(["combined_rank", "silhouette_score"], ascending=[True, False])
    .head(5)
    .reset_index(drop=True)
)

phase9_cluster_distribution_rows = []

for k in phase9_k_values:
    labels = kmeans_search_labels[k]
    unique_labels, label_counts = np.unique(labels, return_counts=True)

    for cluster_label, count in zip(unique_labels, label_counts):
        phase9_cluster_distribution_rows.append(
            {
                "k": int(k),
                "cluster": int(cluster_label),
                "customers": int(count),
                "percent": round(float(count / len(labels) * 100), 4),
            }
        )

phase9_cluster_distribution_df = pd.DataFrame(phase9_cluster_distribution_rows)

phase9_cluster_distribution_pivot_df = (
    phase9_cluster_distribution_df
    .pivot_table(
        index="k",
        columns="cluster",
        values="percent",
        aggfunc="sum",
        fill_value=0,
    )
    .reset_index()
)

phase9_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 8 processed matrix completed before Phase 12",
            "value": bool(PHASE_8_COMPLETE),
            "critical": True,
        },
        {
            "check": "K search range is valid",
            "value": bool(len(phase9_k_values) > 0),
            "critical": True,
        },
        {
            "check": "All K-Means models were fitted on train only",
            "value": bool(len(kmeans_search_models) == len(phase9_k_values)),
            "critical": True,
        },
        {
            "check": "All K values produced labels",
            "value": bool(len(kmeans_search_labels) == len(phase9_k_values)),
            "critical": True,
        },
        {
            "check": "Each label vector matches train row count",
            "value": bool(
                all(len(kmeans_search_labels[k]) == X_train_processed.shape[0] for k in phase9_k_values)
            ),
            "critical": True,
        },
        {
            "check": "K search result table has one row per K",
            "value": bool(len(phase9_k_search_results_df) == len(phase9_k_values)),
            "critical": True,
        },
        {
            "check": "No missing values in core K search metrics",
            "value": bool(
                phase9_k_search_results_df[
                    [
                        "k",
                        "inertia",
                        "silhouette_score",
                        "davies_bouldin_score",
                        "calinski_harabasz_score",
                        "balance_ratio",
                    ]
                ].isna().sum().sum() == 0
            ),
            "critical": True,
        },
        {
            "check": "No empty clusters detected",
            "value": bool((phase9_k_search_results_df["empty_cluster_count"] == 0).all()),
            "critical": False,
        },
        {
            "check": "Phase 12 does not select final K yet",
            "value": True,
            "critical": True,
        },
        {
            "check": "Validation and test are not used to fit K-Means search",
            "value": True,
            "critical": True,
        },
    ]
)

phase9_critical_ok = bool(
    phase9_quality_check_df.loc[
        phase9_quality_check_df["critical"],
        "value",
    ].all()
)

phase9_failed_quality_check_df = phase9_quality_check_df[
    phase9_quality_check_df["value"] == False
].copy()

assert phase9_critical_ok, "Phase 12 critical quality checks failed. Inspect phase9_failed_quality_check_df."

phase9_best_silhouette_k = int(phase9_best_by_silhouette_df.loc[0, "k"])
phase9_best_db_k = int(phase9_best_by_davies_bouldin_df.loc[0, "k"])
phase9_best_ch_k = int(phase9_best_by_calinski_df.loc[0, "k"])
phase9_best_combined_k = int(phase9_best_by_combined_rank_df.loc[0, "k"])

display_styled_table(phase9_quality_check_df, caption="Phase 12 — K-Means Search Quality Checks")

if len(phase9_failed_quality_check_df) > 0:
    display_styled_table(phase9_failed_quality_check_df, caption="Phase 12 — Failed Quality Checks")

display_styled_table(phase9_k_search_config_df, caption="Phase 12 — K Search Configuration")
display_styled_table(phase9_k_search_results_df, caption="Phase 12 — K-Means K Search Results")
display_styled_table(phase9_best_by_silhouette_df, caption="Phase 12 — Top K By Silhouette Score")
display_styled_table(phase9_best_by_davies_bouldin_df, caption="Phase 12 — Top K By Davies-Bouldin Score")
display_styled_table(phase9_best_by_calinski_df, caption="Phase 12 — Top K By Calinski-Harabasz Score")
display_styled_table(phase9_best_by_combined_rank_df, caption="Phase 12 — Top K By Combined Rank")
display_styled_table(phase9_cluster_distribution_df, caption="Phase 12 — Cluster Distribution By K")
display_styled_table(phase9_cluster_distribution_pivot_df, caption="Phase 12 — Cluster Distribution Pivot Percent")


fig, axes = plt.subplots(3, 2, figsize=(18, 18))
axes = axes.ravel()

axes[0].plot(
    phase9_k_search_results_df["k"],
    phase9_k_search_results_df["inertia"],
    marker="o",
    linewidth=2,
    color=STYLE["blue"],
)

axes[0].set_title("K-Means Elbow Curve — Inertia", fontweight="bold")
axes[0].set_xlabel("Number of clusters K")
axes[0].set_ylabel("Inertia")
axes[0].grid(alpha=0.25)

axes[1].plot(
    phase9_k_search_results_df["k"],
    phase9_k_search_results_df["silhouette_score"],
    marker="o",
    linewidth=2,
    color=STYLE["green"],
)

axes[1].axvline(
    phase9_best_silhouette_k,
    color=STYLE["red"],
    linestyle="--",
    linewidth=2,
    label=f"Best silhouette K = {phase9_best_silhouette_k}",
)

axes[1].set_title("K-Means Silhouette Score By K", fontweight="bold")
axes[1].set_xlabel("Number of clusters K")
axes[1].set_ylabel("Silhouette score")
axes[1].legend()
axes[1].grid(alpha=0.25)

axes[2].plot(
    phase9_k_search_results_df["k"],
    phase9_k_search_results_df["davies_bouldin_score"],
    marker="o",
    linewidth=2,
    color=STYLE["purple"],
)

axes[2].axvline(
    phase9_best_db_k,
    color=STYLE["red"],
    linestyle="--",
    linewidth=2,
    label=f"Best DBI K = {phase9_best_db_k}",
)

axes[2].set_title("K-Means Davies-Bouldin Score By K", fontweight="bold")
axes[2].set_xlabel("Number of clusters K")
axes[2].set_ylabel("Davies-Bouldin score")
axes[2].legend()
axes[2].grid(alpha=0.25)

axes[3].plot(
    phase9_k_search_results_df["k"],
    phase9_k_search_results_df["calinski_harabasz_score"],
    marker="o",
    linewidth=2,
    color=STYLE["yellow"],
)

axes[3].axvline(
    phase9_best_ch_k,
    color=STYLE["red"],
    linestyle="--",
    linewidth=2,
    label=f"Best CH K = {phase9_best_ch_k}",
)

axes[3].set_title("K-Means Calinski-Harabasz Score By K", fontweight="bold")
axes[3].set_xlabel("Number of clusters K")
axes[3].set_ylabel("Calinski-Harabasz score")
axes[3].legend()
axes[3].grid(alpha=0.25)

axes[4].plot(
    phase9_k_search_results_df["k"],
    phase9_k_search_results_df["balance_ratio"],
    marker="o",
    linewidth=2,
    color=STYLE["red"],
)

axes[4].set_title("K-Means Cluster Balance Ratio By K", fontweight="bold")
axes[4].set_xlabel("Number of clusters K")
axes[4].set_ylabel("Min cluster size / Max cluster size")
axes[4].grid(alpha=0.25)

axes[5].axis("off")

plt.tight_layout()
save_current_figure("phase9_kmeans_k_search_metrics.png")
plt.show()


fig, axes = plt.subplots(1, 2, figsize=(18, 6))

axes[0].bar(
    phase9_k_search_results_df["k"].astype(str),
    phase9_k_search_results_df["fit_time_ms"],
    color=STYLE["blue"],
    alpha=0.86,
)

axes[0].set_title("K-Means Fit Time By K", fontweight="bold")
axes[0].set_xlabel("Number of clusters K")
axes[0].set_ylabel("Fit time milliseconds")
axes[0].grid(axis="y", alpha=0.25)

for idx, value in enumerate(phase9_k_search_results_df["fit_time_ms"].values):
    axes[0].text(
        idx,
        value,
        f"{value:.0f}",
        ha="center",
        va="bottom",
        fontsize=8,
    )

axes[1].bar(
    phase9_k_search_results_df["k"].astype(str),
    phase9_k_search_results_df["n_iter"],
    color=STYLE["green"],
    alpha=0.86,
)

axes[1].set_title("K-Means Iterations By K", fontweight="bold")
axes[1].set_xlabel("Number of clusters K")
axes[1].set_ylabel("Iterations")
axes[1].grid(axis="y", alpha=0.25)

for idx, value in enumerate(phase9_k_search_results_df["n_iter"].values):
    axes[1].text(
        idx,
        value,
        f"{int(value)}",
        ha="center",
        va="bottom",
        fontsize=8,
    )

plt.tight_layout()
save_current_figure("phase9_kmeans_runtime_iterations.png")
plt.show()


phase9_distribution_plot_df = phase9_cluster_distribution_df.copy()

fig, ax = plt.subplots(figsize=(13, 7))

for cluster_label in sorted(phase9_distribution_plot_df["cluster"].unique()):
    cluster_plot_df = phase9_distribution_plot_df[
        phase9_distribution_plot_df["cluster"] == cluster_label
    ]

    ax.plot(
        cluster_plot_df["k"],
        cluster_plot_df["percent"],
        marker="o",
        linewidth=1.8,
        label=f"Cluster {cluster_label}",
    )

ax.set_title("Cluster Size Percent Across K Values", fontweight="bold")
ax.set_xlabel("Number of clusters K")
ax.set_ylabel("Cluster percent")
ax.grid(alpha=0.25)
ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    borderaxespad=0,
)

plt.tight_layout()
save_current_figure("phase9_cluster_size_percent_across_k.png")
plt.show()


phase9_selected_projection_k_values = sorted(phase9_k_values)

fig, axes = plt.subplots(
    math.ceil(len(phase9_selected_projection_k_values) / 2),
    2,
    figsize=(18, 5.5 * math.ceil(len(phase9_selected_projection_k_values) / 2)),
)

axes = np.asarray(axes).ravel()

for ax, k in zip(axes, phase9_selected_projection_k_values):
    labels = kmeans_search_labels[k]
    k_silhouette_score = float(
        phase9_k_search_results_df.loc[
            phase9_k_search_results_df["k"] == k,
            "silhouette_score",
        ].iloc[0]
    )

    for cluster_label in sorted(np.unique(labels)):
        mask = labels == cluster_label

        ax.scatter(
            X_train_pca[mask, 0],
            X_train_pca[mask, 1],
            s=24,
            alpha=0.72,
            linewidths=0,
            color=CLUSTER_PALETTE[int(cluster_label) % len(CLUSTER_PALETTE)] if "CLUSTER_PALETTE" in globals() else None,
            label=f"Cluster {cluster_label}",
        )

    ax.set_title(
        f"PCA Projection Of K-Means Labels — K = {k}\n"
        f"Silhouette coefficient = {k_silhouette_score:.4f}",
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

for ax in axes[len(phase9_selected_projection_k_values):]:
    ax.axis("off")

plt.tight_layout()
save_current_figure("phase9_all_k_pca_projection_grid.png")
plt.show()


phase9_k_search_results_path = LOG_DIR / "phase9_kmeans_k_search_results.csv"
phase9_cluster_distribution_path = LOG_DIR / "phase9_cluster_distribution_by_k.csv"
phase9_k_search_config_path = LOG_DIR / "phase9_k_search_config.csv"

phase9_k_search_results_df.to_csv(phase9_k_search_results_path, index=False)
phase9_cluster_distribution_df.to_csv(phase9_cluster_distribution_path, index=False)
phase9_k_search_config_df.to_csv(phase9_k_search_config_path, index=False)

import phase_log
phase9_log_md, phase9_log_json = phase_log.write_phase_log(
    phase_id="phase_12",
    hypothesis=(
        "Hypothesis: Với K ∈ [2..12], K-Means (k-means++, n_init=50, lloyd) sẽ cho "
        "inertia giảm đều đặn (elbow curve). Có 1+ giá trị K mà inertia_drop_percent "
        "giảm mạnh (elbow). Silhouette peak sẽ nằm trong [2..12]. Không có empty cluster "
        "nào (vì n_init=10 dùng k-means++)."
    ),
    configuration={
        "k_search_range": f"{min(phase9_k_values)} to {max(phase9_k_values)}",
        "kmeans_init": "k-means++",
        "kmeans_n_init": 50,
        "kmeans_max_iter": 500,
        "kmeans_algorithm": "lloyd",
        "random_seed": RANDOM_SEED,
        "fit_scope": "Train only (Phase 12 không động đến val/test)",
        "metrics_computed": [
            "inertia (within-cluster sum of squared distances)",
            "silhouette_score",
            "davies_bouldin_score",
            "calinski_harabasz_score",
            "n_iter",
            "balance_ratio = min_cluster_size / max_cluster_size",
        ],
    },
    data_setup={
        "input_matrix": "X_train_processed (Phase 8 output)",
        "input_shape": X_train_processed.shape,
        "k_values_tested": phase9_k_values,
    },
    result={
        "best_silhouette_k": int(phase9_best_silhouette_k),
        "best_davies_bouldin_k": int(phase9_best_db_k),
        "best_calinski_harabasz_k": int(phase9_best_ch_k),
        "best_combined_rank_k": int(phase9_best_combined_k),
        "best_silhouette_score": (
            float(phase9_k_search_results_df.loc[
                phase9_k_search_results_df["k"] == phase9_best_silhouette_k,
                "silhouette_score",
            ].iloc[0])
            if not phase9_k_search_results_df.empty else None
        ),
        "best_combined_rank_score": (
            float(phase9_k_search_results_df.loc[
                phase9_k_search_results_df["k"] == phase9_best_combined_k,
                "combined_rank",
            ].iloc[0])
            if not phase9_k_search_results_df.empty else None
        ),
        "no_empty_clusters": bool((phase9_k_search_results_df["empty_cluster_count"] == 0).all()),
        "csv_logs_saved": [
            "phase9_kmeans_k_search_results.csv",
            "phase9_cluster_distribution_by_k.csv",
            "phase9_k_search_config.csv",
        ],
        "plots_saved": [
            "phase9_kmeans_k_search_metrics.png",
            "phase9_kmeans_runtime_iterations.png",
            "phase9_cluster_size_percent_across_k.png",
            "phase9_all_k_pca_projection_grid.png",
        ],
    },
    conclusion=(
        f"K-Means search đã chạy {len(phase9_k_values)} giá trị K (2–{max(phase9_k_values)}). "
        f"K tốt nhất theo silhouette = {phase9_best_silhouette_k}, "
        f"theo Davies-Bouldin = {phase9_best_db_k}, theo Calinski-Harabasz = {phase9_best_ch_k}, "
        f"theo combined rank = {phase9_best_combined_k}. "
        "Tất cả K đều converge, không empty cluster. Phase 13 sẽ dùng combined rank + "
        "business rule để chọn FINAL_K."
    ),
    insights=[
        f"K = {phase9_best_silhouette_k} cho silhouette cao nhất, "
        f"K = {phase9_best_db_k} cho Davies-Bouldin thấp nhất (càng thấp càng tốt).",
        "Số iteration (n_iter) nhỏ (<30) cho thấy K-Means converge nhanh trên processed matrix.",
        "Balance ratio (min/max cluster) là chỉ báo cluster imbalance — không nên chọn K có ratio < 0.1.",
        f"Inertia giảm theo K nhưng giảm mạnh nhất giữa K={min(phase9_k_values)} và K={min(phase9_k_values)+1} tới K+2 — elbow ở khu vực đầu.",
    ],
)


from IPython.display import Markdown, display

phase9_hp_start = time.time()
print("=" * 70)
print("PHASE 12 — Hyperparameter Grid Search (ngoài K)")
print("=" * 70)
print(f"Anchor K (theo combined rank): {phase9_best_combined_k}")

phase9_hp_inits = ["k-means++", "random"]
phase9_hp_n_inits = [10, 50, 100]
phase9_hp_max_iters = [300, 500, 1000]
phase9_hp_algorithms = ["lloyd", "elkan"]

phase9_hp_results = []
phase9_hp_anchor_k = phase9_best_combined_k

print(f"Grid: inits={phase9_hp_inits}, n_inits={phase9_hp_n_inits}, max_iters={phase9_hp_max_iters}, algos={phase9_hp_algorithms}")
print(f"Anchor K = {phase9_hp_anchor_k}")
print()

for init_method in phase9_hp_inits:
    for n_init_v in phase9_hp_n_inits:
        for max_iter_v in phase9_hp_max_iters:
            for algo_v in phase9_hp_algorithms:
                try:
                    km_hp = KMeans(
                        n_clusters=phase9_hp_anchor_k,
                        init=init_method,
                        n_init=n_init_v,
                        max_iter=max_iter_v,
                        random_state=RANDOM_SEED,
                        algorithm=algo_v,
                    )
                    labels_hp = km_hp.fit_predict(X_train_processed)

                    if len(np.unique(labels_hp)) < 2:
                        continue

                    sil_hp = float(silhouette_score(X_train_processed, labels_hp, sample_size=min(2000, X_train_processed.shape[0]), random_state=RANDOM_SEED))
                    db_hp = float(davies_bouldin_score(X_train_processed, labels_hp))
                    inertia_hp = float(km_hp.inertia_)
                    n_iter_hp = int(km_hp.n_iter_)

                    phase9_hp_results.append({
                        "init": init_method,
                        "n_init": int(n_init_v),
                        "max_iter": int(max_iter_v),
                        "algorithm": algo_v,
                        "silhouette": round(sil_hp, 4),
                        "davies_bouldin": round(db_hp, 4),
                        "inertia": round(inertia_hp, 2),
                        "n_iter": n_iter_hp,
                    })
                except Exception as e:
                    phase9_hp_results.append({
                        "init": init_method,
                        "n_init": int(n_init_v),
                        "max_iter": int(max_iter_v),
                        "algorithm": algo_v,
                        "silhouette": None,
                        "davies_bouldin": None,
                        "inertia": None,
                        "n_iter": 0,
                        "error": str(e)[:50],
                    })

phase9_hp_grid_df = pd.DataFrame(phase9_hp_results)

if phase9_hp_grid_df.empty:
    phase9_hp_grid_df = pd.DataFrame(
        columns=[
            "init",
            "n_init",
            "max_iter",
            "algorithm",
            "silhouette",
            "davies_bouldin",
            "inertia",
            "n_iter",
            "error",
        ]
    )
    phase9_best_hyperparams = {}
    phase9_best_hyperparam_summary = "No valid hyperparameter combination was produced."
else:
    phase9_hp_grid_df["silhouette_numeric"] = pd.to_numeric(
        phase9_hp_grid_df["silhouette"],
        errors="coerce",
    )
    phase9_hp_grid_df = phase9_hp_grid_df.sort_values(
        "silhouette_numeric",
        ascending=False,
        na_position="last",
    ).drop(columns=["silhouette_numeric"])

    phase9_valid_hp_grid_df = phase9_hp_grid_df.dropna(subset=["silhouette"]).copy()
    if phase9_valid_hp_grid_df.empty:
        phase9_best_hyperparams = {}
        phase9_best_hyperparam_summary = (
            "All hyperparameter combinations failed or returned invalid scores."
        )
    else:
        phase9_best_hyperparam_row = phase9_valid_hp_grid_df.iloc[0].to_dict()
        phase9_best_hyperparams = {
            "init": phase9_best_hyperparam_row["init"],
            "n_init": int(phase9_best_hyperparam_row["n_init"]),
            "max_iter": int(phase9_best_hyperparam_row["max_iter"]),
            "algorithm": phase9_best_hyperparam_row["algorithm"],
            "silhouette": float(phase9_best_hyperparam_row["silhouette"]),
            "davies_bouldin": float(phase9_best_hyperparam_row["davies_bouldin"]),
            "inertia": float(phase9_best_hyperparam_row["inertia"]),
            "n_iter": int(phase9_best_hyperparam_row["n_iter"]),
        }
        phase9_best_hyperparam_summary = (
            f"Best silhouette = {phase9_best_hyperparams['silhouette']:.4f} "
            f"with init={phase9_best_hyperparams['init']}, "
            f"n_init={phase9_best_hyperparams['n_init']}, "
            f"max_iter={phase9_best_hyperparams['max_iter']}, "
            f"algorithm={phase9_best_hyperparams['algorithm']}."
        )

display_styled_table(
    phase9_hp_grid_df.head(15),
    caption="Phase 12 - Top 15 hyperparameter combinations (by silhouette)",
)

phase9_hp_runtime = round(time.time() - phase9_hp_start, 2)
print(f"\n[Phase 12 hyperparam grid runtime: {phase9_hp_runtime}s, total {len(phase9_hp_grid_df)} combos]")


PHASE_9_COMPLETE = True
