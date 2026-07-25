required_phase19_objects = [
    "PHASE_10_COMPLETE",
    "FINAL_K",
    "X_train_processed",
    "X_train_pca",
    "phase9_k_values",
    "phase9_k_search_results_df",
    "phase9_cluster_distribution_df",
    "kmeans_search_labels",
    "phase10_selection_score_df",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
    "LOG_DIR",
]

missing_phase19_objects = [
    name for name in required_phase19_objects
    if name not in globals()
]

assert len(missing_phase19_objects) == 0, (
    "Phase 17 requires Phase 12 K-Means search outputs, Phase 13 FINAL_K selection outputs, "
    "and Phase 16 statistical significance outputs. "
    f"Missing objects: {missing_phase19_objects}. "
    "Run Phase 1 to Phase 16 first using exec(..., globals()) or use %run -i."
)

assert PHASE_10_COMPLETE, "Phase 13 must be complete before Phase 17."

phase19_has_phase18_complete = bool(
    globals().get("PHASE_18_COMPLETE", False)
    or globals().get("PHASE_9_7_COMPLETE", False)
)

assert phase19_has_phase18_complete, (
    "Phase 17 requires Phase 16 to be complete. "
    "Expected PHASE_18_COMPLETE=True or legacy PHASE_9_7_COMPLETE=True."
)

from IPython.display import Markdown, display

try:
    phase_log
    phase19_logging_available = True
except NameError:
    try:
        import phase_log
        phase19_logging_available = True
    except Exception:
        phase_log = None
        phase19_logging_available = False


phase19_start = time.time()

assert isinstance(phase9_k_search_results_df, pd.DataFrame), (
    "phase9_k_search_results_df must be a pandas DataFrame."
)
assert isinstance(phase9_cluster_distribution_df, pd.DataFrame), (
    "phase9_cluster_distribution_df must be a pandas DataFrame."
)
assert isinstance(phase10_selection_score_df, pd.DataFrame), (
    "phase10_selection_score_df must be a pandas DataFrame."
)
assert isinstance(X_train_pca, np.ndarray), "X_train_pca must be a numpy array."

assert len(phase9_k_search_results_df) > 0, "phase9_k_search_results_df is empty."
assert len(phase9_cluster_distribution_df) > 0, "phase9_cluster_distribution_df is empty."
assert X_train_pca.shape[0] == X_train_processed.shape[0], (
    "X_train_pca rows do not match X_train_processed."
)

FINAL_K = int(FINAL_K)

phase19_k_values = sorted([
    int(k)
    for k in phase9_k_values
    if int(k) in kmeans_search_labels
])

assert len(phase19_k_values) > 0, "No K values with labels are available."
assert FINAL_K in phase19_k_values, (
    f"FINAL_K={FINAL_K} is not available in searched K values: {phase19_k_values}."
)


def phase19_style(key, default):
    return STYLE[key] if isinstance(STYLE, dict) and key in STYLE else default


phase19_palette = globals().get(
    "CLUSTER_PALETTE",
    [
        "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B",
        "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF", "#4E79A7", "#F28E2B",
    ],
)


print("=" * 70)
print("PHASE 17 — K Evolution Visualization")
print("=" * 70)
print(f"FINAL_K: {FINAL_K}")
print(f"K values: {phase19_k_values}")
print()

phase19_metrics_df = phase9_k_search_results_df.copy()

if "fit_time_seconds" not in phase19_metrics_df.columns:
    if "fit_time_ms" in phase19_metrics_df.columns:
        phase19_metrics_df["fit_time_seconds"] = (
            phase19_metrics_df["fit_time_ms"] / 1000
        ).round(4)
    else:
        phase19_metrics_df["fit_time_seconds"] = np.nan

if "inertia_drop_percent" not in phase19_metrics_df.columns:
    phase19_metrics_df["inertia_drop_percent"] = (
        (
            phase19_metrics_df["inertia"].shift(1)
            - phase19_metrics_df["inertia"]
        )
        / phase19_metrics_df["inertia"].shift(1)
        * 100
    ).round(4)

phase19_metrics_df["is_selected_final_k"] = (
    phase19_metrics_df["k"].astype(int) == FINAL_K
)

phase19_metrics_df["k_stage_interpretation"] = phase19_metrics_df["k"].apply(
    lambda k: (
        "Too simple, may merge different customer behaviors"
        if int(k) < FINAL_K
        else (
            "Selected balance between metric quality and business interpretability"
            if int(k) == FINAL_K
            else "More granular, but may fragment customer segments"
        )
    )
)

phase19_distribution_df = phase9_cluster_distribution_df.copy()

phase19_distribution_df["is_selected_final_k"] = (
    phase19_distribution_df["k"].astype(int) == FINAL_K
)

phase19_distribution_summary_df = (
    phase19_distribution_df
    .groupby("k", as_index=False)
    .agg(
        observed_clusters=("cluster", "nunique"),
        min_cluster_percent=("percent", "min"),
        max_cluster_percent=("percent", "max"),
        mean_cluster_percent=("percent", "mean"),
        std_cluster_percent=("percent", "std"),
        min_cluster_size=("customers", "min"),
        max_cluster_size=("customers", "max"),
        total_customers=("customers", "sum"),
    )
)

phase19_distribution_summary_df["cluster_percent_range"] = (
    phase19_distribution_summary_df["max_cluster_percent"]
    - phase19_distribution_summary_df["min_cluster_percent"]
).round(4)

phase19_distribution_summary_df["is_selected_final_k"] = (
    phase19_distribution_summary_df["k"].astype(int) == FINAL_K
)

phase19_fragmentation_rows = []

for k in phase19_k_values:
    current_distribution = phase19_distribution_df[
        phase19_distribution_df["k"].astype(int) == int(k)
    ].copy()

    if len(current_distribution) == 0:
        continue

    small_cluster_count_3pct = int((current_distribution["percent"] < 3).sum())
    small_cluster_count_5pct = int((current_distribution["percent"] < 5).sum())

    phase19_fragmentation_rows.append(
        {
            "k": int(k),
            "observed_clusters": int(current_distribution["cluster"].nunique()),
            "small_cluster_count_under_3pct": small_cluster_count_3pct,
            "small_cluster_count_under_5pct": small_cluster_count_5pct,
            "smallest_cluster_percent": round(float(current_distribution["percent"].min()), 4),
            "largest_cluster_percent": round(float(current_distribution["percent"].max()), 4),
            "fragmentation_risk": (
                "High"
                if small_cluster_count_3pct > 0
                else (
                    "Medium"
                    if small_cluster_count_5pct > 0
                    else "Low"
                )
            ),
            "is_selected_final_k": bool(int(k) == FINAL_K),
        }
    )

phase19_fragmentation_df = pd.DataFrame(phase19_fragmentation_rows)

phase19_final_k_distribution_df = (
    phase19_distribution_df[
        phase19_distribution_df["k"].astype(int) == FINAL_K
    ]
    .copy()
    .sort_values("cluster")
    .reset_index(drop=True)
)

phase19_selected_k_neighbors = sorted(
    list(
        set(
            [
                min(phase19_k_values),
                max(phase19_k_values),
                FINAL_K,
                max(min(phase19_k_values), FINAL_K - 1),
                min(max(phase19_k_values), FINAL_K + 1),
            ]
        )
    )
)

if "phase10_top_candidates_df" in globals() and isinstance(phase10_top_candidates_df, pd.DataFrame):
    if "k" in phase10_top_candidates_df.columns:
        top_candidate_k_values = (
            phase10_top_candidates_df["k"]
            .dropna()
            .astype(int)
            .head(3)
            .tolist()
        )

        phase19_selected_k_neighbors = sorted(
            list(
                set(
                    phase19_selected_k_neighbors
                    + [
                        k
                        for k in top_candidate_k_values
                        if k in phase19_k_values
                    ]
                )
            )
        )

phase19_selected_k_neighbors = [
    k
    for k in phase19_selected_k_neighbors
    if k in kmeans_search_labels
]

phase19_projection_summary_rows = []

for k in phase19_selected_k_neighbors:
    labels = np.asarray(kmeans_search_labels[k], dtype=int)
    unique_labels, counts = np.unique(labels, return_counts=True)

    phase19_projection_summary_rows.append(
        {
            "k": int(k),
            "observed_clusters": int(len(unique_labels)),
            "min_cluster_size": int(counts.min()),
            "max_cluster_size": int(counts.max()),
            "min_cluster_percent": round(float(counts.min() / len(labels) * 100), 4),
            "max_cluster_percent": round(float(counts.max() / len(labels) * 100), 4),
            "is_selected_final_k": bool(k == FINAL_K),
            "visual_interpretation": (
                "Selected solution"
                if k == FINAL_K
                else (
                    "Lower K baseline"
                    if k < FINAL_K
                    else "Higher K comparison"
                )
            ),
        }
    )

phase19_projection_summary_df = pd.DataFrame(phase19_projection_summary_rows)

phase19_evolution_decision_df = pd.DataFrame(
    [
        {
            "decision_item": "Selected FINAL_K",
            "value": FINAL_K,
            "explanation": "Final K selected from Phase 13.",
        },
        {
            "decision_item": "K values visualized in PCA",
            "value": ", ".join([str(k) for k in phase19_selected_k_neighbors]),
            "explanation": "Includes low-K baseline, selected K, high-K comparison, and top candidate K values.",
        },
        {
            "decision_item": "Main visualization purpose",
            "value": "K-evolution comparison",
            "explanation": "Shows how customer segments become more granular as K increases.",
        },
        {
            "decision_item": "Final K interpretation",
            "value": "Balanced segmentation",
            "explanation": "Selected K is treated as the best compromise between separation, balance, and business usability.",
        },
        {
            "decision_item": "Next phase",
            "value": "Train final K-Means model",
            "explanation": "Phase 18 will build the final model using FINAL_K.",
        },
    ]
)

phase19_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 16 completed before Phase 17",
            "value": bool(phase19_has_phase18_complete),
            "critical": True,
        },
        {
            "check": "FINAL_K exists in searched K values",
            "value": bool(FINAL_K in phase19_k_values),
            "critical": True,
        },
        {
            "check": "K search labels are available",
            "value": bool(len(kmeans_search_labels) > 0),
            "critical": True,
        },
        {
            "check": "Every selected visualization K has labels",
            "value": bool(all(k in kmeans_search_labels for k in phase19_selected_k_neighbors)),
            "critical": True,
        },
        {
            "check": "PCA coordinates match training rows",
            "value": bool(X_train_pca.shape[0] == X_train_processed.shape[0]),
            "critical": True,
        },
        {
            "check": "Selected FINAL_K distribution is available",
            "value": bool(len(phase19_final_k_distribution_df) == FINAL_K),
            "critical": True,
        },
        {
            "check": "K-evolution metrics table is available",
            "value": bool(len(phase19_metrics_df) >= len(phase19_k_values)),
            "critical": True,
        },
        {
            "check": "Phase 17 is visualization only and does not refit final model",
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

assert phase19_critical_ok, (
    "Phase 17 critical quality checks failed. "
    "Inspect phase19_failed_quality_check_df."
)

if len(phase19_failed_quality_check_df) > 0:
    display_styled_table(
        phase19_failed_quality_check_df,
        caption="Phase 17 — Failed Quality Checks",
    )

display_styled_table(
    phase19_evolution_decision_df,
    caption="Phase 17 — K-Evolution Decision Summary",
)

display_styled_table(
    phase19_metrics_df,
    caption="Phase 17 — K-Evolution Metrics Table",
)

display_styled_table(
    phase19_distribution_summary_df,
    caption="Phase 17 — Cluster Balance Evolution By K",
)

display_styled_table(
    phase19_fragmentation_df,
    caption="Phase 17 — Fragmentation Risk By K",
)

display_styled_table(
    phase19_projection_summary_df,
    caption="Phase 17 — PCA Projection K Panels",
)

display_styled_table(
    phase19_final_k_distribution_df,
    caption="Phase 17 — Selected FINAL_K Distribution",
)

display_styled_table(
    phase19_quality_check_df,
    caption="Phase 17 — Quality Checks Summary",
)

display_styled_table(
    phase19_distribution_df,
    caption="Phase 17 — Cluster Distribution Per K",
)

fig, axes = plt.subplots(4, 1, figsize=(12, 22))

axes[0].plot(
    phase19_metrics_df["k"],
    phase19_metrics_df["inertia"],
    marker="o",
    linewidth=2,
    color=phase19_style("blue", "#0B3D91"),
)

axes[0].axvline(
    FINAL_K,
    color=phase19_style("red", "#D95F02"),
    linestyle="--",
    linewidth=2,
    label=f"FINAL_K = {FINAL_K}",
)

axes[0].set_title("K Evolution — Inertia", fontweight="bold")
axes[0].set_xlabel("Number of clusters K")
axes[0].set_ylabel("Inertia")
axes[0].legend()
axes[0].grid(alpha=0.25)


axes[1].plot(
    phase19_metrics_df["k"],
    phase19_metrics_df["silhouette_score"],
    marker="o",
    linewidth=2,
    color=phase19_style("green", "#1B9E77"),
)

axes[1].axvline(
    FINAL_K,
    color=phase19_style("red", "#D95F02"),
    linestyle="--",
    linewidth=2,
    label=f"FINAL_K = {FINAL_K}",
)

axes[1].set_title("K Evolution — Silhouette Score", fontweight="bold")
axes[1].set_xlabel("Number of clusters K")
axes[1].set_ylabel("Silhouette score")
axes[1].legend()
axes[1].grid(alpha=0.25)


axes[2].plot(
    phase19_metrics_df["k"],
    phase19_metrics_df["davies_bouldin_score"],
    marker="o",
    linewidth=2,
    color=phase19_style("purple", "#7570B3"),
)

axes[2].axvline(
    FINAL_K,
    color=phase19_style("red", "#D95F02"),
    linestyle="--",
    linewidth=2,
    label=f"FINAL_K = {FINAL_K}",
)

axes[2].set_title("K Evolution — Davies-Bouldin Score", fontweight="bold")
axes[2].set_xlabel("Number of clusters K")
axes[2].set_ylabel("Davies-Bouldin score")
axes[2].legend()
axes[2].grid(alpha=0.25)


axes[3].plot(
    phase19_metrics_df["k"],
    phase19_metrics_df["balance_ratio"],
    marker="o",
    linewidth=2,
    color=phase19_style("yellow", "#F6C85F"),
)

axes[3].axvline(
    FINAL_K,
    color=phase19_style("red", "#D95F02"),
    linestyle="--",
    linewidth=2,
    label=f"FINAL_K = {FINAL_K}",
)

axes[3].set_title("K Evolution — Cluster Balance Ratio", fontweight="bold")
axes[3].set_xlabel("Number of clusters K")
axes[3].set_ylabel("Balance ratio")
axes[3].legend()
axes[3].grid(alpha=0.25)

plt.tight_layout()
save_current_figure("phase19_k_evolution_core_metrics.png")
plt.show()

fig, axes = plt.subplots(3, 1, figsize=(12, 18))

axes[0].plot(
    phase19_distribution_summary_df["k"],
    phase19_distribution_summary_df["min_cluster_percent"],
    marker="o",
    linewidth=2,
    color=phase19_style("green", "#1B9E77"),
    label="Smallest cluster %",
)

axes[0].plot(
    phase19_distribution_summary_df["k"],
    phase19_distribution_summary_df["max_cluster_percent"],
    marker="o",
    linewidth=2,
    color=phase19_style("red", "#D95F02"),
    label="Largest cluster %",
)

axes[0].axvline(
    FINAL_K,
    color=phase19_style("blue", "#0B3D91"),
    linestyle="--",
    linewidth=2,
    label=f"FINAL_K = {FINAL_K}",
)

axes[0].set_title("K Evolution — Smallest vs Largest Cluster Percent", fontweight="bold")
axes[0].set_xlabel("Number of clusters K")
axes[0].set_ylabel("Customer percent")
axes[0].legend()
axes[0].grid(alpha=0.25)


axes[1].plot(
    phase19_distribution_summary_df["k"],
    phase19_distribution_summary_df["cluster_percent_range"],
    marker="o",
    linewidth=2,
    color=phase19_style("purple", "#7570B3"),
)

axes[1].axvline(
    FINAL_K,
    color=phase19_style("red", "#D95F02"),
    linestyle="--",
    linewidth=2,
    label=f"FINAL_K = {FINAL_K}",
)

axes[1].set_title("K Evolution — Cluster Percent Range", fontweight="bold")
axes[1].set_xlabel("Number of clusters K")
axes[1].set_ylabel("Largest % - Smallest %")
axes[1].legend()
axes[1].grid(alpha=0.25)


phase19_fragmentation_x_labels = phase19_fragmentation_df["k"].astype(str).tolist()

axes[2].bar(
    phase19_fragmentation_x_labels,
    phase19_fragmentation_df["small_cluster_count_under_5pct"],
    color=phase19_style("yellow", "#F6C85F"),
    alpha=0.86,
)

if str(FINAL_K) in phase19_fragmentation_x_labels:
    axes[2].axvline(
        phase19_fragmentation_x_labels.index(str(FINAL_K)),
        color=phase19_style("red", "#D95F02"),
        linestyle="--",
        linewidth=2,
        label=f"FINAL_K = {FINAL_K}",
    )

axes[2].set_title("K Evolution — Number Of Small Clusters Under 5%", fontweight="bold")
axes[2].set_xlabel("Number of clusters K")
axes[2].set_ylabel("Small cluster count")
axes[2].legend()
axes[2].grid(axis="y", alpha=0.25)

for idx, value in enumerate(phase19_fragmentation_df["small_cluster_count_under_5pct"].values):
    axes[2].text(
        idx,
        value,
        f"{int(value)}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

plt.tight_layout()
save_current_figure("phase19_k_evolution_cluster_balance.png")
plt.show()

fig, ax = plt.subplots(figsize=(13, 7))

for cluster_label in sorted(phase19_distribution_df["cluster"].unique()):
    cluster_plot_df = phase19_distribution_df[
        phase19_distribution_df["cluster"] == cluster_label
    ].copy()

    ax.plot(
        cluster_plot_df["k"],
        cluster_plot_df["percent"],
        marker="o",
        linewidth=1.7,
        label=f"Cluster {cluster_label}",
    )

ax.axvline(
    FINAL_K,
    color=phase19_style("red", "#D95F02"),
    linestyle="--",
    linewidth=2,
    label=f"FINAL_K = {FINAL_K}",
)

ax.set_title("K Evolution — Cluster Size Percent Across K", fontweight="bold")
ax.set_xlabel("Number of clusters K")
ax.set_ylabel("Customer percent")
ax.grid(alpha=0.25)
ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    borderaxespad=0,
)

plt.tight_layout()
save_current_figure("phase19_cluster_percent_evolution_across_k.png")
plt.show()

phase19_n_panels = len(phase19_selected_k_neighbors)

fig, axes = plt.subplots(
    phase19_n_panels,
    1,
    figsize=(12, max(6, 5.5 * phase19_n_panels)),
)

if phase19_n_panels == 1:
    axes = [axes]

for ax, k in zip(axes, phase19_selected_k_neighbors):
    labels = np.asarray(kmeans_search_labels[k], dtype=int)

    for cluster_label in sorted(np.unique(labels)):
        mask = labels == cluster_label

        ax.scatter(
            X_train_pca[mask, 0],
            X_train_pca[mask, 1],
            s=24,
            alpha=0.72,
            linewidths=0,
            color=phase19_palette[int(cluster_label) % len(phase19_palette)],
            label=f"Cluster {cluster_label}",
        )

    title_suffix = " — SELECTED FINAL_K" if int(k) == FINAL_K else ""

    ax.set_title(
        f"K-Means PCA Projection — K = {k}{title_suffix}",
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
save_current_figure("phase19_k_evolution_pca_projection_panels.png")
plt.show()

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(
    phase19_final_k_distribution_df["cluster"].astype(str),
    phase19_final_k_distribution_df["percent"],
    color=[
        phase19_palette[int(cluster) % len(phase19_palette)]
        for cluster in phase19_final_k_distribution_df["cluster"]
    ],
    alpha=0.86,
)

ax.set_title(
    f"Selected FINAL_K = {FINAL_K} Cluster Distribution",
    fontweight="bold",
)
ax.set_xlabel("Cluster")
ax.set_ylabel("Customer percent")
ax.grid(axis="y", alpha=0.25)

for idx, value in enumerate(phase19_final_k_distribution_df["percent"].values):
    ax.text(
        idx,
        value,
        f"{value:.2f}%",
        ha="center",
        va="bottom",
        fontsize=10,
    )

plt.tight_layout()
save_current_figure("phase19_selected_final_k_distribution.png")
plt.show()

phase19_metrics_path = LOG_DIR / "phase19_k_evolution_metrics.csv"
phase19_distribution_summary_path = LOG_DIR / "phase19_k_evolution_distribution_summary.csv"
phase19_fragmentation_path = LOG_DIR / "phase19_fragmentation_risk.csv"
phase19_projection_summary_path = LOG_DIR / "phase19_projection_summary.csv"
phase19_decision_path = LOG_DIR / "phase19_evolution_decision_summary.csv"

phase19_metrics_df.to_csv(phase19_metrics_path, index=False)
phase19_distribution_summary_df.to_csv(phase19_distribution_summary_path, index=False)
phase19_fragmentation_df.to_csv(phase19_fragmentation_path, index=False)
phase19_projection_summary_df.to_csv(phase19_projection_summary_path, index=False)
phase19_evolution_decision_df.to_csv(phase19_decision_path, index=False)

phase19_final_fragmentation_count = 0

if not phase19_fragmentation_df.empty:
    final_fragmentation_rows = phase19_fragmentation_df[
        phase19_fragmentation_df["k"].astype(int) == FINAL_K
    ]

    if len(final_fragmentation_rows) > 0:
        phase19_final_fragmentation_count = int(
            final_fragmentation_rows["small_cluster_count_under_5pct"].iloc[0]
        )

display(
    Markdown(
        f"""
### Phase 17 — K Evolution Summary

- **FINAL_K**: `{FINAL_K}`
- **K values evaluated**: `{phase19_k_values}`
- **PCA panels visualized**: `{phase19_selected_k_neighbors}`
- **Small clusters under 5% at FINAL_K**: `{phase19_final_fragmentation_count}`

Phase này dùng để trực quan hóa quá trình thay đổi của K.  
K nhỏ hơn FINAL_K thường có xu hướng gộp nhiều hành vi khách hàng vào cùng một cụm.  
K lớn hơn FINAL_K có thể tạo segmentation chi tiết hơn nhưng dễ làm cụm bị phân mảnh.

**Kết luận:** FINAL_K = `{FINAL_K}` được giữ làm lựa chọn cân bằng giữa metric, độ ổn định cụm và khả năng diễn giải kinh doanh.
"""
    )
)

if phase19_logging_available:
    phase19_log_md, phase19_log_json = phase_log.write_phase_log(
        phase_id="phase_17",
        hypothesis=(
            f"At FINAL_K={FINAL_K}, K-Means should provide a balanced segmentation. "
            "K smaller than FINAL_K may merge different customer behaviors, while K larger than FINAL_K "
            "may fragment customer segments into small clusters."
        ),
        configuration={
            "phase14_input": "phase9_k_search_results_df + kmeans_search_labels + phase9_cluster_distribution_df",
            "phase15_input": "FINAL_K + phase10_selection_score_df",
            "fragmentation_rule": "Cluster size < 5% of training samples is treated as small/fragmented",
            "visualized_k_values": phase19_selected_k_neighbors,
            "decision_factors": [
                "inertia",
                "silhouette_score",
                "davies_bouldin_score",
                "balance_ratio",
                "cluster size distribution",
                "fragmentation risk",
                "PCA projection",
            ],
        },
        data_setup={
            "input_k_range": phase19_k_values,
            "selected_final_k": FINAL_K,
            "input_matrix": "X_train_processed",
            "pca_matrix": "X_train_pca",
        },
        result={
            "selected_final_k_distribution": (
                phase19_final_k_distribution_df[
                    ["cluster", "customers", "percent"]
                ].to_dict("records")
            ),
            "k_evolution_decision": phase19_evolution_decision_df.to_dict("records"),
            "fragmentation_risk_for_final_k": phase19_final_fragmentation_count,
            "csv_logs_saved": [
                "phase19_k_evolution_metrics.csv",
                "phase19_k_evolution_distribution_summary.csv",
                "phase19_fragmentation_risk.csv",
                "phase19_projection_summary.csv",
                "phase19_evolution_decision_summary.csv",
            ],
            "plots_saved": [
                "phase19_k_evolution_core_metrics.png",
                "phase19_k_evolution_cluster_balance.png",
                "phase19_cluster_percent_evolution_across_k.png",
                "phase19_k_evolution_pca_projection_panels.png",
                "phase19_selected_final_k_distribution.png",
            ],
        },
        conclusion=(
            f"K-Evolution visualization supports FINAL_K={FINAL_K} as a balanced choice. "
            f"At FINAL_K, there are {phase19_final_fragmentation_count} clusters under 5% of training samples."
        ),
        insights=[
            f"At K={FINAL_K}, small clusters under 5% = {phase19_final_fragmentation_count}.",
            "Lower K values are useful as baseline but may merge distinct customer behaviors.",
            "Higher K values create more granular clusters but may increase fragmentation risk.",
            "K evolution should be interpreted together with Phase 13 selection score, Phase 14 bias-variance, Phase 15 stability, and Phase 16 statistical evidence.",
        ],
    )

    display(
        Markdown(
            f"""
### Phase 17 log files

- `{phase19_log_md.name}`
- `{phase19_log_json.name}`
"""
        )
    )
else:
    phase19_log_md = None
    phase19_log_json = None

    display(
        Markdown(
            """
### Phase 17 log

Không ghi phase log vì module `phase_log` chưa được import hoặc chưa khả dụng.
"""
        )
    )


phase19_runtime = round(time.time() - phase19_start, 2)

phase19_runtime_df = pd.DataFrame(
    [
        {
            "phase": "Phase 17",
            "runtime_seconds": phase19_runtime,
            "status": "Complete",
        }
    ]
)

display_styled_table(
    phase19_runtime_df,
    caption="Phase 17 — Runtime Summary",
)

phase11_start = phase19_start
phase11_k_values = phase19_k_values
phase11_metrics_df = phase19_metrics_df
phase11_distribution_df = phase19_distribution_df
phase11_distribution_summary_df = phase19_distribution_summary_df
phase11_selected_k_neighbors = phase19_selected_k_neighbors
phase11_projection_summary_df = phase19_projection_summary_df
phase11_fragmentation_df = phase19_fragmentation_df
phase11_final_k_distribution_df = phase19_final_k_distribution_df
phase11_evolution_decision_df = phase19_evolution_decision_df
phase11_quality_check_df = phase19_quality_check_df
phase11_failed_quality_check_df = phase19_failed_quality_check_df
phase11_metrics_path = phase19_metrics_path
phase11_distribution_summary_path = phase19_distribution_summary_path
phase11_fragmentation_path = phase19_fragmentation_path
phase11_projection_summary_path = phase19_projection_summary_path
phase11_decision_path = phase19_decision_path
phase11_log_md = phase19_log_md
phase11_log_json = phase19_log_json
phase11_runtime = phase19_runtime

PHASE_19_COMPLETE = True

PHASE_11_COMPLETE = True

print(f"\nPhase 17 loaded successfully.")
print(f"[Phase 17 runtime: {phase19_runtime}s]")
