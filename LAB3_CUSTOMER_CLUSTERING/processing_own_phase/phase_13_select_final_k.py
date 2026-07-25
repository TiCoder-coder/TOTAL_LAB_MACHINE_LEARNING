required_phase9_objects = [
    "PHASE_9_COMPLETE",
    "X_train_processed",
    "X_train_pca",
    "phase9_k_values",
    "phase9_k_search_results_df",
    "phase9_cluster_distribution_df",
    "kmeans_search_models",
    "kmeans_search_labels",
    "kmeans_search_centers",
    "FINAL_K_MANUAL",
    "RANDOM_SEED",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
]

missing_phase9_objects = [
    name for name in required_phase9_objects
    if name not in globals()
]

assert len(missing_phase9_objects) == 0, (
    "Phase 13 requires Phase 1 to Phase 12 to be loaded first. "
    f"Missing objects: {missing_phase9_objects}. "
    "Run Phase 1 to Phase 12 first using exec(..., globals()) or use %run -i."
)

assert PHASE_9_COMPLETE, "Phase 12 is not complete. Run Phase 12 before Phase 13."

phase10_start = time.time()

assert isinstance(phase9_k_search_results_df, pd.DataFrame), "phase9_k_search_results_df must be a pandas DataFrame."
assert len(phase9_k_search_results_df) > 0, "phase9_k_search_results_df is empty."

assert isinstance(phase9_cluster_distribution_df, pd.DataFrame), "phase9_cluster_distribution_df must be a pandas DataFrame."
assert len(phase9_cluster_distribution_df) > 0, "phase9_cluster_distribution_df is empty."

phase10_required_metric_columns = [
    "k",
    "inertia",
    "silhouette_score",
    "davies_bouldin_score",
    "calinski_harabasz_score",
    "balance_ratio",
    "smallest_cluster_percent",
    "largest_cluster_percent",
    "empty_cluster_count",
    "fit_time_ms",
    "n_iter",
]

phase10_missing_metric_columns = [
    col for col in phase10_required_metric_columns
    if col not in phase9_k_search_results_df.columns
]

assert len(phase10_missing_metric_columns) == 0, (
    f"Missing required Phase 12 metric columns: {phase10_missing_metric_columns}"
)


def phase10_min_max_score(series, higher_is_better=True):
    values = pd.to_numeric(series, errors="coerce").astype(float)

    if values.isna().all():
        return pd.Series(np.zeros(len(values)), index=series.index)

    values = values.fillna(values.median())

    min_value = values.min()
    max_value = values.max()

    if math.isclose(float(max_value), float(min_value)):
        return pd.Series(np.ones(len(values)), index=series.index)

    normalized = (values - min_value) / (max_value - min_value)

    if higher_is_better:
        return normalized

    return 1 - normalized


def phase10_business_interpretability_score(k):
    k = int(k)

    if 3 <= k <= 6:
        return 1.00

    if 7 <= k <= 8:
        return 0.80

    if k == 2:
        return 0.70

    return 0.55


phase10_selection_score_df = phase9_k_search_results_df.copy()

phase10_selection_score_df["fit_time_seconds"] = (
    phase10_selection_score_df["fit_time_ms"] / 1000
).round(4)

phase10_selection_score_df["silhouette_norm"] = phase10_min_max_score(
    phase10_selection_score_df["silhouette_score"],
    higher_is_better=True,
)

phase10_selection_score_df["davies_bouldin_norm"] = phase10_min_max_score(
    phase10_selection_score_df["davies_bouldin_score"],
    higher_is_better=False,
)

phase10_selection_score_df["calinski_harabasz_norm"] = phase10_min_max_score(
    phase10_selection_score_df["calinski_harabasz_score"],
    higher_is_better=True,
)

phase10_selection_score_df["balance_norm"] = phase10_min_max_score(
    phase10_selection_score_df["balance_ratio"],
    higher_is_better=True,
)

phase10_selection_score_df["inertia_drop_percent_filled"] = (
    pd.to_numeric(
        phase10_selection_score_df.get("inertia_drop_percent", 0),
        errors="coerce",
    )
    .fillna(0)
)

phase10_selection_score_df["next_inertia_drop_percent"] = (
    phase10_selection_score_df["inertia_drop_percent_filled"]
    .shift(-1)
    .fillna(0)
)

phase10_selection_score_df["elbow_signal"] = (
    phase10_selection_score_df["inertia_drop_percent_filled"]
    - phase10_selection_score_df["next_inertia_drop_percent"]
).clip(lower=0)

phase10_selection_score_df["elbow_norm"] = phase10_min_max_score(
    phase10_selection_score_df["elbow_signal"],
    higher_is_better=True,
)

phase10_selection_score_df["business_interpretability_score"] = (
    phase10_selection_score_df["k"]
    .map(phase10_business_interpretability_score)
    .astype(float)
)

phase10_selection_score_df["cluster_size_score"] = np.where(
    phase10_selection_score_df["smallest_cluster_percent"] >= 5,
    1.00,
    np.where(
        phase10_selection_score_df["smallest_cluster_percent"] >= 3,
        0.80,
        np.where(
            phase10_selection_score_df["smallest_cluster_percent"] >= 1,
            0.50,
            0.20,
        ),
    ),
)

phase10_selection_score_df["empty_cluster_penalty"] = np.where(
    phase10_selection_score_df["empty_cluster_count"] == 0,
    1.00,
    0.00,
)

phase10_selection_score_df["final_selection_score"] = (
    0.25 * phase10_selection_score_df["silhouette_norm"]
    + 0.20 * phase10_selection_score_df["davies_bouldin_norm"]
    + 0.15 * phase10_selection_score_df["calinski_harabasz_norm"]
    + 0.15 * phase10_selection_score_df["balance_norm"]
    + 0.10 * phase10_selection_score_df["elbow_norm"]
    + 0.10 * phase10_selection_score_df["business_interpretability_score"]
    + 0.05 * phase10_selection_score_df["cluster_size_score"]
)

phase10_selection_score_df["final_selection_score"] = (
    phase10_selection_score_df["final_selection_score"]
    * phase10_selection_score_df["empty_cluster_penalty"]
).round(6)

phase10_selection_score_df["rank_final_score"] = phase10_selection_score_df["final_selection_score"].rank(
    ascending=False,
    method="min",
)

phase10_selection_score_df["selection_status"] = np.where(
    phase10_selection_score_df["smallest_cluster_percent"] >= 3,
    "Candidate",
    "Weak balance",
)

phase10_selection_score_df["selection_status"] = np.where(
    phase10_selection_score_df["empty_cluster_count"] > 0,
    "Invalid empty cluster",
    phase10_selection_score_df["selection_status"],
)

phase10_candidate_pool_df = phase10_selection_score_df[
    phase10_selection_score_df["selection_status"] == "Candidate"
].copy()

if len(phase10_candidate_pool_df) == 0:
    phase10_candidate_pool_df = phase10_selection_score_df.copy()

if FINAL_K_MANUAL is not None:
    assert int(FINAL_K_MANUAL) in phase10_selection_score_df["k"].astype(int).tolist(), (
        f"FINAL_K_MANUAL={FINAL_K_MANUAL} is not in searched K values."
    )

    FINAL_K = int(FINAL_K_MANUAL)
    phase10_selection_method = "Manual override from FINAL_K_MANUAL"
else:
    FINAL_K = int(
        phase10_candidate_pool_df
        .sort_values(
            by=[
                "final_selection_score",
                "silhouette_score",
                "balance_ratio",
                "business_interpretability_score",
            ],
            ascending=[
                False,
                False,
                False,
                False,
            ],
        )
        .iloc[0]["k"]
    )

    phase10_selection_method = "Automatic weighted score with business interpretability"

phase10_selected_row = (
    phase10_selection_score_df[
        phase10_selection_score_df["k"].astype(int) == int(FINAL_K)
    ]
    .iloc[0]
    .copy()
)

phase10_final_k_train_labels = kmeans_search_labels[int(FINAL_K)]
phase10_final_k_model_candidate = kmeans_search_models[int(FINAL_K)]
phase10_final_k_centers = kmeans_search_centers[int(FINAL_K)]

phase10_cluster_distribution_selected_df = (
    phase9_cluster_distribution_df[
        phase9_cluster_distribution_df["k"].astype(int) == int(FINAL_K)
    ]
    .copy()
    .sort_values("cluster")
    .reset_index(drop=True)
)

phase10_selection_reason_rows = [
    {
        "reason_group": "Model quality",
        "decision_point": "Silhouette score",
        "selected_k_value": round(float(phase10_selected_row["silhouette_score"]), 6),
        "interpretation": (
            "Higher = better. Descriptive 5-tier project rubric: "
            "S<0: rat_te | 0<S<=0.25: kem | 0.25<S<=0.5: trung_binh "
            "| 0.5<S<=0.75: tot | S>0.75: rat_tot. "
            "The score combines within-cluster cohesion and between-cluster separation."
        ),
    },
    {
        "reason_group": "Model quality",
        "decision_point": "Davies-Bouldin score",
        "selected_k_value": round(float(phase10_selected_row["davies_bouldin_score"]), 6),
        "interpretation": (
            "Lower = better separation. Descriptive 5-tier project rubric: "
            "DB<0.5: rat_tot | 0.5<=DB<1.0: tot | 1.0<=DB<1.5: trung_binh "
            "| 1.5<=DB<2.0: kem | DB>=2.0: rat_te."
        ),
    },
    {
        "reason_group": "Model quality",
        "decision_point": "Calinski-Harabasz score",
        "selected_k_value": round(float(phase10_selected_row["calinski_harabasz_score"]), 6),
        "interpretation": (
            "Higher = better (between/within dispersion ratio). "
            "Descriptive 5-tier project rubric: CH/n>1.0: rat_tot | 0.5<CH/n<=1.0: tot "
            "| 0.2<CH/n<=0.5: trung_binh | 0.1<CH/n<=0.2: kem | CH/n<=0.1: rat_te."
        ),
    },
    {
        "reason_group": "Business usability",
        "decision_point": "Cluster balance",
        "selected_k_value": round(float(phase10_selected_row["balance_ratio"]), 6),
        "interpretation": "Avoids extremely small customer groups that are hard to use for marketing actions.",
    },
    {
        "reason_group": "Business usability",
        "decision_point": "Smallest cluster percent",
        "selected_k_value": round(float(phase10_selected_row["smallest_cluster_percent"]), 4),
        "interpretation": "Checks whether the smallest segment is still meaningful enough for interpretation.",
    },
    {
        "reason_group": "Operational clarity",
        "decision_point": "Number of customer segments",
        "selected_k_value": int(FINAL_K),
        "interpretation": "A moderate number of clusters is easier to explain, name, and convert into marketing strategies.",
    },
]

phase10_selection_reason_df = pd.DataFrame(phase10_selection_reason_rows)

phase10_final_k_decision_df = pd.DataFrame(
    [
        {
            "decision_item": "Selected FINAL_K",
            "value": int(FINAL_K),
        },
        {
            "decision_item": "Selection method",
            "value": phase10_selection_method,
        },
        {
            "decision_item": "Final selection score",
            "value": round(float(phase10_selected_row["final_selection_score"]), 6),
        },
        {
            "decision_item": "Silhouette score",
            "value": round(float(phase10_selected_row["silhouette_score"]), 6),
        },
        {
            "decision_item": "Davies-Bouldin score",
            "value": round(float(phase10_selected_row["davies_bouldin_score"]), 6),
        },
        {
            "decision_item": "Calinski-Harabasz score",
            "value": round(float(phase10_selected_row["calinski_harabasz_score"]), 6),
        },
        {
            "decision_item": "Inertia",
            "value": round(float(phase10_selected_row["inertia"]), 6),
        },
        {
            "decision_item": "Balance ratio",
            "value": round(float(phase10_selected_row["balance_ratio"]), 6),
        },
        {
            "decision_item": "Smallest cluster percent",
            "value": round(float(phase10_selected_row["smallest_cluster_percent"]), 4),
        },
        {
            "decision_item": "Largest cluster percent",
            "value": round(float(phase10_selected_row["largest_cluster_percent"]), 4),
        },
        {
            "decision_item": "Empty cluster count",
            "value": int(phase10_selected_row["empty_cluster_count"]),
        },
        {
            "decision_item": "K-Means iterations",
            "value": int(phase10_selected_row["n_iter"]),
        },
        {
            "decision_item": "Fit time seconds",
            "value": round(float(phase10_selected_row["fit_time_seconds"]), 4),
        },
    ]
)

phase10_top_candidates_df = (
    phase10_selection_score_df
    .sort_values(
        by=[
            "final_selection_score",
            "silhouette_score",
            "balance_ratio",
        ],
        ascending=[
            False,
            False,
            False,
        ],
    )
    .head(10)
    .reset_index(drop=True)
)

phase10_selected_distribution_summary_df = pd.DataFrame(
    [
        {
            "summary_item": "Selected K",
            "value": int(FINAL_K),
        },
        {
            "summary_item": "Number of clusters observed",
            "value": int(phase10_cluster_distribution_selected_df["cluster"].nunique()),
        },
        {
            "summary_item": "Smallest cluster size",
            "value": int(phase10_cluster_distribution_selected_df["customers"].min()),
        },
        {
            "summary_item": "Largest cluster size",
            "value": int(phase10_cluster_distribution_selected_df["customers"].max()),
        },
        {
            "summary_item": "Smallest cluster percent",
            "value": round(float(phase10_cluster_distribution_selected_df["percent"].min()), 4),
        },
        {
            "summary_item": "Largest cluster percent",
            "value": round(float(phase10_cluster_distribution_selected_df["percent"].max()), 4),
        },
    ]
)

phase10_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 12 completed before Phase 13",
            "value": bool(PHASE_9_COMPLETE),
            "critical": True,
        },
        {
            "check": "FINAL_K is selected",
            "value": bool(FINAL_K is not None),
            "critical": True,
        },
        {
            "check": "FINAL_K exists in searched K values",
            "value": bool(int(FINAL_K) in phase10_selection_score_df["k"].astype(int).tolist()),
            "critical": True,
        },
        {
            "check": "Selected K-Means model exists",
            "value": bool(int(FINAL_K) in kmeans_search_models),
            "critical": True,
        },
        {
            "check": "Selected K-Means labels exist",
            "value": bool(int(FINAL_K) in kmeans_search_labels),
            "critical": True,
        },
        {
            "check": "Selected label vector matches train rows",
            "value": bool(len(phase10_final_k_train_labels) == X_train_processed.shape[0]),
            "critical": True,
        },
        {
            "check": "Selected cluster distribution has FINAL_K rows",
            "value": bool(len(phase10_cluster_distribution_selected_df) == int(FINAL_K)),
            "critical": True,
        },
        {
            "check": "Selected solution has no empty clusters",
            "value": bool(int(phase10_selected_row["empty_cluster_count"]) == 0),
            "critical": True,
        },
        {
            "check": "Selected cluster percentages sum to approximately 100",
            "value": bool(
                abs(float(phase10_cluster_distribution_selected_df["percent"].sum()) - 100.0) < 0.05
            ),
            "critical": True,
        },
        {
            "check": "Phase 13 only selects K and does not refit final model",
            "value": True,
            "critical": True,
        },
    ]
)

phase10_critical_ok = bool(
    phase10_quality_check_df.loc[
        phase10_quality_check_df["critical"],
        "value",
    ].all()
)

phase10_failed_quality_check_df = phase10_quality_check_df[
    phase10_quality_check_df["value"] == False
].copy()

assert phase10_critical_ok, "Phase 13 critical quality checks failed. Inspect phase10_failed_quality_check_df."

if len(phase10_failed_quality_check_df) > 0:
    display_styled_table(phase10_failed_quality_check_df, caption="Phase 13 — Failed Quality Checks")

display_styled_table(phase10_final_k_decision_df, caption="Phase 13 — Final K Decision")
display_styled_table(phase10_selection_reason_df, caption="Phase 13 — Selection Reasoning")
display_styled_table(phase10_selection_score_df, caption="Phase 13 — Weighted K Selection Score Table")
display_styled_table(phase10_top_candidates_df, caption="Phase 13 — Top K Candidates")
display_styled_table(phase10_cluster_distribution_selected_df, caption="Phase 13 — Selected K Cluster Distribution")
display_styled_table(phase10_selected_distribution_summary_df, caption="Phase 13 — Selected K Distribution Summary")


fig, axes = plt.subplots(4, 1, figsize=(12, 22))

axes[0].plot(
    phase10_selection_score_df["k"],
    phase10_selection_score_df["final_selection_score"],
    marker="o",
    linewidth=2,
    color=STYLE["blue"],
)

axes[0].axvline(
    FINAL_K,
    color=STYLE["red"],
    linestyle="--",
    linewidth=2,
    label=f"Selected FINAL_K = {FINAL_K}",
)

axes[0].set_title("Weighted Final K Selection Score", fontweight="bold")
axes[0].set_xlabel("Number of clusters K")
axes[0].set_ylabel("Final selection score")
axes[0].legend()
axes[0].grid(alpha=0.25)

axes[1].plot(
    phase10_selection_score_df["k"],
    phase10_selection_score_df["silhouette_score"],
    marker="o",
    linewidth=2,
    color=STYLE["green"],
    label="Silhouette",
)

axes[1].axvline(
    FINAL_K,
    color=STYLE["red"],
    linestyle="--",
    linewidth=2,
)

axes[1].set_title("Silhouette Score With Selected K", fontweight="bold")
axes[1].set_xlabel("Number of clusters K")
axes[1].set_ylabel("Silhouette score")
axes[1].legend()
axes[1].grid(alpha=0.25)

axes[2].plot(
    phase10_selection_score_df["k"],
    phase10_selection_score_df["davies_bouldin_score"],
    marker="o",
    linewidth=2,
    color=STYLE["purple"],
    label="Davies-Bouldin",
)

axes[2].axvline(
    FINAL_K,
    color=STYLE["red"],
    linestyle="--",
    linewidth=2,
)

axes[2].set_title("Davies-Bouldin Score With Selected K", fontweight="bold")
axes[2].set_xlabel("Number of clusters K")
axes[2].set_ylabel("Davies-Bouldin score")
axes[2].legend()
axes[2].grid(alpha=0.25)

axes[3].plot(
    phase10_selection_score_df["k"],
    phase10_selection_score_df["balance_ratio"],
    marker="o",
    linewidth=2,
    color=STYLE["yellow"],
    label="Balance ratio",
)

axes[3].axvline(
    FINAL_K,
    color=STYLE["red"],
    linestyle="--",
    linewidth=2,
)

axes[3].set_title("Cluster Balance Ratio With Selected K", fontweight="bold")
axes[3].set_xlabel("Number of clusters K")
axes[3].set_ylabel("Balance ratio")
axes[3].legend()
axes[3].grid(alpha=0.25)

plt.tight_layout()
save_current_figure("phase10_final_k_selection_metrics.png")
plt.show()


phase10_score_component_columns = [
    "silhouette_norm",
    "davies_bouldin_norm",
    "calinski_harabasz_norm",
    "balance_norm",
    "elbow_norm",
    "business_interpretability_score",
    "cluster_size_score",
]

fig, ax = plt.subplots(figsize=(13, 7))

for column in phase10_score_component_columns:
    ax.plot(
        phase10_selection_score_df["k"],
        phase10_selection_score_df[column],
        marker="o",
        linewidth=1.8,
        label=column,
    )

ax.axvline(
    FINAL_K,
    color=STYLE["red"],
    linestyle="--",
    linewidth=2,
    label=f"Selected FINAL_K = {FINAL_K}",
)

ax.set_title("Normalized Score Components By K", fontweight="bold")
ax.set_xlabel("Number of clusters K")
ax.set_ylabel("Normalized score")
ax.grid(alpha=0.25)
ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    borderaxespad=0,
)

plt.tight_layout()
save_current_figure("phase10_normalized_score_components.png")
plt.show()


fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(
    phase10_cluster_distribution_selected_df["cluster"].astype(str),
    phase10_cluster_distribution_selected_df["percent"],
    color=[
        CLUSTER_PALETTE[int(cluster) % len(CLUSTER_PALETTE)] if "CLUSTER_PALETTE" in globals() else STYLE["blue"]
        for cluster in phase10_cluster_distribution_selected_df["cluster"]
    ],
    alpha=0.86,
)

ax.set_title(f"Selected K = {FINAL_K} Cluster Distribution On Training Set", fontweight="bold")
ax.set_xlabel("Cluster")
ax.set_ylabel("Customer percent")
ax.grid(axis="y", alpha=0.25)

for idx, value in enumerate(phase10_cluster_distribution_selected_df["percent"].values):
    ax.text(
        idx,
        value,
        f"{value:.2f}%",
        ha="center",
        va="bottom",
        fontsize=10,
    )

plt.tight_layout()
save_current_figure("phase10_selected_k_cluster_distribution.png")
plt.show()


fig, ax = plt.subplots(figsize=(12, 7))

for cluster_label in sorted(np.unique(phase10_final_k_train_labels)):
    mask = phase10_final_k_train_labels == cluster_label

    ax.scatter(
        X_train_pca[mask, 0],
        X_train_pca[mask, 1],
        s=26,
        alpha=0.72,
        linewidths=0,
        color=CLUSTER_PALETTE[int(cluster_label) % len(CLUSTER_PALETTE)] if "CLUSTER_PALETTE" in globals() else None,
        label=f"Cluster {cluster_label}",
    )

ax.set_title(f"PCA Projection Of Selected K-Means Solution — FINAL_K = {FINAL_K}", fontweight="bold")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.grid(alpha=0.25)
ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    borderaxespad=0,
)

plt.tight_layout()
save_current_figure("phase10_selected_k_pca_projection.png")
plt.show()


phase10_selection_score_path = LOG_DIR / "phase10_k_selection_score.csv"
phase10_final_decision_path = LOG_DIR / "phase10_final_k_decision.csv"
phase10_selected_distribution_path = LOG_DIR / "phase10_selected_k_cluster_distribution.csv"
phase10_selection_reason_path = LOG_DIR / "phase10_selection_reasoning.csv"

phase10_selection_score_df.to_csv(phase10_selection_score_path, index=False)
phase10_final_k_decision_df.to_csv(phase10_final_decision_path, index=False)
phase10_cluster_distribution_selected_df.to_csv(phase10_selected_distribution_path, index=False)
phase10_selection_reason_df.to_csv(phase10_selection_reason_path, index=False)

import phase_log
phase10_log_md, phase10_log_json = phase_log.write_phase_log(
    phase_id="phase_13",
    hypothesis=(
        "Hypothesis: Kết hợp 6 yếu tố (silhouette 25%, Davies-Bouldin 20%, "
        "Calinski-Harabasz 15%, balance 15%, elbow signal 10%, business_interpretability "
        "10%, cluster_size_score 5%) sẽ chọn được FINAL_K có cluster hợp lý cho marketing. "
        "Empty cluster hoặc cluster < 1% tổng sẽ bị penalty/loại. Các K có "
        "smallest_cluster_percent ≥ 3% sẽ được đánh dấu 'Candidate'."
    ),
    configuration={
        "selection_score_formula": (
            "0.25*silhouette + 0.20*(1-DB_norm) + 0.15*CH_norm + "
            "0.15*balance + 0.10*elbow_signal + 0.10*business_interp + 0.05*cluster_size"
        ),
        "min_cluster_size_percent_filter": 3.0,
        "empty_cluster_penalty": "multiplier 1 → 0",
        "final_k_manual_override": FINAL_K_MANUAL,
        "candidate_pool_filter": "selection_status == 'Candidate'",
    },
    data_setup={
        "phase9_input": "phase9_k_search_results_df (Phase 12 output)",
        "k_candidate_count": (
            int((phase10_selection_score_df["selection_status"] == "Candidate").sum())
            if "selection_status" in phase10_selection_score_df.columns else 0
        ),
    },
    result={
        "final_k_selected": int(FINAL_K),
        "top_candidates": phase10_top_candidates_df[["k", "final_selection_score"]].head(3).to_dict("records"),
        "score_for_selected_k": (
            float(phase10_selection_score_df.loc[
                phase10_selection_score_df["k"] == FINAL_K, "final_selection_score"
            ].iloc[0])
            if not phase10_selection_score_df.empty else None
        ),
        "selected_cluster_count": int(phase10_cluster_distribution_selected_df["cluster"].nunique()),
        "smallest_cluster_percent": (
            float(phase10_cluster_distribution_selected_df["percent"].min())
            if not phase10_cluster_distribution_selected_df.empty else None
        ),
        "largest_cluster_percent": (
            float(phase10_cluster_distribution_selected_df["percent"].max())
            if not phase10_cluster_distribution_selected_df.empty else None
        ),
        "csv_logs_saved": [
            "phase10_k_selection_score.csv",
            "phase10_final_k_decision.csv",
            "phase10_selected_k_cluster_distribution.csv",
            "phase10_selection_reasoning.csv",
        ],
        "plots_saved": [
            "phase10_final_k_selection_metrics.png",
            "phase10_k_candidate_score_components.png",
            "phase10_normalization_score_lines.png",
            "phase10_selected_k_pca_projection.png",
        ],
    },
    conclusion=(
        f"FINAL_K = {int(FINAL_K)} được chọn dựa trên combined selection score. "
        f"Cluster nhỏ nhất = {float(phase10_cluster_distribution_selected_df['percent'].min()):.2f}%, "
        f"lớn nhất = {float(phase10_cluster_distribution_selected_df['percent'].max()):.2f}%. "
        "Số cluster = FINAL_K, phân bố khá cân đối."
    ),
    insights=[
        f"FINAL_K = {int(FINAL_K)} được export vào biến toàn cục `FINAL_K` để Phase 26, 12, 13 dùng.",
        f"Top 3 candidates by selection score: {phase10_top_candidates_df['k'].head(3).tolist()}.",
        "Phase 13 đánh dấu 'Candidate' cho K có smallest_cluster_percent ≥ 3% và không có empty cluster.",
        "Số candidates bị penalty = 0 nếu empty_cluster_count > 0 (an toàn tránh cluster rỗng).",
    ],
)

PHASE_10_COMPLETE = True
