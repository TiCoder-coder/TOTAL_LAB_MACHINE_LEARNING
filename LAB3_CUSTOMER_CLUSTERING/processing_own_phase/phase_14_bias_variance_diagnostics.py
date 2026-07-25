required_phase16_objects = [
    "PHASE_9_COMPLETE",
    "PHASE_10_COMPLETE",
    "FINAL_K",
    "X_train_processed",
    "phase9_k_values",
    "phase9_k_search_results_df",
    "kmeans_search_labels",
    "RANDOM_SEED",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
]

missing_phase16_objects = [
    name for name in required_phase16_objects
    if name not in globals()
]

assert len(missing_phase16_objects) == 0, (
    "Phase 14 requires Phase 12 K-Means search outputs and Phase 13 FINAL_K selection outputs. "
    f"Missing objects: {missing_phase16_objects}. "
    "Run Phase 1 to Phase 13 first using exec(..., globals()) or use %run -i."
)

assert PHASE_9_COMPLETE, "Phase 12 must be complete before Phase 14."
assert PHASE_10_COMPLETE, "Phase 13 must be complete before Phase 14."

from IPython.display import Markdown, display

try:
    phase_log
    phase16_logging_available = True
except NameError:
    try:
        import phase_log
        phase16_logging_available = True
    except Exception:
        phase_log = None
        phase16_logging_available = False


phase16_start = time.time()

FINAL_K = int(FINAL_K)
X_train = X_train_processed
n_train = int(X_train.shape[0])

phase16_k_values = sorted([
    int(k)
    for k in phase9_k_values
    if int(k) in kmeans_search_labels
])

assert len(phase16_k_values) > 0, "No K values with available K-Means labels were found."
assert FINAL_K in phase16_k_values, (
    f"FINAL_K={FINAL_K} is not available in searched K values: {phase16_k_values}."
)


def phase16_style(key, default):
    return STYLE[key] if isinstance(STYLE, dict) and key in STYLE else default


def phase16_safe_silhouette(X, labels):
    labels = np.asarray(labels, dtype=int)
    unique_labels = np.unique(labels)

    if len(unique_labels) <= 1 or len(unique_labels) >= len(labels):
        return np.nan

    try:
        return float(
            silhouette_score(
                X,
                labels,
                sample_size=min(2000, X.shape[0]),
                random_state=RANDOM_SEED,
            )
        )
    except Exception:
        return np.nan


print("=" * 70)
print("PHASE 14 — Under/Over-Segmentation Heuristic Diagnostics")
print("=" * 70)
print(f"FINAL_K: {FINAL_K}")
print(f"K range: {phase16_k_values}")
print()


phase16_diagnostics_rows = []

for k in phase16_k_values:
    labels = np.asarray(kmeans_search_labels[k], dtype=int)

    assert len(labels) == n_train, (
        f"Labels for K={k} do not match X_train_processed rows."
    )

    silhouette = phase16_safe_silhouette(X_train, labels)

    unique_labels, counts = np.unique(labels, return_counts=True)

    cluster_size_min = int(counts.min())
    cluster_size_max = int(counts.max())
    cluster_size_mean = float(counts.mean())
    cluster_size_std = float(counts.std())
    cluster_size_cv = (
        float(cluster_size_std / cluster_size_mean)
        if cluster_size_mean > 0
        else np.nan
    )

    n_tiny_clusters = int((counts < 0.05 * n_train).sum())
    n_huge_clusters = int((counts > 0.50 * n_train).sum())

    phase16_diagnostics_rows.append(
        {
            "k": int(k),
            "silhouette": round(float(silhouette), 4) if pd.notna(silhouette) else np.nan,
            "observed_clusters": int(len(unique_labels)),
            "n_tiny_clusters": n_tiny_clusters,
            "n_huge_clusters": n_huge_clusters,
            "cluster_size_min": cluster_size_min,
            "cluster_size_max": cluster_size_max,
            "cluster_size_std": round(cluster_size_std, 4),
            "cluster_size_cv": round(cluster_size_cv, 4) if pd.notna(cluster_size_cv) else np.nan,
            "smallest_cluster_percent": round(float(cluster_size_min / n_train * 100), 4),
            "largest_cluster_percent": round(float(cluster_size_max / n_train * 100), 4),
        }
    )

phase16_diagnostics_df = pd.DataFrame(phase16_diagnostics_rows)

phase16_diagnostics_df["is_final_k"] = (
    phase16_diagnostics_df["k"].astype(int) == FINAL_K
)

phase16_diagnostics_df["bias_signal"] = phase16_diagnostics_df["silhouette"].apply(
    lambda value: (
        "Weak separation"
        if pd.notna(value) and value < 0.20
        else (
            "Moderate separation"
            if pd.notna(value) and value < 0.35
            else (
                "Good separation"
                if pd.notna(value)
                else "Not available"
            )
        )
    )
)

phase16_diagnostics_df["variance_signal"] = phase16_diagnostics_df.apply(
    lambda row: (
        "High variance risk"
        if row["cluster_size_cv"] >= 0.50
        or row["n_tiny_clusters"] > 0
        else "Controlled variance risk"
    ),
    axis=1,
)


display_styled_table(
    phase16_diagnostics_df,
    caption="Phase 14 — Under/Over-Segmentation Diagnostics per K",
)


phase16_final_diag_df = phase16_diagnostics_df[
    phase16_diagnostics_df["is_final_k"]
].copy()

assert len(phase16_final_diag_df) == 1, (
    f"Expected exactly one row for FINAL_K={FINAL_K}."
)

phase16_final_diag = phase16_final_diag_df.iloc[0]

phase16_silhouette_values = pd.to_numeric(
    phase16_diagnostics_df["silhouette"],
    errors="coerce",
)

phase16_silhouette_max = (
    float(np.nanmax(phase16_silhouette_values.values))
    if not phase16_silhouette_values.isna().all()
    else np.nan
)

phase16_final_silhouette = (
    float(phase16_final_diag["silhouette"])
    if pd.notna(phase16_final_diag["silhouette"])
    else np.nan
)

phase16_silhouette_gap = (
    phase16_silhouette_max - phase16_final_silhouette
    if pd.notna(phase16_silhouette_max) and pd.notna(phase16_final_silhouette)
    else np.nan
)

phase16_final_cluster_size_cv = float(phase16_final_diag["cluster_size_cv"])
phase16_final_n_tiny_clusters = int(phase16_final_diag["n_tiny_clusters"])
phase16_final_n_huge_clusters = int(phase16_final_diag["n_huge_clusters"])

if (
    pd.notna(phase16_silhouette_gap)
    and phase16_silhouette_gap < 0.05
    and phase16_final_cluster_size_cv < 0.50
    and phase16_final_n_tiny_clusters == 0
    and phase16_final_n_huge_clusters == 0
):
    phase16_bias_variance_verdict = (
        "BALANCED — FINAL_K cân bằng tốt giữa chất lượng cụm và độ ổn định kích thước cụm."
    )
elif (
    pd.notna(phase16_silhouette_gap)
    and phase16_silhouette_gap < 0.05
    and (
        phase16_final_cluster_size_cv >= 0.50
        or phase16_final_n_tiny_clusters > 0
        or phase16_final_n_huge_clusters > 0
    )
):
    phase16_bias_variance_verdict = (
        "HIGH VARIANCE RISK — FINAL_K có chất lượng tách cụm ổn nhưng kích thước cụm mất cân đối."
    )
elif pd.notna(phase16_silhouette_gap) and phase16_silhouette_gap >= 0.05:
    phase16_bias_variance_verdict = (
        "HIGH BIAS RISK — FINAL_K có silhouette thấp hơn đáng kể so với K tốt nhất theo silhouette."
    )
else:
    phase16_bias_variance_verdict = (
        "MIXED / REVIEW — cần xem thêm stability, distribution drift và business interpretability."
    )


phase16_summary_df = pd.DataFrame(
    [
        {
            "item": "FINAL_K",
            "value": FINAL_K,
            "interpretation": "Số cụm cuối cùng được chọn ở Phase 13.",
        },
        {
            "item": "Silhouette at FINAL_K",
            "value": round(phase16_final_silhouette, 4) if pd.notna(phase16_final_silhouette) else np.nan,
            "interpretation": "Proxy cho bias: càng cao thì cụm càng tách tốt.",
        },
        {
            "item": "Maximum silhouette across K",
            "value": round(phase16_silhouette_max, 4) if pd.notna(phase16_silhouette_max) else np.nan,
            "interpretation": "Mức silhouette tốt nhất trong K search.",
        },
        {
            "item": "Silhouette gap",
            "value": round(phase16_silhouette_gap, 4) if pd.notna(phase16_silhouette_gap) else np.nan,
            "interpretation": "Gap nhỏ hơn 0.05 nghĩa là FINAL_K không thua nhiều so với K tốt nhất.",
        },
        {
            "item": "Cluster size CV at FINAL_K",
            "value": round(phase16_final_cluster_size_cv, 4),
            "interpretation": "Proxy cho variance: càng thấp thì kích thước cụm càng cân bằng.",
        },
        {
            "item": "Tiny clusters at FINAL_K",
            "value": phase16_final_n_tiny_clusters,
            "interpretation": "Số cụm nhỏ hơn 5% tổng training samples.",
        },
        {
            "item": "Huge clusters at FINAL_K",
            "value": phase16_final_n_huge_clusters,
            "interpretation": "Số cụm lớn hơn 50% tổng training samples.",
        },
        {
            "item": "Under/over-segmentation verdict",
            "value": phase16_bias_variance_verdict,
            "interpretation": "Heuristic conclusion about under- or over-segmentation risk for the selected K.",
        },
    ]
)

display_styled_table(
    phase16_summary_df,
    caption="Phase 14 — Under/Over-Segmentation Summary for FINAL_K",
)


fig, axes = plt.subplots(1, 3, figsize=(18, 5))

ax = axes[0]
ax.plot(
    phase16_diagnostics_df["k"],
    phase16_diagnostics_df["silhouette"],
    marker="o",
    color=phase16_style("blue", "#0B3D91"),
    linewidth=2,
    markersize=8,
    label="Silhouette",
)
ax.axvline(
    FINAL_K,
    color=phase16_style("red", "#D95F02"),
    linestyle="--",
    linewidth=2,
    label=f"FINAL_K = {FINAL_K}",
)
ax.set_title("Silhouette vs K — Bias Proxy", fontweight="bold")
ax.set_xlabel("K")
ax.set_ylabel("Silhouette score")
ax.legend()
ax.grid(alpha=0.25)

ax = axes[1]
ax.plot(
    phase16_diagnostics_df["k"],
    phase16_diagnostics_df["cluster_size_cv"],
    marker="s",
    color=phase16_style("purple", "#7570B3"),
    linewidth=2,
    markersize=8,
    label="Cluster size CV",
)
ax.axvline(
    FINAL_K,
    color=phase16_style("red", "#D95F02"),
    linestyle="--",
    linewidth=2,
    label=f"FINAL_K = {FINAL_K}",
)
ax.axhline(
    0.50,
    color=phase16_style("yellow", "#F6C85F"),
    linestyle=":",
    linewidth=2,
    label="CV threshold = 0.5",
)
ax.set_title("Cluster Size CV vs K — Variance Proxy", fontweight="bold")
ax.set_xlabel("K")
ax.set_ylabel("CV = std(cluster sizes) / mean(cluster sizes)")
ax.legend()
ax.grid(alpha=0.25)

ax = axes[2]
ax.bar(
    phase16_diagnostics_df["k"],
    phase16_diagnostics_df["n_tiny_clusters"],
    color=phase16_style("orange", "#FF7F0E"),
    alpha=0.85,
    label="Tiny clusters (<5%)",
)
ax.bar(
    phase16_diagnostics_df["k"],
    phase16_diagnostics_df["n_huge_clusters"],
    color=phase16_style("red", "#D95F02"),
    alpha=0.85,
    bottom=phase16_diagnostics_df["n_tiny_clusters"],
    label="Huge clusters (>50%)",
)
ax.axvline(
    FINAL_K,
    color=phase16_style("blue", "#0B3D91"),
    linestyle="--",
    linewidth=2,
    label=f"FINAL_K = {FINAL_K}",
)
ax.set_title("Imbalanced Cluster Count vs K", fontweight="bold")
ax.set_xlabel("K")
ax.set_ylabel("Count")
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.suptitle(
    "Phase 14 — Under/Over-Segmentation Heuristics Across K",
    fontsize=13,
    fontweight="bold",
)
fig.tight_layout()

phase16_plot_path = save_current_figure("phase16_bias_variance_diagnostics.png")
plt.show()


display(
    Markdown(
        f"""
### Phase 14 — Under/Over-Segmentation Heuristic

- **FINAL_K**: `{FINAL_K}`
- **Silhouette tại FINAL_K**: `{phase16_final_silhouette:.4f}`
- **Silhouette cao nhất trong K search**: `{phase16_silhouette_max:.4f}`
- **Silhouette gap**: `{phase16_silhouette_gap:.4f}`
- **Cluster size CV tại FINAL_K**: `{phase16_final_cluster_size_cv:.4f}`
- **Tiny clusters `<5%`**: `{phase16_final_n_tiny_clusters}`
- **Huge clusters `>50%`**: `{phase16_final_n_huge_clusters}`

**Kết luận:** {phase16_bias_variance_verdict}
"""
    )
)


phase16_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 12 K-Means search completed",
            "value": bool(PHASE_9_COMPLETE),
            "critical": True,
        },
        {
            "check": "Phase 13 FINAL_K selection completed",
            "value": bool(PHASE_10_COMPLETE),
            "critical": True,
        },
        {
            "check": "FINAL_K exists in searched K values",
            "value": bool(FINAL_K in phase16_k_values),
            "critical": True,
        },
        {
            "check": "All selected K values have labels",
            "value": bool(all(k in kmeans_search_labels for k in phase16_k_values)),
            "critical": True,
        },
        {
            "check": "Each label vector matches train row count",
            "value": bool(
                all(len(kmeans_search_labels[k]) == n_train for k in phase16_k_values)
            ),
            "critical": True,
        },
        {
            "check": "Diagnostics table is not empty",
            "value": bool(len(phase16_diagnostics_df) > 0),
            "critical": True,
        },
        {
            "check": "FINAL_K diagnostics row exists",
            "value": bool(len(phase16_final_diag_df) == 1),
            "critical": True,
        },
    ]
)

phase16_critical_ok = bool(
    phase16_quality_check_df.loc[
        phase16_quality_check_df["critical"],
        "value",
    ].all()
)

phase16_failed_quality_check_df = phase16_quality_check_df[
    phase16_quality_check_df["value"] == False
].copy()

assert phase16_critical_ok, (
    "Phase 14 critical quality checks failed. "
    "Inspect phase16_failed_quality_check_df."
)

if len(phase16_failed_quality_check_df) > 0:
    display_styled_table(
        phase16_failed_quality_check_df,
        caption="Phase 14 — Failed Quality Checks",
    )

display_styled_table(
    phase16_quality_check_df,
    caption="Phase 14 — Quality Checks",
)


if phase16_logging_available:
    phase16_log_md, phase16_log_json = phase_log.write_phase_log(
        phase_id="phase_14",
        hypothesis=(
            "FINAL_K được chọn ở Phase 13 cần cân bằng giữa bias và variance. "
            "Bias proxy được đo bằng silhouette gap so với K tốt nhất. "
            "Variance proxy được đo bằng cluster size CV, số cụm quá nhỏ và số cụm quá lớn."
        ),
        configuration={
            "FINAL_K": int(FINAL_K),
            "k_range": phase16_k_values,
            "bias_proxy": "silhouette_gap = max(silhouette across K) - silhouette(FINAL_K)",
            "variance_proxy": "cluster_size_cv = std(cluster sizes) / mean(cluster sizes)",
            "tiny_cluster_threshold": "5% of training samples",
            "huge_cluster_threshold": "50% of training samples",
            "silhouette_gap_warning_threshold": 0.05,
            "cluster_size_cv_warning_threshold": 0.50,
        },
        data_setup={
            "X_train_shape": tuple(X_train_processed.shape),
            "n_train_samples": int(n_train),
            "searched_k_values": phase16_k_values,
        },
        result={
            "diagnostics_table": phase16_diagnostics_df.to_dict(orient="records"),
            "final_k": int(FINAL_K),
            "final_silhouette": phase16_final_silhouette,
            "maximum_silhouette": phase16_silhouette_max,
            "silhouette_gap": round(float(phase16_silhouette_gap), 6)
            if pd.notna(phase16_silhouette_gap)
            else None,
            "final_cluster_size_cv": phase16_final_cluster_size_cv,
            "final_n_tiny_clusters": phase16_final_n_tiny_clusters,
            "final_n_huge_clusters": phase16_final_n_huge_clusters,
            "verdict": phase16_bias_variance_verdict,
            "plot_saved": "phase16_bias_variance_diagnostics.png",
        },
        conclusion=(
            f"FINAL_K={FINAL_K} có silhouette={phase16_final_silhouette:.4f}, "
            f"silhouette_gap={phase16_silhouette_gap:.4f}, "
            f"cluster_size_cv={phase16_final_cluster_size_cv:.4f}, "
            f"tiny_clusters={phase16_final_n_tiny_clusters}, "
            f"huge_clusters={phase16_final_n_huge_clusters}. "
            f"Verdict: {phase16_bias_variance_verdict}"
        ),
        insights=[
            (
                f"Silhouette gap = {phase16_silhouette_gap:.4f}; "
                "gap nhỏ cho thấy FINAL_K không thua nhiều so với K tốt nhất về separation."
            ),
            (
                f"Cluster size CV = {phase16_final_cluster_size_cv:.4f}; "
                "CV thấp cho thấy phân phối kích thước cụm tương đối ổn định."
            ),
            (
                f"Tiny clusters = {phase16_final_n_tiny_clusters}, "
                f"huge clusters = {phase16_final_n_huge_clusters}; "
                "hai chỉ số này giúp phát hiện over-segmentation hoặc cụm quá áp đảo."
            ),
        ],
    )

    display(
        Markdown(
            f"""
### Phase 14 log files

- `{phase16_log_md.name}`
- `{phase16_log_json.name}`
"""
        )
    )
else:
    phase16_log_md = None
    phase16_log_json = None

    display(
        Markdown(
            """
### Phase 14 log

Không ghi phase log vì module `phase_log` chưa được import hoặc chưa khả dụng.
"""
        )
    )


phase16_runtime = round(time.time() - phase16_start, 2)

phase16_runtime_df = pd.DataFrame(
    [
        {
            "phase": "Phase 14",
            "runtime_seconds": phase16_runtime,
            "status": "Complete",
        }
    ]
)

display_styled_table(
    phase16_runtime_df,
    caption="Phase 14 — Runtime Summary",
)

phase9_5_diagnostics_df = phase16_diagnostics_df
phase9_5_summary_df = phase16_summary_df
phase9_5_quality_check_df = phase16_quality_check_df
phase9_5_failed_quality_check_df = phase16_failed_quality_check_df
phase9_5_log_md = phase16_log_md
phase9_5_log_json = phase16_log_json
phase9_5_runtime = phase16_runtime
bias_var_verdict = phase16_bias_variance_verdict

PHASE_16_COMPLETE = True

PHASE_9_5_COMPLETE = True

print(f"\nPhase 14 loaded successfully.")
print(f"[Phase 14 runtime: {phase16_runtime}s]")
