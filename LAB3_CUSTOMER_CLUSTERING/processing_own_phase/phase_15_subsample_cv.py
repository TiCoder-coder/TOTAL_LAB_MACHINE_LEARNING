required_phase17_objects = [
    "X_train_processed",
    "FINAL_K",
    "RANDOM_SEED",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
]

missing_phase17_objects = [
    name for name in required_phase17_objects
    if name not in globals()
]

assert len(missing_phase17_objects) == 0, (
    "Phase 15 requires Phase 14 outputs and core training objects. "
    f"Missing objects: {missing_phase17_objects}. "
    "Run Phase 1 to Phase 14 first using exec(..., globals()) or use %run -i."
)

phase17_has_phase16_complete = bool(
    globals().get("PHASE_16_COMPLETE", False)
    or globals().get("PHASE_9_5_COMPLETE", False)
)

assert phase17_has_phase16_complete, (
    "Phase 15 requires Phase 14 to be complete. "
    "Expected PHASE_16_COMPLETE=True or legacy PHASE_9_5_COMPLETE=True."
)

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from itertools import combinations
from IPython.display import Markdown, display

try:
    phase_log
    phase17_logging_available = True
except NameError:
    try:
        import phase_log
        phase17_logging_available = True
    except Exception:
        phase_log = None
        phase17_logging_available = False


phase17_start = time.time()

X_train = X_train_processed
n_train = int(X_train.shape[0])
FINAL_K = int(FINAL_K)

phase17_n_folds = 10
phase17_subsample_fraction = 0.80
phase17_n_subsample = int(n_train * phase17_subsample_fraction)

assert isinstance(X_train_processed, np.ndarray), "X_train_processed must be a numpy array."
assert X_train_processed.shape[0] > FINAL_K, "Training rows must be greater than FINAL_K."
assert phase17_n_subsample > FINAL_K, "Subsample size must be greater than FINAL_K."


def phase17_style(key, default):
    return STYLE[key] if isinstance(STYLE, dict) and key in STYLE else default


print("=" * 70)
print("PHASE 15 — Subsample Resampling Stability")
print("=" * 70)
print(f"Train shape: {X_train.shape}")
print(f"FINAL_K: {FINAL_K}")
print(f"N folds: {phase17_n_folds}")
print(f"Subsample fraction: {phase17_subsample_fraction}")
print(f"Subsample size: {phase17_n_subsample}")
print()


phase17_rng = np.random.default_rng(RANDOM_SEED)

phase17_subsample_labels = []
phase17_subsample_indices = []
phase17_subsample_models = []
phase17_subsample_rows = []

for fold_idx in range(phase17_n_folds):
    phase17_subsample_idx = phase17_rng.choice(
        n_train,
        size=phase17_n_subsample,
        replace=False,
    )

    phase17_subsample_idx = np.sort(phase17_subsample_idx)

    phase17_kmeans_model = KMeans(
        n_clusters=FINAL_K,
        init="k-means++",
        n_init=20,
        max_iter=300,
        random_state=RANDOM_SEED + fold_idx,
        algorithm="lloyd",
    )

    phase17_labels = phase17_kmeans_model.fit_predict(
        X_train[phase17_subsample_idx]
    )

    phase17_subsample_labels.append(phase17_labels.astype(int))
    phase17_subsample_indices.append(phase17_subsample_idx)
    phase17_subsample_models.append(phase17_kmeans_model)

    phase17_unique_labels, phase17_counts = np.unique(
        phase17_labels,
        return_counts=True,
    )

    phase17_subsample_rows.append(
        {
            "fold": int(fold_idx + 1),
            "subsample_size": int(len(phase17_subsample_idx)),
            "observed_clusters": int(len(phase17_unique_labels)),
            "min_cluster_size": int(phase17_counts.min()),
            "max_cluster_size": int(phase17_counts.max()),
            "smallest_cluster_percent": round(float(phase17_counts.min() / len(phase17_labels) * 100), 4),
            "largest_cluster_percent": round(float(phase17_counts.max() / len(phase17_labels) * 100), 4),
            "inertia": round(float(phase17_kmeans_model.inertia_), 6),
            "n_iter": int(phase17_kmeans_model.n_iter_),
            "random_state": int(RANDOM_SEED + fold_idx),
        }
    )

    print(
        f"  Fold {fold_idx + 1}/{phase17_n_folds}: "
        f"subsample size = {len(phase17_subsample_idx)}, "
        f"inertia = {phase17_kmeans_model.inertia_:.2f}"
    )


phase17_subsample_summary_df = pd.DataFrame(phase17_subsample_rows)

display_styled_table(
    phase17_subsample_summary_df,
    caption="Phase 15 — Subsample Fold Summary",
)


phase17_ari_matrix = np.full(
    (phase17_n_folds, phase17_n_folds),
    np.nan,
    dtype=float,
)

np.fill_diagonal(phase17_ari_matrix, 1.0)

phase17_pairwise_ari_rows = []

for fold_i, fold_j in combinations(range(phase17_n_folds), 2):
    indices_i = phase17_subsample_indices[fold_i]
    indices_j = phase17_subsample_indices[fold_j]

    common_indices, positions_i, positions_j = np.intersect1d(
        indices_i,
        indices_j,
        return_indices=True,
    )

    if len(common_indices) < 10:
        ari_value = np.nan
    else:
        labels_i_common = phase17_subsample_labels[fold_i][positions_i]
        labels_j_common = phase17_subsample_labels[fold_j][positions_j]

        ari_value = float(
            adjusted_rand_score(
                labels_i_common,
                labels_j_common,
            )
        )

    phase17_ari_matrix[fold_i, fold_j] = ari_value
    phase17_ari_matrix[fold_j, fold_i] = ari_value

    phase17_pairwise_ari_rows.append(
        {
            "fold_i": int(fold_i + 1),
            "fold_j": int(fold_j + 1),
            "common_samples": int(len(common_indices)),
            "ari": round(float(ari_value), 6) if pd.notna(ari_value) else np.nan,
        }
    )

phase17_pairwise_ari_df = pd.DataFrame(phase17_pairwise_ari_rows)

phase17_upper_triangle_values = phase17_ari_matrix[
    np.triu_indices(phase17_n_folds, k=1)
]

phase17_valid_ari = phase17_upper_triangle_values[
    ~np.isnan(phase17_upper_triangle_values)
]

phase17_mean_ari = (
    float(np.mean(phase17_valid_ari))
    if len(phase17_valid_ari) > 0
    else np.nan
)

phase17_std_ari = (
    float(np.std(phase17_valid_ari))
    if len(phase17_valid_ari) > 0
    else np.nan
)

phase17_min_ari = (
    float(np.min(phase17_valid_ari))
    if len(phase17_valid_ari) > 0
    else np.nan
)

phase17_max_ari = (
    float(np.max(phase17_valid_ari))
    if len(phase17_valid_ari) > 0
    else np.nan
)

phase17_expected_pair_count = len(
    list(combinations(range(phase17_n_folds), 2))
)

phase17_valid_pair_count = int(len(phase17_valid_ari))


if pd.notna(phase17_mean_ari) and phase17_mean_ari >= 0.85:
    phase17_stability_verdict = (
        "EXCELLENT — clustering rất ổn định qua các subsamples."
    )
elif pd.notna(phase17_mean_ari) and phase17_mean_ari >= 0.70:
    phase17_stability_verdict = (
        "GOOD — clustering ổn định và có thể chấp nhận để dùng operational."
    )
elif pd.notna(phase17_mean_ari) and phase17_mean_ari >= 0.50:
    phase17_stability_verdict = (
        "MODERATE — clustering có dao động, cần thận trọng khi dùng operational."
    )
elif pd.notna(phase17_mean_ari):
    phase17_stability_verdict = (
        "WEAK — clustering chưa ổn định, kết quả có thể phụ thuộc vào mẫu dữ liệu."
    )
else:
    phase17_stability_verdict = (
        "NOT AVAILABLE — không đủ pair hợp lệ để tính ARI."
    )


phase17_summary_df = pd.DataFrame(
    [
        {
            "metric": "Mean ARI across fold pairs",
            "value": round(phase17_mean_ari, 4) if pd.notna(phase17_mean_ari) else np.nan,
            "interpretation": phase17_stability_verdict,
        },
        {
            "metric": "Std ARI",
            "value": round(phase17_std_ari, 4) if pd.notna(phase17_std_ari) else np.nan,
            "interpretation": "Độ dao động ARI giữa các cặp subsample.",
        },
        {
            "metric": "Min ARI",
            "value": round(phase17_min_ari, 4) if pd.notna(phase17_min_ari) else np.nan,
            "interpretation": "Mức đồng thuận thấp nhất giữa hai subsamples.",
        },
        {
            "metric": "Max ARI",
            "value": round(phase17_max_ari, 4) if pd.notna(phase17_max_ari) else np.nan,
            "interpretation": "Mức đồng thuận cao nhất giữa hai subsamples.",
        },
        {
            "metric": "Valid fold pairs",
            "value": phase17_valid_pair_count,
            "interpretation": f"Số cặp fold hợp lệ trên tổng C({phase17_n_folds}, 2) = {phase17_expected_pair_count}.",
        },
        {
            "metric": "Subsample fraction",
            "value": phase17_subsample_fraction,
            "interpretation": "Mỗi fold dùng 80% training samples để kiểm tra độ ổn định.",
        },
    ]
)

display_styled_table(
    phase17_summary_df,
    caption="Phase 15 — Subsample CV Stability Summary",
)

display_styled_table(
    phase17_pairwise_ari_df,
    caption="Phase 15 — Pairwise ARI Between Subsamples",
)


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(
    phase17_ari_matrix,
    annot=True,
    fmt=".3f",
    cmap="RdYlGn",
    vmin=0.0,
    vmax=1.0,
    center=0.70,
    ax=axes[0],
    square=True,
)

axes[0].set_title(
    f"Pairwise ARI Matrix — mean = {phase17_mean_ari:.3f}"
    if pd.notna(phase17_mean_ari)
    else "Pairwise ARI Matrix",
    fontweight="bold",
)
axes[0].set_xlabel("Fold index")
axes[0].set_ylabel("Fold index")

if len(phase17_valid_ari) > 0:
    axes[1].hist(
        phase17_valid_ari,
        bins=15,
        color=phase17_style("blue", "#0B3D91"),
        alpha=0.85,
        edgecolor="white",
    )

    axes[1].axvline(
        phase17_mean_ari,
        color=phase17_style("red", "#D95F02"),
        linestyle="--",
        linewidth=2,
        label=f"Mean = {phase17_mean_ari:.3f}",
    )
else:
    axes[1].text(
        0.5,
        0.5,
        "No valid ARI pairs",
        ha="center",
        va="center",
        transform=axes[1].transAxes,
        fontsize=12,
        fontweight="bold",
    )

axes[1].set_title("Distribution of Pairwise ARI", fontweight="bold")
axes[1].set_xlabel("ARI value")
axes[1].set_ylabel("Frequency")
axes[1].legend()
axes[1].grid(alpha=0.25)

fig.suptitle(
    f"Phase 15 — Subsample Resampling Stability: FINAL_K={FINAL_K}",
    fontsize=13,
    fontweight="bold",
)
fig.tight_layout()

phase17_plot_path = save_current_figure("phase17_subsample_cv_ari.png")
plt.show()


display(
    Markdown(
        f"""
### Phase 15 — Kết luận Subsample Resampling Stability

- **FINAL_K**: `{FINAL_K}`
- **Mean ARI**: `{phase17_mean_ari:.4f}`
- **Std ARI**: `{phase17_std_ari:.4f}`
- **Range ARI**: `[{phase17_min_ari:.4f}, {phase17_max_ari:.4f}]`
- **Valid fold pairs**: `{phase17_valid_pair_count}/{phase17_expected_pair_count}`

**Kết luận:** {phase17_stability_verdict}
"""
    )
)


phase17_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 14 completed before Phase 15",
            "value": bool(phase17_has_phase16_complete),
            "critical": True,
        },
        {
            "check": "Training matrix is available",
            "value": bool(isinstance(X_train_processed, np.ndarray) and X_train_processed.shape[0] > 0),
            "critical": True,
        },
        {
            "check": "FINAL_K is valid",
            "value": bool(FINAL_K >= 2 and FINAL_K < n_train),
            "critical": True,
        },
        {
            "check": "Subsample size is greater than FINAL_K",
            "value": bool(phase17_n_subsample > FINAL_K),
            "critical": True,
        },
        {
            "check": "All subsample folds were fitted",
            "value": bool(len(phase17_subsample_labels) == phase17_n_folds),
            "critical": True,
        },
        {
            "check": "ARI matrix shape is correct",
            "value": bool(phase17_ari_matrix.shape == (phase17_n_folds, phase17_n_folds)),
            "critical": True,
        },
        {
            "check": "At least one valid ARI pair exists",
            "value": bool(phase17_valid_pair_count > 0),
            "critical": True,
        },
    ]
)

phase17_critical_ok = bool(
    phase17_quality_check_df.loc[
        phase17_quality_check_df["critical"],
        "value",
    ].all()
)

phase17_failed_quality_check_df = phase17_quality_check_df[
    phase17_quality_check_df["value"] == False
].copy()

assert phase17_critical_ok, (
    "Phase 15 critical quality checks failed. "
    "Inspect phase17_failed_quality_check_df."
)

if len(phase17_failed_quality_check_df) > 0:
    display_styled_table(
        phase17_failed_quality_check_df,
        caption="Phase 15 — Failed Quality Checks",
    )

display_styled_table(
    phase17_quality_check_df,
    caption="Phase 15 — Quality Checks",
)


if phase17_logging_available:
    phase17_log_md, phase17_log_json = phase_log.write_phase_log(
        phase_id="phase_15",
        hypothesis=(
            f"FINAL_K={FINAL_K} sẽ tạo ra clustering ổn định khi train trên nhiều "
            "subsamples khác nhau. Nếu mean ARI giữa các cặp subsample >= 0.70, "
            "có thể xem segmentation tương đối ổn định."
        ),
        configuration={
            "n_folds": phase17_n_folds,
            "subsample_fraction": phase17_subsample_fraction,
            "n_subsample": phase17_n_subsample,
            "FINAL_K": int(FINAL_K),
            "algorithm": "KMeans",
            "init": "k-means++",
            "n_init": 20,
            "max_iter": 300,
            "random_seed_base": int(RANDOM_SEED),
            "stability_metric": "Adjusted Rand Index (ARI)",
        },
        data_setup={
            "X_train_shape": tuple(X_train_processed.shape),
            "n_train_samples": int(n_train),
            "valid_fold_pairs": int(phase17_valid_pair_count),
            "expected_fold_pairs": int(phase17_expected_pair_count),
        },
        result={
            "mean_ari": round(phase17_mean_ari, 6) if pd.notna(phase17_mean_ari) else None,
            "std_ari": round(phase17_std_ari, 6) if pd.notna(phase17_std_ari) else None,
            "min_ari": round(phase17_min_ari, 6) if pd.notna(phase17_min_ari) else None,
            "max_ari": round(phase17_max_ari, 6) if pd.notna(phase17_max_ari) else None,
            "n_valid_pairs": int(phase17_valid_pair_count),
            "stability_verdict": phase17_stability_verdict,
            "plot_saved": "phase17_subsample_cv_ari.png",
            "pairwise_ari_table": phase17_pairwise_ari_df.to_dict(orient="records"),
        },
        conclusion=(
            f"Mean ARI = {phase17_mean_ari:.4f}, "
            f"Std ARI = {phase17_std_ari:.4f}. "
            f"Verdict: {phase17_stability_verdict}"
        ),
        insights=[
            (
                f"Mean ARI {phase17_mean_ari:.4f} cho thấy cluster assignment "
                f"{'ổn định' if pd.notna(phase17_mean_ari) and phase17_mean_ari >= 0.70 else 'chưa thật sự ổn định'} "
                "qua các subsamples."
            ),
            (
                f"ARI range [{phase17_min_ari:.4f}, {phase17_max_ari:.4f}] "
                "giúp nhìn worst-case và best-case agreement."
            ),
            (
                "Nếu mean ARI thấp hơn 0.50, kết quả clustering có thể phụ thuộc mạnh "
                "vào mẫu dữ liệu cụ thể và không nên dùng operational ngay."
            ),
        ],
    )

    display(
        Markdown(
            f"""
### Phase 15 log files

- `{phase17_log_md.name}`
- `{phase17_log_json.name}`
"""
        )
    )
else:
    phase17_log_md = None
    phase17_log_json = None

    display(
        Markdown(
            """
### Phase 15 log

Không ghi phase log vì module `phase_log` chưa được import hoặc chưa khả dụng.
"""
        )
    )


phase17_runtime = round(time.time() - phase17_start, 2)

phase17_runtime_df = pd.DataFrame(
    [
        {
            "phase": "Phase 15",
            "runtime_seconds": phase17_runtime,
            "status": "Complete",
        }
    ]
)

display_styled_table(
    phase17_runtime_df,
    caption="Phase 15 — Runtime Summary",
)

phase9_6_subsample_labels = phase17_subsample_labels
phase9_6_subsample_indices = phase17_subsample_indices
phase9_6_ari_matrix = phase17_ari_matrix
phase9_6_mean_ari = phase17_mean_ari
phase9_6_std_ari = phase17_std_ari
phase9_6_min_ari = phase17_min_ari
phase9_6_max_ari = phase17_max_ari
phase9_6_summary_df = phase17_summary_df
phase9_6_pairwise_ari_df = phase17_pairwise_ari_df
phase9_6_quality_check_df = phase17_quality_check_df
phase9_6_failed_quality_check_df = phase17_failed_quality_check_df
phase9_6_log_md = phase17_log_md
phase9_6_log_json = phase17_log_json
phase9_6_runtime = phase17_runtime
stability_verdict = phase17_stability_verdict

PHASE_17_COMPLETE = True

PHASE_9_6_COMPLETE = True

print(f"\nPhase 15 loaded successfully.")
print(f"[Phase 15 runtime: {phase17_runtime}s]")
