required_phase18_objects = [
    "X_train_processed",
    "FINAL_K",
    "phase9_k_values",
    "kmeans_search_labels",
    "RANDOM_SEED",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
]

missing_phase18_objects = [
    name for name in required_phase18_objects
    if name not in globals()
]

assert len(missing_phase18_objects) == 0, (
    "Phase 16 requires Phase 15 outputs and K-Means search outputs. "
    f"Missing objects: {missing_phase18_objects}. "
    "Run Phase 1 to Phase 15 first using exec(..., globals()) or use %run -i."
)

phase18_has_phase17_complete = bool(
    globals().get("PHASE_17_COMPLETE", False)
    or globals().get("PHASE_9_6_COMPLETE", False)
)

assert phase18_has_phase17_complete, (
    "Phase 16 requires Phase 15 to be complete. "
    "Expected PHASE_17_COMPLETE=True or legacy PHASE_9_6_COMPLETE=True."
)

from sklearn.metrics import silhouette_score, silhouette_samples
from IPython.display import Markdown, display

try:
    phase_log
    phase18_logging_available = True
except NameError:
    try:
        import phase_log
        phase18_logging_available = True
    except Exception:
        phase_log = None
        phase18_logging_available = False


phase18_start = time.time()

X_train = X_train_processed
n_train = int(X_train.shape[0])
FINAL_K = int(FINAL_K)

phase18_k_values = sorted([
    int(k)
    for k in phase9_k_values
    if int(k) in kmeans_search_labels
])

assert isinstance(X_train_processed, np.ndarray), "X_train_processed must be a numpy array."
assert n_train > FINAL_K, "Training rows must be greater than FINAL_K."
assert FINAL_K in kmeans_search_labels, (
    f"FINAL_K={FINAL_K} is not available in kmeans_search_labels."
)


def phase18_style(key, default):
    return STYLE[key] if isinstance(STYLE, dict) and key in STYLE else default


def phase18_safe_silhouette_score(X, labels, sample_size=None, random_state=None):
    labels = np.asarray(labels, dtype=int)
    unique_labels = np.unique(labels)

    if len(unique_labels) <= 1 or len(unique_labels) >= len(labels):
        return np.nan

    try:
        if sample_size is not None and X.shape[0] > sample_size:
            return float(
                silhouette_score(
                    X,
                    labels,
                    sample_size=sample_size,
                    random_state=random_state,
                )
            )

        return float(silhouette_score(X, labels))
    except Exception:
        return np.nan


def phase18_paired_permutation_test_silhouette(
    X,
    labels_a,
    labels_b,
    n_perm=500,
    seed=42,
    max_samples=2000,
):
    """
    Paired permutation / sign-flip test dựa trên per-sample silhouette.

    Ý tưởng:
    - Tính silhouette sample-level cho clustering A và clustering B trên cùng rows.
    - Lấy difference từng sample: d_i = silhouette_A_i - silhouette_B_i.
    - Dưới H0, dấu của d_i có thể hoán đổi ngẫu nhiên.
    - p-value hai phía = tỷ lệ permutation có |mean_diff_perm| >= |mean_diff_observed|.
    """
    labels_a = np.asarray(labels_a, dtype=int)
    labels_b = np.asarray(labels_b, dtype=int)

    assert len(labels_a) == X.shape[0], "labels_a must match X rows."
    assert len(labels_b) == X.shape[0], "labels_b must match X rows."

    rng_local = np.random.default_rng(seed)

    if X.shape[0] > max_samples:
        sample_idx = rng_local.choice(
            X.shape[0],
            size=max_samples,
            replace=False,
        )
        sample_idx = np.sort(sample_idx)
        X_eval = X[sample_idx]
        labels_a_eval = labels_a[sample_idx]
        labels_b_eval = labels_b[sample_idx]
    else:
        sample_idx = np.arange(X.shape[0])
        X_eval = X
        labels_a_eval = labels_a
        labels_b_eval = labels_b

    if len(np.unique(labels_a_eval)) <= 1 or len(np.unique(labels_b_eval)) <= 1:
        return {
            "obs_diff": np.nan,
            "p_value": np.nan,
            "n_eval_samples": int(len(sample_idx)),
            "test_status": "Failed: one clustering has fewer than 2 clusters",
        }

    try:
        silhouette_a = silhouette_samples(X_eval, labels_a_eval)
        silhouette_b = silhouette_samples(X_eval, labels_b_eval)
    except Exception as exc:
        return {
            "obs_diff": np.nan,
            "p_value": np.nan,
            "n_eval_samples": int(len(sample_idx)),
            "test_status": f"Failed: {str(exc)[:80]}",
        }

    diff_samples = silhouette_a - silhouette_b
    obs_diff = float(np.mean(diff_samples))

    count_extreme = 0

    for _ in range(n_perm):
        signs = rng_local.choice(
            [-1, 1],
            size=len(diff_samples),
            replace=True,
        )

        perm_diff = float(np.mean(diff_samples * signs))

        if abs(perm_diff) >= abs(obs_diff):
            count_extreme += 1

    p_value = float((count_extreme + 1) / (n_perm + 1))

    return {
        "obs_diff": obs_diff,
        "p_value": p_value,
        "n_eval_samples": int(len(sample_idx)),
        "test_status": "Success",
    }


print("=" * 70)
print("PHASE 16 — Statistical Significance Tests")
print("=" * 70)
print(f"FINAL_K: {FINAL_K}")
print(f"Train shape: {X_train.shape}")
print()


phase18_n_bootstrap = 1000
phase18_bootstrap_sample_size = min(n_train, 1200)
phase18_rng = np.random.default_rng(RANDOM_SEED)

phase18_final_labels = np.asarray(kmeans_search_labels[FINAL_K], dtype=int)

assert len(phase18_final_labels) == n_train, (
    "FINAL_K labels must match X_train_processed rows."
)

print(
    f"Bootstrapping silhouette for K={FINAL_K} "
    f"(n_bootstrap={phase18_n_bootstrap}, sample_size={phase18_bootstrap_sample_size})..."
)

phase18_silhouette_samples = np.full(
    phase18_n_bootstrap,
    np.nan,
    dtype=float,
)

for bootstrap_idx in range(phase18_n_bootstrap):
    bootstrap_sample_idx = phase18_rng.choice(
        n_train,
        size=phase18_bootstrap_sample_size,
        replace=True,
    )

    bootstrap_X = X_train[bootstrap_sample_idx]
    bootstrap_labels = phase18_final_labels[bootstrap_sample_idx]

    phase18_silhouette_samples[bootstrap_idx] = phase18_safe_silhouette_score(
        bootstrap_X,
        bootstrap_labels,
        sample_size=None,
        random_state=RANDOM_SEED + bootstrap_idx,
    )

phase18_valid_silhouette = phase18_silhouette_samples[
    ~np.isnan(phase18_silhouette_samples)
]

assert len(phase18_valid_silhouette) > 0, (
    "No valid bootstrap silhouette samples were produced."
)

phase18_silhouette_mean = float(np.mean(phase18_valid_silhouette))
phase18_silhouette_std = float(np.std(phase18_valid_silhouette))
phase18_silhouette_ci_low = float(np.percentile(phase18_valid_silhouette, 2.5))
phase18_silhouette_ci_high = float(np.percentile(phase18_valid_silhouette, 97.5))
phase18_silhouette_ci_width = float(phase18_silhouette_ci_high - phase18_silhouette_ci_low)

print(f"  Silhouette mean: {phase18_silhouette_mean:.4f}")
print(f"  Silhouette std : {phase18_silhouette_std:.4f}")
print(f"  95% CI         : [{phase18_silhouette_ci_low:.4f}, {phase18_silhouette_ci_high:.4f}]")
print()


phase18_bootstrap_summary_df = pd.DataFrame(
    [
        {
            "metric": "Bootstrap silhouette mean",
            "value": round(phase18_silhouette_mean, 4),
            "interpretation": "Giá trị silhouette trung bình qua các bootstrap samples.",
        },
        {
            "metric": "Bootstrap silhouette std",
            "value": round(phase18_silhouette_std, 4),
            "interpretation": "Độ dao động silhouette qua các bootstrap samples.",
        },
        {
            "metric": "95% CI low",
            "value": round(phase18_silhouette_ci_low, 4),
            "interpretation": "Cận dưới khoảng tin cậy 95%.",
        },
        {
            "metric": "95% CI high",
            "value": round(phase18_silhouette_ci_high, 4),
            "interpretation": "Cận trên khoảng tin cậy 95%.",
        },
        {
            "metric": "95% CI width",
            "value": round(phase18_silhouette_ci_width, 4),
            "interpretation": "CI càng hẹp thì ước lượng silhouette càng ổn định.",
        },
        {
            "metric": "Valid bootstrap samples",
            "value": int(len(phase18_valid_silhouette)),
            "interpretation": f"Số bootstrap samples hợp lệ trên tổng {phase18_n_bootstrap}.",
        },
    ]
)

display_styled_table(
    phase18_bootstrap_summary_df,
    caption="Phase 16 — Bootstrap Silhouette Confidence Interval",
)


phase18_candidate_ks = []

for adjacent_k in [FINAL_K - 1, FINAL_K + 1]:
    if adjacent_k >= 2 and adjacent_k in kmeans_search_labels:
        phase18_candidate_ks.append(int(adjacent_k))

phase18_permutation_rows = []

if len(phase18_candidate_ks) == 0:
    print("[Phase 16] No adjacent K available for permutation test.")
else:
    print(f"Permutation tests: FINAL_K={FINAL_K} vs {phase18_candidate_ks}")

    for candidate_k in phase18_candidate_ks:
        candidate_labels = np.asarray(kmeans_search_labels[candidate_k], dtype=int)

        test_result = phase18_paired_permutation_test_silhouette(
            X=X_train,
            labels_a=phase18_final_labels,
            labels_b=candidate_labels,
            n_perm=500,
            seed=RANDOM_SEED + candidate_k,
            max_samples=2000,
        )

        obs_diff = test_result["obs_diff"]
        p_value = test_result["p_value"]

        if pd.notna(p_value):
            verdict = "SIGNIFICANT" if p_value < 0.05 else "NOT SIGNIFICANT"
        else:
            verdict = test_result["test_status"]

        phase18_permutation_rows.append(
            {
                "comparison": f"K={FINAL_K} vs K={candidate_k}",
                "final_k": int(FINAL_K),
                "candidate_k": int(candidate_k),
                "obs_silhouette_diff": round(float(obs_diff), 6) if pd.notna(obs_diff) else np.nan,
                "p_value": round(float(p_value), 6) if pd.notna(p_value) else np.nan,
                "alpha": 0.05,
                "n_eval_samples": int(test_result["n_eval_samples"]),
                "verdict": verdict,
                "test_status": test_result["test_status"],
            }
        )

        print(
            f"  K={FINAL_K} vs K={candidate_k}: "
            f"diff={obs_diff:.4f}, p={p_value:.4f}, verdict={verdict}"
            if pd.notna(obs_diff) and pd.notna(p_value)
            else f"  K={FINAL_K} vs K={candidate_k}: {test_result['test_status']}"
        )


phase18_permutation_df = pd.DataFrame(phase18_permutation_rows)

if len(phase18_permutation_df) > 0:
    display_styled_table(
        phase18_permutation_df,
        caption="Phase 16 — Permutation Test: FINAL_K vs Adjacent K",
    )
else:
    display(
        Markdown(
            """
### Phase 16 — Permutation Test

Không có K lân cận hợp lệ để kiểm định permutation.
"""
        )
    )


phase18_permutation_text = "_Không có permutation test nào được chạy._"

if len(phase18_permutation_df) > 0:
    phase18_permutation_text_lines = []

    for _, row in phase18_permutation_df.iterrows():
        p_value_text = (
            f"{row['p_value']:.4f}"
            if pd.notna(row["p_value"])
            else "N/A"
        )

        diff_text = (
            f"{row['obs_silhouette_diff']:.4f}"
            if pd.notna(row["obs_silhouette_diff"])
            else "N/A"
        )

        phase18_permutation_text_lines.append(
            f"- `{row['comparison']}`: diff = `{diff_text}`, "
            f"p-value = `{p_value_text}`, verdict = **{row['verdict']}**."
        )

    phase18_permutation_text = "\n".join(phase18_permutation_text_lines)


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(
    phase18_valid_silhouette,
    bins=30,
    color=phase18_style("blue", "#0B3D91"),
    alpha=0.85,
    edgecolor="white",
)

axes[0].axvline(
    phase18_silhouette_mean,
    color=phase18_style("red", "#D95F02"),
    linestyle="--",
    linewidth=2,
    label=f"Mean = {phase18_silhouette_mean:.4f}",
)

axes[0].axvline(
    phase18_silhouette_ci_low,
    color=phase18_style("green", "#1B9E77"),
    linestyle=":",
    linewidth=2,
    label=f"2.5% = {phase18_silhouette_ci_low:.4f}",
)

axes[0].axvline(
    phase18_silhouette_ci_high,
    color=phase18_style("green", "#1B9E77"),
    linestyle=":",
    linewidth=2,
    label=f"97.5% = {phase18_silhouette_ci_high:.4f}",
)

axes[0].set_title(
    f"Bootstrap Distribution of Silhouette — K={FINAL_K}",
    fontweight="bold",
)
axes[0].set_xlabel("Silhouette")
axes[0].set_ylabel("Frequency")
axes[0].legend()
axes[0].grid(alpha=0.25)


if len(phase18_permutation_df) > 0:
    phase18_plot_p_values = pd.to_numeric(
        phase18_permutation_df["p_value"],
        errors="coerce",
    )

    phase18_plot_df = phase18_permutation_df.copy()
    phase18_plot_df["p_value_numeric"] = phase18_plot_p_values

    phase18_plot_df = phase18_plot_df.dropna(subset=["p_value_numeric"])

    if len(phase18_plot_df) > 0:
        phase18_bar_colors = [
            phase18_style("red", "#D95F02")
            if p_value < 0.05
            else phase18_style("green", "#1B9E77")
            for p_value in phase18_plot_df["p_value_numeric"]
        ]

        axes[1].bar(
            phase18_plot_df["comparison"],
            phase18_plot_df["p_value_numeric"],
            color=phase18_bar_colors,
            alpha=0.85,
        )

        axes[1].axhline(
            0.05,
            color=phase18_style("red", "#D95F02"),
            linestyle="--",
            linewidth=2,
            label="α = 0.05",
        )

        axes[1].set_title(
            "Permutation Test p-values — FINAL_K vs Adjacent K",
            fontweight="bold",
        )
        axes[1].set_ylabel("p-value")
        axes[1].set_xlabel("Comparison")
        axes[1].legend()
        axes[1].grid(axis="y", alpha=0.25)
        axes[1].tick_params(axis="x", rotation=15)
    else:
        axes[1].text(
            0.5,
            0.5,
            "No valid p-values",
            ha="center",
            va="center",
            transform=axes[1].transAxes,
            fontsize=12,
            fontweight="bold",
        )
        axes[1].axis("off")
else:
    axes[1].text(
        0.5,
        0.5,
        "No permutation tests run",
        ha="center",
        va="center",
        transform=axes[1].transAxes,
        fontsize=12,
        fontweight="bold",
    )
    axes[1].axis("off")

fig.suptitle(
    "Phase 16 — Statistical Significance Tests",
    fontsize=13,
    fontweight="bold",
)
fig.tight_layout()

phase18_plot_path = save_current_figure("phase18_statistical_significance.png")
plt.show()


phase18_ci_stability_verdict = (
    "Ổn định"
    if phase18_silhouette_ci_width < 0.10
    else "Cần xem xét thêm"
)

phase18_any_significant = bool(
    len(phase18_permutation_df) > 0
    and pd.to_numeric(
        phase18_permutation_df["p_value"],
        errors="coerce",
    ).lt(0.05).any()
)

phase18_significance_verdict = (
    "Có ít nhất một khác biệt có ý nghĩa thống kê so với K lân cận."
    if phase18_any_significant
    else "Chưa có bằng chứng mạnh rằng FINAL_K khác biệt có ý nghĩa thống kê so với K lân cận."
)

display(
    Markdown(
        f"""
### Phase 16 — Kết luận Statistical Significance

#### Bootstrap CI cho Silhouette tại FINAL_K = `{FINAL_K}`

- **Mean**: `{phase18_silhouette_mean:.4f}`
- **Std**: `{phase18_silhouette_std:.4f}`
- **95% CI**: `[{phase18_silhouette_ci_low:.4f}, {phase18_silhouette_ci_high:.4f}]`
- **CI width**: `{phase18_silhouette_ci_width:.4f}`
- **Đánh giá độ ổn định CI**: **{phase18_ci_stability_verdict}**

#### Permutation Test

{phase18_permutation_text}

**Kết luận chung:** {phase18_significance_verdict}
"""
    )
)


phase18_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 15 completed before Phase 16",
            "value": bool(phase18_has_phase17_complete),
            "critical": True,
        },
        {
            "check": "Training matrix is available",
            "value": bool(isinstance(X_train_processed, np.ndarray) and X_train_processed.shape[0] > 0),
            "critical": True,
        },
        {
            "check": "FINAL_K labels exist",
            "value": bool(FINAL_K in kmeans_search_labels),
            "critical": True,
        },
        {
            "check": "FINAL_K label vector matches train rows",
            "value": bool(len(phase18_final_labels) == n_train),
            "critical": True,
        },
        {
            "check": "Bootstrap produced valid samples",
            "value": bool(len(phase18_valid_silhouette) > 0),
            "critical": True,
        },
        {
            "check": "Bootstrap confidence interval is valid",
            "value": bool(phase18_silhouette_ci_high >= phase18_silhouette_ci_low),
            "critical": True,
        },
        {
            "check": "Permutation table exists or no adjacent K available",
            "value": bool(isinstance(phase18_permutation_df, pd.DataFrame)),
            "critical": True,
        },
    ]
)

phase18_critical_ok = bool(
    phase18_quality_check_df.loc[
        phase18_quality_check_df["critical"],
        "value",
    ].all()
)

phase18_failed_quality_check_df = phase18_quality_check_df[
    phase18_quality_check_df["value"] == False
].copy()

assert phase18_critical_ok, (
    "Phase 16 critical quality checks failed. "
    "Inspect phase18_failed_quality_check_df."
)

if len(phase18_failed_quality_check_df) > 0:
    display_styled_table(
        phase18_failed_quality_check_df,
        caption="Phase 16 — Failed Quality Checks",
    )

display_styled_table(
    phase18_quality_check_df,
    caption="Phase 16 — Quality Checks",
)


if phase18_logging_available:
    phase18_log_md, phase18_log_json = phase_log.write_phase_log(
        phase_id="phase_16",
        hypothesis=(
            f"FINAL_K={FINAL_K} cần có silhouette ổn định qua bootstrap "
            "và nên có bằng chứng thống kê khi so sánh với K lân cận. "
            "Nếu CI quá rộng hoặc p-value lớn, lựa chọn K cần được xem xét cùng stability và business interpretability."
        ),
        configuration={
            "FINAL_K": int(FINAL_K),
            "n_bootstrap": int(phase18_n_bootstrap),
            "bootstrap_sample_size": int(phase18_bootstrap_sample_size),
            "n_permutation": 500,
            "alpha": 0.05,
            "candidate_ks_tested": phase18_candidate_ks,
            "permutation_test_type": "paired sign-flip test on per-sample silhouette differences",
        },
        data_setup={
            "X_train_shape": tuple(X_train_processed.shape),
            "n_train_samples": int(n_train),
            "valid_bootstrap_samples": int(len(phase18_valid_silhouette)),
        },
        result={
            "bootstrap": {
                "silhouette_mean": round(phase18_silhouette_mean, 6),
                "silhouette_std": round(phase18_silhouette_std, 6),
                "ci_95_low": round(phase18_silhouette_ci_low, 6),
                "ci_95_high": round(phase18_silhouette_ci_high, 6),
                "ci_95_width": round(phase18_silhouette_ci_width, 6),
                "n_valid_resamples": int(len(phase18_valid_silhouette)),
            },
            "permutation_tests": phase18_permutation_df.to_dict(orient="records"),
            "ci_stability_verdict": phase18_ci_stability_verdict,
            "significance_verdict": phase18_significance_verdict,
            "plot_saved": "phase18_statistical_significance.png",
        },
        conclusion=(
            f"FINAL_K={FINAL_K} có bootstrap silhouette mean={phase18_silhouette_mean:.4f}, "
            f"95% CI=[{phase18_silhouette_ci_low:.4f}, {phase18_silhouette_ci_high:.4f}], "
            f"CI width={phase18_silhouette_ci_width:.4f}. "
            f"{phase18_significance_verdict}"
        ),
        insights=[
            (
                f"Bootstrap CI width = {phase18_silhouette_ci_width:.4f}; "
                f"đánh giá: {phase18_ci_stability_verdict}."
            ),
            (
                "Permutation test so sánh FINAL_K với K lân cận bằng per-sample silhouette, "
                "giúp bổ sung bằng chứng thống kê cho lựa chọn K."
            ),
            (
                "Kết quả significance không nên dùng một mình; cần kết hợp với Phase 13 selection score, "
                "Phase 14 bias-variance và Phase 15 stability."
            ),
        ],
    )

    display(
        Markdown(
            f"""
### Phase 16 log files

- `{phase18_log_md.name}`
- `{phase18_log_json.name}`
"""
        )
    )
else:
    phase18_log_md = None
    phase18_log_json = None

    display(
        Markdown(
            """
### Phase 16 log

Không ghi phase log vì module `phase_log` chưa được import hoặc chưa khả dụng.
"""
        )
    )


phase18_runtime = round(time.time() - phase18_start, 2)

phase18_runtime_df = pd.DataFrame(
    [
        {
            "phase": "Phase 16",
            "runtime_seconds": phase18_runtime,
            "status": "Complete",
        }
    ]
)

display_styled_table(
    phase18_runtime_df,
    caption="Phase 16 — Runtime Summary",
)

phase9_7_sil_samples = phase18_silhouette_samples
phase9_7_valid_sil = phase18_valid_silhouette
phase9_7_perm_rows = phase18_permutation_rows
phase9_7_perm_df = phase18_permutation_df
phase9_7_bootstrap_summary_df = phase18_bootstrap_summary_df
phase9_7_quality_check_df = phase18_quality_check_df
phase9_7_failed_quality_check_df = phase18_failed_quality_check_df
phase9_7_log_md = phase18_log_md
phase9_7_log_json = phase18_log_json
phase9_7_runtime = phase18_runtime

sil_samples = phase18_silhouette_samples
valid_sil = phase18_valid_silhouette
sil_mean = phase18_silhouette_mean
sil_std = phase18_silhouette_std
sil_ci_low = phase18_silhouette_ci_low
sil_ci_high = phase18_silhouette_ci_high

PHASE_18_COMPLETE = True

PHASE_9_7_COMPLETE = True

print(f"\nPhase 16 loaded successfully.")
print(f"[Phase 16 runtime: {phase18_runtime}s]")
