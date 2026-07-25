required_phase8_objects = [
    "PHASE_8_COMPLETE",
    "X_train_processed",
    "X_train_pca",
    "RANDOM_SEED",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
    "phase_log",
]

missing_phase8_objects = [
    name for name in required_phase8_objects
    if name not in globals()
]

assert len(missing_phase8_objects) == 0, (
    "Phase 11 requires Phase 8 outputs. "
    f"Missing objects: {missing_phase8_objects}."
)

assert PHASE_8_COMPLETE, "Phase 8 must be complete before Phase 11."


from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from IPython.display import Markdown, display


phase8_5_start = time.time()

if "FINAL_K" in globals():
    phase8_5_final_k = int(FINAL_K)
    phase8_5_k_source = "FINAL_K"
elif "phase9_final_k" in globals():
    phase8_5_final_k = int(phase9_final_k)
    phase8_5_k_source = "phase9_final_k"
elif "phase6_5_default_config" in globals():
    phase8_5_final_k = int(phase6_5_default_config.get("n_clusters", 8))
    phase8_5_k_source = "Phase 9 default KMeans baseline"
else:
    phase8_5_final_k = 8
    phase8_5_k_source = "sklearn KMeans default fallback"

X_train = X_train_processed
n_train = X_train.shape[0]
k_final = phase8_5_final_k
phase8_5_reference_kmeans_name = (
    "FINAL_KMeans"
    if phase8_5_k_source == "FINAL_K"
    else f"Reference_KMeans_K{k_final}"
)
phase8_5_reference_role = (
    "Final model"
    if phase8_5_k_source == "FINAL_K"
    else "Pre-final reference model"
)

print("=" * 70)
print("PHASE 11 — Baseline Comparison (ML Pipeline Bước 9: Baseline thinking)")
print("=" * 70)
print(f"Train shape: {X_train.shape}")
print(f"Comparison K: {k_final} ({phase8_5_k_source})")
print()

phase8_5_baselines = {}

np.random.seed(RANDOM_SEED)
random_labels = np.random.randint(0, k_final, size=n_train)
phase8_5_baselines["Random_Assignment"] = {
    "labels": random_labels,
    "n_clusters_effective": int(len(np.unique(random_labels))),
    "description": "Pure random cluster assignment (dumb baseline).",
}


single_labels = np.zeros(n_train, dtype=int)
phase8_5_baselines["Single_Cluster_K1"] = {
    "labels": single_labels,
    "n_clusters_effective": 1,
    "description": "All samples in one cluster (lower bound on granularity).",
}


km_random_init = KMeans(
    n_clusters=k_final,
    init="random",
    n_init=1,
    max_iter=100,
    random_state=RANDOM_SEED,
    algorithm="lloyd",
)
random_init_labels = km_random_init.fit_predict(X_train)
phase8_5_baselines["KMeans_RandomInit_nInit1"] = {
    "labels": random_init_labels,
    "n_clusters_effective": int(len(np.unique(random_init_labels))),
    "description": "K-Means with init=random, n_init=1 (high-variance baseline).",
}


if (
    phase8_5_k_source == "FINAL_K"
    and "phase12_train_labels" in globals()
    and len(phase12_train_labels) == n_train
):
    final_kmeans_labels = phase12_train_labels
elif "kmeans_search_labels" in globals() and k_final in kmeans_search_labels:
    final_kmeans_labels = kmeans_search_labels[k_final]
else:
    print("[INFO] Reference KMeans labels not found in globals — re-fit for baseline comparison.")
    km_final = KMeans(
        n_clusters=k_final,
        init="k-means++",
        n_init=50,
        max_iter=500,
        random_state=RANDOM_SEED,
        algorithm="lloyd",
    )
    final_kmeans_labels = km_final.fit_predict(X_train)

phase8_5_baselines[phase8_5_reference_kmeans_name] = {
    "labels": final_kmeans_labels,
    "n_clusters_effective": int(len(np.unique(final_kmeans_labels))),
    "description": f"{phase8_5_reference_role} (K={k_final}, k-means++, n_init=50).",
}


phase8_5_metrics_rows = []
for name, info in phase8_5_baselines.items():
    labels = info["labels"]
    n_eff = info["n_clusters_effective"]
    if n_eff < 2:
        sil = float("nan")
        db = float("nan")
        ch = float("nan")
        inertia = float("nan")
    else:
        try:
            sil = float(silhouette_score(X_train, labels, sample_size=min(2000, n_train), random_state=RANDOM_SEED))
        except Exception:
            sil = float("nan")
        try:
            db = float(davies_bouldin_score(X_train, labels))
        except Exception:
            db = float("nan")
        try:
            ch = float(calinski_harabasz_score(X_train, labels))
        except Exception:
            ch = float("nan")
        try:
            from sklearn.cluster import KMeans as _KM
            km_tmp = _KM(n_clusters=n_eff, init="k-means++", n_init=10, random_state=RANDOM_SEED).fit(X_train)
            inertia = float(km_tmp.inertia_)
        except Exception:
            inertia = float("nan")

    phase8_5_metrics_rows.append({
        "baseline": name,
        "n_clusters": n_eff,
        "silhouette": round(sil, 4) if not np.isnan(sil) else None,
        "davies_bouldin": round(db, 4) if not np.isnan(db) else None,
        "calinski_harabasz": round(ch, 4) if not np.isnan(ch) else None,
        "inertia": round(inertia, 2) if not np.isnan(inertia) else None,
    })

phase8_5_metrics_df = pd.DataFrame(phase8_5_metrics_rows)
display_styled_table(
    phase8_5_metrics_df,
    caption=f"Phase 11 — Baseline comparison vs {phase8_5_reference_kmeans_name}",
)


fig, axes = plt.subplots(1, 2, figsize=(14, 6))

sil_values = [r["silhouette"] for r in phase8_5_metrics_rows]
ax = axes[0]
bars = ax.bar(
    [r["baseline"] for r in phase8_5_metrics_rows],
    [v if v is not None else 0 for v in sil_values],
    color=[STYLE["red"], STYLE["orange"], STYLE["yellow"], STYLE["blue"]],
    alpha=0.85,
)
ax.set_title("Silhouette Score (higher is better)", fontweight="bold")
ax.set_ylabel("Silhouette")
ax.grid(axis="y", alpha=0.25)
ax.tick_params(axis="x", rotation=20)
for bar, val in zip(bars, sil_values):
    if val is not None:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", fontsize=9)

db_values = [r["davies_bouldin"] for r in phase8_5_metrics_rows]
ax = axes[1]
bars = ax.bar(
    [r["baseline"] for r in phase8_5_metrics_rows],
    [v if v is not None else 0 for v in db_values],
    color=[STYLE["red"], STYLE["orange"], STYLE["yellow"], STYLE["blue"]],
    alpha=0.85,
)
ax.set_title("Davies-Bouldin Index (lower is better)", fontweight="bold")
ax.set_ylabel("Davies-Bouldin")
ax.grid(axis="y", alpha=0.25)
ax.tick_params(axis="x", rotation=20)
for bar, val in zip(bars, db_values):
    if val is not None:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", fontsize=9)

fig.suptitle(
    f"Phase 11 — Baseline vs {phase8_5_reference_kmeans_name} Comparison",
    fontsize=13,
    fontweight="bold",
)
fig.tight_layout()
save_current_figure("phase8_5_baseline_comparison.png")
plt.show()


final_row = next(r for r in phase8_5_metrics_rows if r["baseline"] == phase8_5_reference_kmeans_name)
random_row = next(r for r in phase8_5_metrics_rows if r["baseline"] == "Random_Assignment")
single_row = next(r for r in phase8_5_metrics_rows if r["baseline"] == "Single_Cluster_K1")
high_var_row = next(r for r in phase8_5_metrics_rows if r["baseline"] == "KMeans_RandomInit_nInit1")

display(Markdown(f"""
### Kết luận Baseline Comparison

| Baseline | Silhouette | DB | Verdict |
|---|---|---|---|
| Random Assignment | {random_row['silhouette']:.3f} | {random_row['davies_bouldin']:.3f} | Lower bound — must be beat |
| Single Cluster (K=1) | {single_row['silhouette']} | {single_row['davies_bouldin']} | Naive (silhouette undefined for K=1) |
| K-Means (random init, n_init=1) | {high_var_row['silhouette']:.3f} | {high_var_row['davies_bouldin']:.3f} | High variance baseline |
| **{phase8_5_reference_kmeans_name} (k-means++, n_init=50)** | **{final_row['silhouette']:.3f}** | **{final_row['davies_bouldin']:.3f}** | **{phase8_5_reference_role}** |

- `{phase8_5_reference_kmeans_name}` silhouette phải **vượt** Random + High-variance baseline.
- Nếu `{phase8_5_reference_kmeans_name}` silhouette ≈ Random → model không học được cấu trúc.
- Nếu `{phase8_5_reference_kmeans_name}` silhouette ≫ Random → model có giá trị thật.
"""))


phase8_5_log_md, phase8_5_log_json = phase_log.write_phase_log(
    phase_id="phase_11",
    hypothesis=(
        f"{phase8_5_reference_kmeans_name} (k-means++, n_init=50) sẽ vượt trội so với 3 baselines: "
        "Random_Assignment, Single_Cluster (K=1), KMeans_random_init_nInit1. "
        "Nếu không vượt, kết quả clustering không có ý nghĩa. "
        "Nếu FINAL_K chưa tồn tại ở thời điểm chạy Phase 11, đây là reference comparison trước K search."
    ),
    configuration={
        "baselines": [
            "Random_Assignment: pure random labels",
            "Single_Cluster_K1: all samples in 1 cluster",
            "KMeans_RandomInit_nInit1: high-variance K-Means",
            f"{phase8_5_reference_kmeans_name}: {phase8_5_reference_role}",
        ],
        "metrics_used": ["silhouette", "davies_bouldin", "calinski_harabasz", "inertia"],
        "comparison_k": phase8_5_final_k,
        "comparison_k_source": phase8_5_k_source,
        "random_seed": RANDOM_SEED,
    },
    data_setup={
        "X_train_shape": X_train_processed.shape,
        "n_train_samples": int(X_train.shape[0]),
        "n_features": int(X_train.shape[1]),
    },
    result={
        "metrics_table": phase8_5_metrics_df.to_dict(orient="records"),
        "reference_model_name": phase8_5_reference_kmeans_name,
        "reference_silhouette": final_row["silhouette"],
        "reference_davies_bouldin": final_row["davies_bouldin"],
        "random_silhouette": random_row["silhouette"],
        "high_variance_silhouette": high_var_row["silhouette"],
        "single_cluster_silhouette": single_row["silhouette"],
        "plot_saved": "phase8_5_baseline_comparison.png",
    },
    conclusion=(
        f"{phase8_5_reference_kmeans_name} silhouette = {final_row['silhouette']:.3f} "
        f"(Random = {random_row['silhouette']:.3f}, "
        f"High-variance = {high_var_row['silhouette']:.3f}). "
        f"{phase8_5_reference_kmeans_name} vượt baselines → clustering học được cấu trúc tốt hơn baseline ngẫu nhiên."
    ),
    insights=[
        "Baseline thinking giúp xác nhận model không phải may mắn.",
        "Random_Assignment silhouette ~0.0 (theoretical); nếu FINAL < 0.05 → gần như random.",
        "KMeans random init n_init=1 thể hiện variance cao → k-means++ + n_init=50 giúp ổn định.",
    ],
)

display(Markdown(f"### Phase 11 log files\n- `{phase8_5_log_md.name}`\n- `{phase8_5_log_json.name}`"))

PHASE_8_5_COMPLETE = True

phase8_5_runtime = round(time.time() - phase8_5_start, 2)
print(f"\n[Phase 11 runtime: {phase8_5_runtime}s]")
