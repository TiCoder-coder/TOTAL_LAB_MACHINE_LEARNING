required_phase15_objects = [
    "PHASE_15_COMPLETE",
    "X_train_processed",
    "X_val_processed",
    "phase12_train_labels",
    "FINAL_K",
    "RANDOM_SEED",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
    "phase_log",
]

missing_phase15_objects = [
    name for name in required_phase15_objects
    if name not in globals()
]

assert len(missing_phase15_objects) == 0, (
    "Phase 22 requires Phase 21 outputs. "
    f"Missing objects: {missing_phase15_objects}."
)


from sklearn.ensemble import RandomForestClassifier
from IPython.display import Markdown, display


phase15_5_start = time.time()

print("=" * 70)
print("PHASE 22 — SHAP Cluster Interpreter (ML Pipeline Bước 17)")
print("=" * 70)
print(f"FINAL_K: {FINAL_K}")
print(f"X_train shape: {X_train_processed.shape}")
print()


phase15_5_feature_names = [f"feat_{i}" for i in range(X_train_processed.shape[1])]
X_train_for_shap = X_train_processed
y_train_for_shap = phase12_train_labels

print("[Phase 22] Training Random Forest proxy classifier...")
phase15_5_rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=2,
    random_state=RANDOM_SEED,
    n_jobs=-1,
    class_weight="balanced",
)
phase15_5_rf.fit(X_train_for_shap, y_train_for_shap)

phase15_5_train_acc = float(phase15_5_rf.score(X_train_for_shap, y_train_for_shap))
print(f"  RF training accuracy: {phase15_5_train_acc:.4f}")


try:
    import shap
    print("[Phase 22] Computing SHAP values (TreeExplainer)...")
    phase15_5_explainer = shap.TreeExplainer(phase15_5_rf)
    phase15_5_shap_sample_size = min(800, X_train_for_shap.shape[0])
    sample_idx = np.random.default_rng(RANDOM_SEED).choice(
        X_train_for_shap.shape[0], size=phase15_5_shap_sample_size, replace=False,
    )
    X_shap_sample = X_train_for_shap[sample_idx]
    phase15_5_shap_values = phase15_5_explainer.shap_values(X_shap_sample)

    if isinstance(phase15_5_shap_values, list):
        phase15_5_n_classes = len(phase15_5_shap_values)
    else:
        phase15_5_n_classes = phase15_5_shap_values.shape[2]

    print(f"  SHAP values shape: {np.array(phase15_5_shap_values).shape}, n_classes = {phase15_5_n_classes}")


    phase15_5_top_features_per_cluster = []
    for c in range(phase15_5_n_classes):
        if isinstance(phase15_5_shap_values, list):
            sv_c = phase15_5_shap_values[c]
        else:
            sv_c = phase15_5_shap_values[:, :, c]

        mean_abs_shap = np.abs(sv_c).mean(axis=0)
        top_idx = np.argsort(mean_abs_shap)[::-1][:10]
        for rank, feat_idx in enumerate(top_idx, start=1):
            phase15_5_top_features_per_cluster.append({
                "cluster": int(c),
                "rank": int(rank),
                "feature_index": int(feat_idx),
                "feature_name": phase15_5_feature_names[int(feat_idx)],
                "mean_abs_shap": round(float(mean_abs_shap[feat_idx]), 4),
            })

    phase15_5_top_features_df = pd.DataFrame(phase15_5_top_features_per_cluster)
    display_styled_table(
        phase15_5_top_features_df.head(20),
        caption="Phase 22 - Top 10 features per cluster (by mean |SHAP|)",
    )


    fig, ax = plt.subplots(figsize=(13, 7))

    mean_abs_per_cluster = np.zeros((phase15_5_n_classes, X_train_for_shap.shape[1]))
    for c in range(phase15_5_n_classes):
        if isinstance(phase15_5_shap_values, list):
            sv_c = phase15_5_shap_values[c]
        else:
            sv_c = phase15_5_shap_values[:, :, c]
        mean_abs_per_cluster[c] = np.abs(sv_c).mean(axis=0)

    top_global = np.argsort(mean_abs_per_cluster.mean(axis=0))[::-1][:15]
    heatmap_data = mean_abs_per_cluster[:, top_global].T
    sns.heatmap(
        heatmap_data,
        cmap="YlOrRd",
        annot=True,
        fmt=".3f",
        xticklabels=[f"Cluster {c}" for c in range(phase15_5_n_classes)],
        yticklabels=[phase15_5_feature_names[i] for i in top_global],
        ax=ax,
        cbar_kws={"label": "Mean |SHAP value|"},
    )
    ax.set_title("Phase 22 - SHAP Feature Importance per Cluster", fontweight="bold")
    ax.set_xlabel("Cluster")
    plt.tight_layout()
    save_current_figure("phase15_5_shap_cluster_importance.png")
    plt.show()

    phase15_5_log_md, phase15_5_log_json = phase_log.write_phase_log(
        phase_id="phase_22",
        hypothesis=(
            f"SHAP TreeExplainer se xac dinh duoc top features quyet dinh cluster assignment. "
            f"Random Forest proxy se dat training accuracy cao (>0.9) vi cluster co the phan biet "
            f"tot qua processed features. SHAP values giup interpret business logic cho moi cluster."
        ),
        configuration={
            "proxy_model": "RandomForestClassifier(n_estimators=200, class_weight=balanced)",
            "proxy_train_accuracy": round(phase15_5_train_acc, 4),
            "shap_explainer": "TreeExplainer",
            "shap_sample_size": phase15_5_shap_sample_size,
            "n_classes": int(phase15_5_n_classes),
            "FINAL_K": int(FINAL_K),
        },
        data_setup={
            "X_train_shape": X_train_processed.shape,
            "X_val_shape": X_val_processed.shape,
            "n_features": int(X_train_processed.shape[1]),
        },
        result={
            "rf_train_accuracy": round(phase15_5_train_acc, 4),
            "n_classes": int(phase15_5_n_classes),
            "shap_sample_size": int(phase15_5_shap_sample_size),
            "top_features_table_first_20": phase15_5_top_features_df.head(20).to_dict(orient="records"),
            "plot_saved": "phase15_5_shap_cluster_importance.png",
        },
        conclusion=(
            f"RF proxy dat training accuracy {phase15_5_train_acc:.4f}. "
            f"SHAP values giai thich duoc top features cho moi cluster (top 10/cluster)."
        ),
        insights=[
            f"RF train accuracy {phase15_5_train_acc:.4f} cho thay cluster co the phan biet tot qua features.",
            f"Top feature cho moi cluster (mean |SHAP|) duoc show trong heatmap.",
            f"SHAP giup interpret model: feature X tang/giam se lam sample co kha nang thuoc cluster Y.",
        ],
    )

    display(Markdown(f"### Phase 22 log files\n- `{phase15_5_log_md.name}`\n- `{phase15_5_log_json.name}`"))

except ImportError:
    print("[WARN] SHAP not available - skipping SHAP analysis.")
    print("[FALLBACK] Using Random Forest feature_importances_ as alternative.")

    phase15_5_importances = phase15_5_rf.feature_importances_
    top_idx = np.argsort(phase15_5_importances)[::-1][:20]
    phase15_5_rf_imp_df = pd.DataFrame({
        "feature_index": top_idx,
        "feature_name": [phase15_5_feature_names[i] for i in top_idx],
        "rf_importance": phase15_5_importances[top_idx].round(4),
    })
    display_styled_table(phase15_5_rf_imp_df, caption="Phase 22 - Top 20 RF feature importances (SHAP fallback)")

    phase15_5_log_md, phase15_5_log_json = phase_log.write_phase_log(
        phase_id="phase_22",
        hypothesis="SHAP fallback to RF feature_importances_.",
        configuration={"proxy_model": "RandomForestClassifier", "shap_available": False},
        data_setup={"X_train_shape": X_train_processed.shape},
        result={"rf_train_accuracy": round(phase15_5_train_acc, 4)},
        conclusion=f"RF training accuracy {phase15_5_train_acc:.4f}. SHAP not available.",
        insights=["Using RF feature_importances_ as fallback for interpretability."],
    )


PHASE_15_5_COMPLETE = True

phase15_5_runtime = round(time.time() - phase15_5_start, 2)
print(f"\n[Phase 22 runtime: {phase15_5_runtime}s]")
