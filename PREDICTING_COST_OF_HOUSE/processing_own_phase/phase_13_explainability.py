required = ["PHASE_12_COMPLETE", "final_model", "X_test", "y_test"]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 13 requires previous objects first. Missing: {missing}"

model_step = final_model.named_steps.get("model", final_model) if hasattr(final_model, "named_steps") else final_model
feature_names = None
if hasattr(final_model, "named_steps") and "preprocessor" in final_model.named_steps:
    try:
        feature_names = final_model.named_steps["preprocessor"].get_feature_names_out()
    except Exception:
        feature_names = None

native_importance_df = pd.DataFrame()
try:
    native_values = np.asarray(model_step.feature_importances_, dtype=float)
    if feature_names is None or len(feature_names) != len(native_values):
        feature_names = [f"feature_{idx}" for idx in range(len(native_values))]
    native_importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": native_values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
except Exception:
    native_importance_df = pd.DataFrame()

if not native_importance_df.empty:
    display_styled_table(native_importance_df.head(25), caption="Phase 13 — Native Feature Importance From Final Stacking Model", max_rows=25)
    fig, ax = plt.subplots(figsize=(10, 8))
    plot_df = native_importance_df.head(20).sort_values("importance")
    ax.barh(plot_df["feature"], plot_df["importance"], color=STYLE["blue"], alpha=0.82)
    ax.set_title("Phase 13 — Top Native Feature Importances", fontweight="bold")
    ax.set_xlabel("Importance")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    save_current_figure("phase13_native_feature_importance.png", FIGURE_DIR)
    plt.show()
else:
    display_info_box("Native feature importance is not available for this final model configuration.")

perm_result = permutation_importance(
    final_model,
    X_test,
    y_test,
    n_repeats=5,
    random_state=RANDOM_STATE,
    scoring="neg_root_mean_squared_error",
)
permutation_importance_df = pd.DataFrame({
    "feature": X_test.columns,
    "importance_mean": perm_result.importances_mean,
    "importance_std": perm_result.importances_std,
}).sort_values("importance_mean", ascending=False)
display_styled_table(permutation_importance_df, caption="Phase 13 — Permutation Importance On Test Set", max_rows=None)

fig, ax = plt.subplots(figsize=(10, 7))
plot_df = permutation_importance_df.head(15).sort_values("importance_mean")
ax.barh(plot_df["feature"], plot_df["importance_mean"], xerr=plot_df["importance_std"], color="#2a9d8f", alpha=0.82)
ax.set_title("Phase 13 — Top Permutation Importances", fontweight="bold")
ax.set_xlabel("Increase in RMSE when feature is permuted")
ax.grid(alpha=0.25)
plt.tight_layout()
save_current_figure("phase13_permutation_importance.png", FIGURE_DIR)
plt.show()

try:
    import shap
    display_info_box("SHAP package is available. For runtime safety, this notebook keeps SHAP optional and uses native/permutation importance as the main explainability output.")
except Exception:
    display_info_box("SHAP package is not available in the current environment, so the notebook reports native and permutation importance only.")

PHASE_13_COMPLETE = True
