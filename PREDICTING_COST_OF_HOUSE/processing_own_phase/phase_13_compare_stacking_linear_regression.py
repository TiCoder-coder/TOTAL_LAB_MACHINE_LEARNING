required = [
    "PHASE_12_COMPLETE",
    "HousePriceStackingEnsemble",
    "build_model_pipeline",
    "best_stacking_row",
    "stacking_tuning_model_params",
    "X_train_valid",
    "y_train_valid",
    "X_test",
    "y_test",
    "RANDOM_STATE",
    "linear_regression_model",
    "linear_test_pred",
    "linear_test_metrics",
    "best_linear_row",
    "evaluate_regression",
    "display_section",
    "display_info_box",
    "display_styled_table",
    "save_current_figure",
    "FIGURE_DIR",
    "STYLE",
]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 13 requires previous objects first. Missing: {missing}"


display_section(
    "Phase 13 - Compare Stacking Ensemble vs Linear Regression",
    "Compare held-out test metrics after both model branches have been selected on validation data.",
)


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return bool(value)


def _metric_row(model_name: str, metrics: dict, validation_rmse, source: str) -> dict:
    return {
        "model": model_name,
        "validation_RMSE_reference": validation_rmse,
        "test_MAE": metrics["MAE"],
        "test_RMSE": metrics["RMSE"],
        "test_R2": metrics["R2"],
        "test_MAPE_percent": metrics["MAPE_percent"],
        "source": source,
    }


selected_type = globals().get("selected_final_model_type", "")
if selected_type == "Stacking" and "final_model" in globals() and "y_test_pred" in globals():
    stacking_comparison_model = final_model
    stacking_test_pred = np.asarray(y_test_pred, dtype=float)
    stacking_test_metrics = (
        test_metrics
        if "test_metrics" in globals()
        else evaluate_regression(y_test, stacking_test_pred, model_name="Stacking Ensemble test")
    )
    stacking_source = "Existing final stacking model from Phase 10/11."
else:
    display_info_box(
        "The selected final model is not Stacking, so Phase 13 retrains the best Stacking configuration on train+validation for a direct comparison.",
        color="yellow",
    )
    stacking_regressor_for_comparison = HousePriceStackingEnsemble(
        random_state=RANDOM_STATE,
        meta_model_type=best_stacking_row["meta_model_type"],
        passthrough=_as_bool(best_stacking_row["passthrough"]),
        n_splits=int(best_stacking_row["n_splits"]),
        meta_alphas=best_stacking_row["meta_alphas"],
        model_params=stacking_tuning_model_params,
        use_log_target=_as_bool(best_stacking_row["use_log_target"]),
        clip_predictions=True,
        n_jobs=1,
    )
    stacking_comparison_model = build_model_pipeline(stacking_regressor_for_comparison)
    stacking_comparison_model.fit(X_train_valid, y_train_valid)
    stacking_test_pred = np.asarray(stacking_comparison_model.predict(X_test), dtype=float)
    stacking_test_metrics = evaluate_regression(
        y_test,
        stacking_test_pred,
        model_name="Stacking Ensemble test",
    )
    stacking_source = "Best stacking validation configuration retrained on train+validation."

linear_label = f"Linear Regression ({best_linear_row['family']})"

model_metric_comparison_df = pd.DataFrame([
    _metric_row(
        "Stacking Ensemble",
        stacking_test_metrics,
        best_stacking_row["validation_RMSE"],
        stacking_source,
    ),
    _metric_row(
        linear_label,
        linear_test_metrics,
        best_linear_row["validation_RMSE"],
        "Best linear validation configuration retrained on train+validation.",
    ),
]).sort_values("test_RMSE").reset_index(drop=True)

display_styled_table(
    model_metric_comparison_df,
    caption="Phase 13 - Stacking Ensemble vs Linear Regression Test Metrics",
    max_rows=None,
)

best_comparison_row = model_metric_comparison_df.iloc[0].to_dict()
comparison_winner_model = best_comparison_row["model"]

stack_rmse = float(model_metric_comparison_df.loc[
    model_metric_comparison_df["model"] == "Stacking Ensemble",
    "test_RMSE",
].iloc[0])
linear_rmse = float(model_metric_comparison_df.loc[
    model_metric_comparison_df["model"] == linear_label,
    "test_RMSE",
].iloc[0])
rmse_gap_linear_minus_stacking = linear_rmse - stack_rmse

comparison_summary_df = pd.DataFrame([
    {"item": "Best model by test RMSE", "value": comparison_winner_model},
    {"item": "Stacking test RMSE", "value": stack_rmse},
    {"item": "Linear test RMSE", "value": linear_rmse},
    {"item": "RMSE gap (Linear - Stacking)", "value": rmse_gap_linear_minus_stacking},
    {
        "item": "Interpretation",
        "value": (
            "Positive gap means Stacking has lower RMSE; negative gap means Linear Regression has lower RMSE."
        ),
    },
])
display_styled_table(
    comparison_summary_df,
    caption="Phase 13 - Comparison Summary",
    max_rows=None,
)

plot_metrics = [
    ("test_RMSE", "Test RMSE", "lower is better"),
    ("test_MAE", "Test MAE", "lower is better"),
    ("test_MAPE_percent", "Test MAPE (%)", "lower is better"),
    ("test_R2", "Test R2", "higher is better"),
]
fig, axes = plt.subplots(len(plot_metrics), 1, figsize=(10, 3.6 * len(plot_metrics)))
axes = np.asarray(axes).reshape(-1)
plot_df = model_metric_comparison_df.sort_values("model")
bar_colors = [STYLE["blue"], STYLE["green"]]

for ax, (metric_col, title, hint) in zip(axes, plot_metrics):
    bars = ax.bar(
        plot_df["model"],
        plot_df[metric_col],
        color=bar_colors[: len(plot_df)],
        alpha=0.85,
        edgecolor="white",
    )
    ax.set_title(f"Phase 13 - {title} ({hint})", fontweight="bold")
    ax.set_ylabel(title)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=8)
    for bar in bars:
        value = bar.get_height()
        label = f"{value:,.2f}" if metric_col != "test_R2" else f"{value:.4f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
        )

plt.tight_layout()
save_current_figure("phase13_stacking_vs_linear_metric_comparison.png", FIGURE_DIR)
plt.show()

comparison_predictions_df = X_test.copy()
comparison_predictions_df["actual_value"] = y_test.values
comparison_predictions_df["stacking_prediction"] = stacking_test_pred
comparison_predictions_df["linear_regression_prediction"] = linear_test_pred
comparison_predictions_df["stacking_absolute_error"] = (
    comparison_predictions_df["actual_value"] - comparison_predictions_df["stacking_prediction"]
).abs()
comparison_predictions_df["linear_absolute_error"] = (
    comparison_predictions_df["actual_value"] - comparison_predictions_df["linear_regression_prediction"]
).abs()

PHASE_13_MODEL_COMPARISON_COMPLETE = True
PHASE_13_COMPLETE = True
