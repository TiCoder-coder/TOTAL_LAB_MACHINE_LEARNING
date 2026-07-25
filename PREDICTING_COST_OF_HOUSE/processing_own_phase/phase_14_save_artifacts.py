required = ["PHASE_13_COMPLETE", "ARTIFACT_DIR", "OUTPUT_DIR", "final_model"]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 14 requires previous objects first. Missing: {missing}"

model_path = ARTIFACT_DIR / "house_price_stacking_ensemble.joblib"
joblib.dump(final_model, model_path, compress=3)

test_predictions_df = X_test.copy()
test_predictions_df["actual_value"] = y_test.values
test_predictions_df["predicted_value"] = y_test_pred
test_predictions_df["residual"] = test_predictions_df["actual_value"] - test_predictions_df["predicted_value"]
prediction_path = OUTPUT_DIR / "test_predictions.csv"
test_predictions_df.to_csv(prediction_path, index=False)

metrics_path = OUTPUT_DIR / "final_test_metrics.csv"
test_metrics_df.to_csv(metrics_path, index=False)

artifact_rows = [
    {"artifact": "Final model", "path": str(model_path), "role": "Reusable trained final model."},
    {"artifact": "Test predictions", "path": str(prediction_path), "role": "Actual, predicted and residual values for analysis."},
    {"artifact": "Final test metrics", "path": str(metrics_path), "role": "MAE/RMSE/R2/MAPE summary."},
    {"artifact": "Figure folder", "path": str(FIGURE_DIR), "role": "EDA, evaluation and explainability plots."},
]

if "stacking_comparison_model" in globals():
    stacking_comparison_model_path = ARTIFACT_DIR / "house_price_stacking_comparison_model.joblib"
    joblib.dump(stacking_comparison_model, stacking_comparison_model_path, compress=3)
    artifact_rows.append({
        "artifact": "Stacking comparison model",
        "path": str(stacking_comparison_model_path),
        "role": "Stacking model used for the Phase 13 comparison.",
    })

if "linear_regression_model" in globals():
    linear_model_path = ARTIFACT_DIR / "house_price_linear_regression.joblib"
    joblib.dump(linear_regression_model, linear_model_path, compress=3)
    artifact_rows.append({
        "artifact": "Linear regression model",
        "path": str(linear_model_path),
        "role": "Reusable tuned linear-regression pipeline.",
    })

if "linear_test_metrics_df" in globals():
    linear_metrics_path = OUTPUT_DIR / "linear_regression_test_metrics.csv"
    linear_test_metrics_df.to_csv(linear_metrics_path, index=False)
    artifact_rows.append({
        "artifact": "Linear regression test metrics",
        "path": str(linear_metrics_path),
        "role": "MAE/RMSE/R2/MAPE summary for linear regression.",
    })

if "comparison_predictions_df" in globals():
    comparison_prediction_path = OUTPUT_DIR / "stacking_vs_linear_predictions.csv"
    comparison_predictions_df.to_csv(comparison_prediction_path, index=False)
    artifact_rows.append({
        "artifact": "Stacking vs linear predictions",
        "path": str(comparison_prediction_path),
        "role": "Side-by-side test predictions and absolute errors.",
    })

if "model_metric_comparison_df" in globals():
    comparison_metrics_path = OUTPUT_DIR / "stacking_vs_linear_metrics.csv"
    model_metric_comparison_df.to_csv(comparison_metrics_path, index=False)
    artifact_rows.append({
        "artifact": "Stacking vs linear metrics",
        "path": str(comparison_metrics_path),
        "role": "Final comparison table for both model branches.",
    })

artifact_summary_df = pd.DataFrame(artifact_rows)
display_styled_table(artifact_summary_df, caption="Phase 14 — Saved Artifact Summary", max_rows=None)

PHASE_14_COMPLETE = True
