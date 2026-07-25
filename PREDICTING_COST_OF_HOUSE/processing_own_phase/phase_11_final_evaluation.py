required = ["PHASE_10_COMPLETE", "final_model", "X_test", "y_test"]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 11 requires previous objects first. Missing: {missing}"

y_test_pred = final_model.predict(X_test)
test_metrics = evaluate_regression(y_test, y_test_pred)
test_metrics_df = pd.DataFrame([
    {"metric": "MAE", "value": test_metrics["MAE"], "meaning": "Average absolute prediction error in house-price units."},
    {"metric": "RMSE", "value": test_metrics["RMSE"], "meaning": "Large-error-sensitive average error."},
    {"metric": "R2", "value": test_metrics["R2"], "meaning": "Explained variance on the held-out test set."},
    {"metric": "MAPE (%)", "value": test_metrics["MAPE_percent"], "meaning": "Average absolute percentage error."},
])
display_styled_table(test_metrics_df, caption="Phase 11 — Final Test Metrics", max_rows=None)

plot_actual_vs_predicted(
    y_test,
    y_test_pred,
    title="Phase 11 — Actual vs Predicted House Values",
    figure_dir=FIGURE_DIR,
    save_name="phase11_actual_vs_predicted.png",
)
plot_residuals(
    y_test,
    y_test_pred,
    title="Phase 11 — Test Residual Diagnostics",
    figure_dir=FIGURE_DIR,
    save_name="phase11_residual_diagnostics.png",
)

PHASE_11_COMPLETE = True
