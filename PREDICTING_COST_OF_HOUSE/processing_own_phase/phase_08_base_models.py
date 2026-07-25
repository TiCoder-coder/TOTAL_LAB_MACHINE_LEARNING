required = ["PHASE_7_COMPLETE", "build_model_pipeline", "evaluate_regression", "X_train", "y_train", "X_valid", "y_valid"]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 8 requires previous objects first. Missing: {missing}"

availability_df = get_available_house_price_model_status()
display_styled_table(availability_df, caption="Phase 8 — Base Model Availability")

base_models = {
    "LightGBM": create_lightgbm_regressor(random_state=RANDOM_STATE),
    "RandomForest": create_random_forest_regressor(random_state=RANDOM_STATE),
    "CatBoost": create_catboost_regressor(random_state=RANDOM_STATE),
    "XGBoost": create_xgboost_regressor(random_state=RANDOM_STATE),
}

baseline_rows = []
baseline_models = {}
for name, regressor in base_models.items():
    pipeline = build_model_pipeline(regressor)
    pipeline.fit(X_train, y_train)
    valid_pred = pipeline.predict(X_valid)
    train_pred = pipeline.predict(X_train)
    valid_metrics = evaluate_regression(y_valid, valid_pred)
    train_metrics = evaluate_regression(y_train, train_pred)
    baseline_models[name] = pipeline
    baseline_rows.append({
        "model": name,
        "validation_RMSE": valid_metrics["RMSE"],
        "validation_MAE": valid_metrics["MAE"],
        "validation_R2": valid_metrics["R2"],
        "validation_MAPE_percent": valid_metrics["MAPE_percent"],
        "train_RMSE": train_metrics["RMSE"],
        "train_R2": train_metrics["R2"],
    })

baseline_results_df = pd.DataFrame(baseline_rows).sort_values("validation_RMSE")
display_styled_table(baseline_results_df, caption="Phase 8 — Base Model Validation Comparison", max_rows=None)

fig, ax = plt.subplots(figsize=(10, 5))
plot_df = baseline_results_df.sort_values("validation_RMSE", ascending=True)
ax.barh(plot_df["model"], plot_df["validation_RMSE"], color=STYLE["blue"], alpha=0.82)
ax.set_title("Phase 8 — Validation RMSE By Base Model", fontweight="bold")
ax.set_xlabel("Validation RMSE")
ax.grid(alpha=0.25)
save_current_figure("phase8_base_model_rmse.png", FIGURE_DIR)
plt.show()

PHASE_8_COMPLETE = True
