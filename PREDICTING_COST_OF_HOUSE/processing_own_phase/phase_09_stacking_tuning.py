required = ["PHASE_8_COMPLETE", "HousePriceStackingEnsemble"]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 9 requires previous objects first. Missing: {missing}"

stacking_tuning_model_params = {
    "lightgbm": {
        "n_estimators": 350,
        "max_iter": 250,
    },
    "random_forest": {
        "n_estimators": 220,
    },
    "catboost": {
        "iterations": 350,
        "n_estimators": 250,
    },
    "xgboost": {
        "n_estimators": 350,
        "max_iter": 250,
    },
}

stacking_param_grid = [
    {
        "meta_model_type": "ridge",
        "passthrough": True,
        "n_splits": 3,
        "meta_alphas": (0.1, 1.0, 10.0, 100.0),
        "use_log_target": False,
    },
    {
        "meta_model_type": "ridge",
        "passthrough": True,
        "n_splits": 3,
        "meta_alphas": (0.1, 1.0, 10.0, 100.0),
        "use_log_target": True,
    },
    {
        "meta_model_type": "ridge",
        "passthrough": False,
        "n_splits": 3,
        "meta_alphas": (0.1, 1.0, 10.0, 100.0),
        "use_log_target": False,
    },
    {
        "meta_model_type": "ridge",
        "passthrough": False,
        "n_splits": 3,
        "meta_alphas": (0.1, 1.0, 10.0, 100.0),
        "use_log_target": True,
    },
]

stacking_rows = []
stacking_models = {}
for idx, params in enumerate(stacking_param_grid, start=1):
    stack_regressor = HousePriceStackingEnsemble(
        random_state=RANDOM_STATE,
        meta_model_type=params["meta_model_type"],
        passthrough=params["passthrough"],
        n_splits=params["n_splits"],
        meta_alphas=params["meta_alphas"],
        model_params=stacking_tuning_model_params,
        use_log_target=params["use_log_target"],
        clip_predictions=True,
        n_jobs=1,
    )
    model = build_model_pipeline(stack_regressor)
    model.fit(X_train, y_train)
    valid_pred = model.predict(X_valid)
    train_pred = model.predict(X_train)
    valid_metrics = evaluate_regression(y_valid, valid_pred)
    train_metrics = evaluate_regression(y_train, train_pred)
    key = f"stacking_{idx}"
    stacking_models[key] = model
    stacking_rows.append({
        "candidate": key,
        **params,
        "validation_RMSE": valid_metrics["RMSE"],
        "validation_MAE": valid_metrics["MAE"],
        "validation_R2": valid_metrics["R2"],
        "validation_MAPE_percent": valid_metrics["MAPE_percent"],
        "train_RMSE": train_metrics["RMSE"],
        "train_R2": train_metrics["R2"],
    })

stacking_results_df = pd.DataFrame(stacking_rows).sort_values("validation_RMSE")
display_styled_table(stacking_results_df, caption="Phase 9 — Stacking Ensemble Tuning Results", max_rows=None)

best_stacking_row = stacking_results_df.iloc[0].to_dict()
best_stacking_key = best_stacking_row["candidate"]
best_stacking_model = stacking_models[best_stacking_key]

comparison_rows = baseline_results_df[["model", "validation_RMSE", "validation_MAE", "validation_R2", "validation_MAPE_percent"]].copy()
comparison_rows["model_type"] = "Base learner"
best_stack_summary = pd.DataFrame([{
    "model": "Stacking Ensemble",
    "validation_RMSE": best_stacking_row["validation_RMSE"],
    "validation_MAE": best_stacking_row["validation_MAE"],
    "validation_R2": best_stacking_row["validation_R2"],
    "validation_MAPE_percent": best_stacking_row["validation_MAPE_percent"],
    "model_type": "Stacking",
}])
model_selection_df = pd.concat([comparison_rows, best_stack_summary], ignore_index=True).sort_values("validation_RMSE")
display_styled_table(model_selection_df, caption="Phase 9 — Base Models vs Best Stacking Ensemble", max_rows=None)

best_overall_row = model_selection_df.iloc[0].to_dict()
display_info_box(
    "Phase 9 model-selection rule: final training will use the lowest validation RMSE model. "
    "Stacking is kept as an ensemble candidate, but it is not forced if a base learner is stronger."
)

PHASE_9_COMPLETE = True
