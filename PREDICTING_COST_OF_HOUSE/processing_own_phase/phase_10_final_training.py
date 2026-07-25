required = ["PHASE_9_COMPLETE", "best_stacking_row", "HousePriceStackingEnsemble", "build_model_pipeline"]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 10 requires previous objects first. Missing: {missing}"

X_train_valid = pd.concat([X_train, X_valid], axis=0)
y_train_valid = pd.concat([y_train, y_valid], axis=0)

best_overall_row = best_overall_row if "best_overall_row" in globals() else {
    "model": "Stacking Ensemble",
    "model_type": "Stacking",
}
selected_final_model_name = best_overall_row["model"]
selected_final_model_type = best_overall_row["model_type"]

base_model_factories = {
    "LightGBM": create_lightgbm_regressor,
    "RandomForest": create_random_forest_regressor,
    "CatBoost": create_catboost_regressor,
    "XGBoost": create_xgboost_regressor,
}

if selected_final_model_type == "Base learner":
    final_regressor = base_model_factories[selected_final_model_name](random_state=RANDOM_STATE)
else:
    final_regressor = HousePriceStackingEnsemble(
        random_state=RANDOM_STATE,
        meta_model_type=best_stacking_row["meta_model_type"],
        passthrough=bool(best_stacking_row["passthrough"]),
        n_splits=int(best_stacking_row["n_splits"]),
        meta_alphas=best_stacking_row["meta_alphas"],
        model_params=stacking_tuning_model_params if "stacking_tuning_model_params" in globals() else None,
        use_log_target=bool(best_stacking_row["use_log_target"]),
        clip_predictions=True,
        n_jobs=1,
    )

final_model = final_regressor
final_model = build_model_pipeline(final_model)
final_model.fit(X_train_valid, y_train_valid)

final_config_rows = [
    {"parameter": "model_selection_rule", "value": "Lowest validation RMSE"},
    {"parameter": "selected_final_model", "value": selected_final_model_name},
    {"parameter": "selected_final_model_type", "value": selected_final_model_type},
    {"parameter": "training_rows", "value": len(X_train_valid)},
]
if selected_final_model_type == "Stacking":
    final_config_rows.extend([
        {"parameter": "base_learners", "value": "LightGBM + RandomForest + CatBoost + XGBoost"},
        {"parameter": "meta_model_type", "value": best_stacking_row["meta_model_type"]},
        {"parameter": "passthrough", "value": bool(best_stacking_row["passthrough"])},
        {"parameter": "n_splits", "value": int(best_stacking_row["n_splits"])},
        {"parameter": "meta_alphas", "value": str(best_stacking_row["meta_alphas"])},
        {"parameter": "base_model_param_profile", "value": "Phase 9 selected tuning profile"},
        {"parameter": "use_log_target", "value": bool(best_stacking_row["use_log_target"])},
    ])

final_config_df = pd.DataFrame(final_config_rows)
display_styled_table(final_config_df, caption="Phase 10 — Final Model Configuration", max_rows=None)

PHASE_10_COMPLETE = True
