required = [
    "PHASE_11_COMPLETE",
    "X_train",
    "y_train",
    "X_valid",
    "y_valid",
    "X_train_valid",
    "y_train_valid",
    "X_test",
    "y_test",
    "RANDOM_STATE",
    "FIGURE_DIR",
    "LinearRegression",
    "Ridge",
    "Lasso",
    "ElasticNet",
    "TransformedTargetRegressor",
    "build_model_pipeline",
    "evaluate_regression",
    "display_section",
    "display_info_box",
    "display_styled_table",
    "plot_actual_vs_predicted",
    "plot_residuals",
    "save_current_figure",
    "clone",
    "STYLE",
]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 12 requires previous objects first. Missing: {missing}"


display_section(
    "Phase 12 - Linear Regression Tuning, Training and Evaluation",
    "Train a linear-model branch beside the stacking ensemble, using the same feature engineering and preprocessing pipeline.",
)


def _linear_target_wrapper(estimator, use_log_target: bool):
    if not use_log_target:
        return estimator
    return TransformedTargetRegressor(
        regressor=estimator,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def _clip_price_predictions(predictions):
    return np.maximum(np.asarray(predictions, dtype=float), 0.0)


linear_candidate_specs = []

for use_log_target in [False, True]:
    target_label = "log1p_target" if use_log_target else "raw_target"
    linear_candidate_specs.append({
        "candidate": f"LinearRegression__{target_label}",
        "family": "LinearRegression",
        "alpha": "-",
        "l1_ratio": "-",
        "use_log_target": use_log_target,
        "estimator": _linear_target_wrapper(LinearRegression(), use_log_target),
    })

    for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]:
        linear_candidate_specs.append({
            "candidate": f"Ridge_alpha_{alpha:g}__{target_label}",
            "family": "Ridge",
            "alpha": alpha,
            "l1_ratio": "-",
            "use_log_target": use_log_target,
            "estimator": _linear_target_wrapper(Ridge(alpha=alpha), use_log_target),
        })

    for alpha in [0.1, 1.0, 10.0, 100.0]:
        linear_candidate_specs.append({
            "candidate": f"Lasso_alpha_{alpha:g}__{target_label}",
            "family": "Lasso",
            "alpha": alpha,
            "l1_ratio": "-",
            "use_log_target": use_log_target,
            "estimator": _linear_target_wrapper(
                Lasso(alpha=alpha, max_iter=30000, random_state=RANDOM_STATE),
                use_log_target,
            ),
        })

    for alpha in [0.1, 1.0, 10.0, 100.0]:
        for l1_ratio in [0.2, 0.5, 0.8]:
            linear_candidate_specs.append({
                "candidate": f"ElasticNet_alpha_{alpha:g}_l1_{l1_ratio:g}__{target_label}",
                "family": "ElasticNet",
                "alpha": alpha,
                "l1_ratio": l1_ratio,
                "use_log_target": use_log_target,
                "estimator": _linear_target_wrapper(
                    ElasticNet(
                        alpha=alpha,
                        l1_ratio=l1_ratio,
                        max_iter=30000,
                        random_state=RANDOM_STATE,
                    ),
                    use_log_target,
                ),
            })


linear_tuning_rows = []
linear_candidate_models = {}

for spec in linear_candidate_specs:
    model = build_model_pipeline(clone(spec["estimator"]))
    model.fit(X_train, y_train)

    train_pred = _clip_price_predictions(model.predict(X_train))
    valid_pred = _clip_price_predictions(model.predict(X_valid))
    train_metrics = evaluate_regression(y_train, train_pred, model_name=spec["candidate"])
    valid_metrics = evaluate_regression(y_valid, valid_pred, model_name=spec["candidate"])

    linear_candidate_models[spec["candidate"]] = model
    linear_tuning_rows.append({
        "candidate": spec["candidate"],
        "family": spec["family"],
        "alpha": spec["alpha"],
        "l1_ratio": spec["l1_ratio"],
        "use_log_target": spec["use_log_target"],
        "validation_RMSE": valid_metrics["RMSE"],
        "validation_MAE": valid_metrics["MAE"],
        "validation_R2": valid_metrics["R2"],
        "validation_MAPE_percent": valid_metrics["MAPE_percent"],
        "train_RMSE": train_metrics["RMSE"],
        "train_R2": train_metrics["R2"],
    })

linear_tuning_results_df = (
    pd.DataFrame(linear_tuning_rows)
    .sort_values("validation_RMSE")
    .reset_index(drop=True)
)
display_styled_table(
    linear_tuning_results_df,
    caption="Phase 12 - Linear Regression Validation Tuning Results",
    max_rows=None,
)

best_linear_row = linear_tuning_results_df.iloc[0].to_dict()
best_linear_candidate = best_linear_row["candidate"]
best_linear_spec = next(spec for spec in linear_candidate_specs if spec["candidate"] == best_linear_candidate)

linear_regression_model = build_model_pipeline(clone(best_linear_spec["estimator"]))
linear_regression_model.fit(X_train_valid, y_train_valid)

linear_train_valid_pred = _clip_price_predictions(linear_regression_model.predict(X_train_valid))
linear_test_pred = _clip_price_predictions(linear_regression_model.predict(X_test))
linear_train_valid_metrics = evaluate_regression(
    y_train_valid,
    linear_train_valid_pred,
    model_name="Linear Regression train+valid",
)
linear_test_metrics = evaluate_regression(
    y_test,
    linear_test_pred,
    model_name="Linear Regression test",
)

linear_final_config_df = pd.DataFrame([
    {"parameter": "selection_rule", "value": "Lowest validation RMSE among linear candidates"},
    {"parameter": "best_linear_candidate", "value": best_linear_candidate},
    {"parameter": "family", "value": best_linear_row["family"]},
    {"parameter": "alpha", "value": best_linear_row["alpha"]},
    {"parameter": "l1_ratio", "value": best_linear_row["l1_ratio"]},
    {"parameter": "use_log_target", "value": bool(best_linear_row["use_log_target"])},
    {"parameter": "training_rows", "value": len(X_train_valid)},
])
display_styled_table(
    linear_final_config_df,
    caption="Phase 12 - Best Linear Regression Configuration",
    max_rows=None,
)

linear_test_metrics_df = pd.DataFrame([
    {"metric": "MAE", "value": linear_test_metrics["MAE"], "meaning": "Average absolute prediction error in house-price units."},
    {"metric": "RMSE", "value": linear_test_metrics["RMSE"], "meaning": "Large-error-sensitive average error."},
    {"metric": "R2", "value": linear_test_metrics["R2"], "meaning": "Explained variance on the held-out test set."},
    {"metric": "MAPE (%)", "value": linear_test_metrics["MAPE_percent"], "meaning": "Average absolute percentage error."},
])
display_styled_table(
    linear_test_metrics_df,
    caption="Phase 12 - Linear Regression Final Test Metrics",
    max_rows=None,
)

plot_actual_vs_predicted(
    y_test,
    linear_test_pred,
    title="Phase 12 - Linear Regression: Actual vs Predicted House Values",
    figure_dir=FIGURE_DIR,
    save_name="phase12_linear_actual_vs_predicted.png",
)
plot_residuals(
    y_test,
    linear_test_pred,
    title="Phase 12 - Linear Regression: Test Residual Diagnostics",
    figure_dir=FIGURE_DIR,
    save_name="phase12_linear_residual_diagnostics.png",
)

try:
    feature_names = linear_regression_model.named_steps["preprocessor"].get_feature_names_out()
    linear_model_step = linear_regression_model.named_steps["model"]
    coefficient_model = (
        linear_model_step.regressor_
        if hasattr(linear_model_step, "regressor_")
        else linear_model_step
    )
    coef_values = np.ravel(coefficient_model.coef_)
    if len(feature_names) == len(coef_values):
        linear_coefficients_df = (
            pd.DataFrame({
                "feature": feature_names,
                "coefficient": coef_values,
                "abs_coefficient": np.abs(coef_values),
            })
            .sort_values("abs_coefficient", ascending=False)
            .reset_index(drop=True)
        )
        display_styled_table(
            linear_coefficients_df.head(25),
            caption="Phase 12 - Top Linear Model Coefficients By Absolute Size",
            max_rows=25,
        )
    else:
        linear_coefficients_df = pd.DataFrame()
        display_info_box("Linear coefficient table skipped because feature names and coefficients have different lengths.", color="yellow")
except Exception as exc:
    linear_coefficients_df = pd.DataFrame()
    display_info_box(f"Linear coefficient table is not available: {type(exc).__name__}: {exc}", color="yellow")

PHASE_12_LINEAR_REGRESSION_COMPLETE = True
PHASE_12_COMPLETE = True
