required = ["PHASE_5_COMPLETE", "X_train_fe", "y_train", "mutual_info_regression"]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 6 requires previous objects first. Missing: {missing}"

numeric_fe_cols = X_train_fe.select_dtypes(include=[np.number]).columns.tolist()
categorical_fe_cols = X_train_fe.select_dtypes(exclude=[np.number]).columns.tolist()

feature_diagnostic_df = pd.DataFrame([
    {"item": "Numeric features after engineering", "value": len(numeric_fe_cols)},
    {"item": "Categorical features after engineering", "value": len(categorical_fe_cols)},
    {"item": "Total engineered feature columns", "value": X_train_fe.shape[1]},
    {"item": "Missing cells after engineering", "value": int(X_train_fe.isna().sum().sum())},
])
display_styled_table(feature_diagnostic_df, caption="Phase 6 — Feature Matrix Diagnostics")

corr_feature_df = (
    X_train_fe[numeric_fe_cols]
    .join(y_train.rename(TARGET))
    .corr(numeric_only=True)[TARGET]
    .drop(TARGET)
    .sort_values(key=lambda s: s.abs(), ascending=False)
    .reset_index()
)
corr_feature_df.columns = ["feature", "correlation_with_target"]
display_styled_table(corr_feature_df, caption="Phase 6 — Numeric Feature Correlation With Target", max_rows=None)

mi_input = X_train_fe[numeric_fe_cols].copy()
mi_input = mi_input.fillna(mi_input.median(numeric_only=True))
mi_scores = mutual_info_regression(mi_input, y_train, random_state=RANDOM_STATE)
mi_df = pd.DataFrame({"feature": numeric_fe_cols, "mutual_information": mi_scores}).sort_values("mutual_information", ascending=False)
display_styled_table(mi_df, caption="Phase 6 — Mutual Information Ranking", max_rows=None)

selected_numeric_features = mi_df.head(12)["feature"].tolist()
selected_feature_summary_df = pd.DataFrame({
    "selected_numeric_feature": selected_numeric_features,
    "reason": ["Top mutual-information feature on training set"] * len(selected_numeric_features),
})
display_styled_table(selected_feature_summary_df, caption="Phase 6 — Candidate Numeric Features For Modeling", max_rows=None)

PHASE_6_COMPLETE = True
