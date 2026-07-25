required = ["PHASE_15_COMPLETE", "final_model", "X_test"]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 16 requires previous objects first. Missing: {missing}"

sample_houses = X_test.head(5).copy()
sample_predictions = final_model.predict(sample_houses)
sample_output_df = sample_houses.copy()
sample_output_df["predicted_median_house_value"] = sample_predictions
lead_cols = ["predicted_median_house_value"]
if "median_income" in sample_output_df.columns:
    lead_cols.append("median_income")
ordered_cols = lead_cols + [col for col in sample_output_df.columns if col not in lead_cols]
display_styled_table(sample_output_df[ordered_cols].head(5), caption="Phase 16 — Sample Inference Predictions", max_rows=5)

manual_sample = pd.DataFrame([{
    "longitude": -122.23,
    "latitude": 37.88,
    "housing_median_age": 35.0,
    "total_rooms": 2400.0,
    "total_bedrooms": 450.0,
    "population": 900.0,
    "households": 420.0,
    "median_income": 5.5,
    "ocean_proximity": "NEAR BAY" if "ocean_proximity" in X_test.columns else None,
}])
manual_sample = manual_sample[[col for col in X_test.columns if col in manual_sample.columns]]
for col in X_test.columns:
    if col not in manual_sample.columns:
        if col in X_test.select_dtypes(include=[np.number]).columns:
            manual_sample[col] = X_test[col].median()
        else:
            manual_sample[col] = X_test[col].mode(dropna=True).iloc[0]
manual_sample = manual_sample[X_test.columns]
manual_prediction = final_model.predict(manual_sample)[0]
manual_output_df = manual_sample.copy()
manual_output_df["predicted_median_house_value"] = manual_prediction
display_styled_table(manual_output_df, caption="Phase 16 — Manual House Example Prediction", max_rows=1)

PHASE_16_COMPLETE = True
