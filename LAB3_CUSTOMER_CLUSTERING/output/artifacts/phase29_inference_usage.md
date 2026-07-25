# Phase 27 — Inference Usage

Use this helper after running Phase 1 to Phase 27 in the notebook.

```python
new_predictions_df = customer_cluster_predict(new_customer_raw_df, source_name="future_batch_001")
```

For detailed artifacts:

```python
details = customer_cluster_predict_detailed(new_customer_raw_df, source_name="future_batch_001")
predictions = details["predictions_df"]
engineered = details["engineered_df"]
model_matrix = details["model_matrix"]
```

## Important guarantees

- No object is refitted during inference.
- Raw rows are transformed with the Phase 5 feature engineer fitted on train.
- Model inputs are transformed with the Phase 8 preprocessor fitted on train.
- If Phase 8 selected PCA, inference applies the same train-fitted PCA transform.
- Final cluster labels come from the Phase 18 final K-Means model.

## Required raw schema

See `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/logs/phase_logs/phase29_inference_schema_contract.csv`.
