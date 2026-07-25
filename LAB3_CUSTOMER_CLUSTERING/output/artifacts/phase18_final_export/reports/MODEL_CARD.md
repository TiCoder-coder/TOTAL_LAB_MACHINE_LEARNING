# Customer Clustering Final Model Card

## Project
- Project name: CUSTOMER CLUSTERING
- Phase: Phase 25 — Final Artifact Export
- Created at: 2026-07-10T02:41:21.944003

## Final decision
- Selected final model: K-Means
- Decision mode: K-Means only
- Final number of clusters: 2
- Random seed: 42

## Main outputs
- Final model package: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/models/customer_clustering_final_package.joblib`
- Lightweight K-Means model: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/models/customer_clustering_final_kmeans_model.joblib`
- Cluster profile: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/tables/phase15_cluster_profile.csv`
- Persona table: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/tables/phase15_persona.csv`
- Marketing recommendations: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/tables/phase15_marketing_recommendations.csv`
- K-Means test-only summary: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/tables/phase25_kmeans_test_summary.csv`
- Final decision table: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/tables/phase17_kmeans_final_decision.csv`

## Usage note
This package is designed for the Customer Clustering notebook pipeline.  
For correct prediction on future data, use the same feature engineering and preprocessing objects saved inside the final package when available.

## Important limitation
Cluster labels are behavioral segments, not ground-truth classes.  
They should be interpreted together with the persona table, stability check, and business recommendations.
