# phase_29 — Nhật ký thực nghiệm

**Mã phase**: `phase_29`
**Thời điểm ghi log**: `2026-07-09T23:30:41.658825`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: final K-Means segmentation can be reused for future raw customer rows by applying the exact train-fitted feature engineering, preprocessing, optional PCA, and final K-Means model without refitting.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **fit_scope**: `No refit in Phase 29`
- **inference_function**: `customer_cluster_predict(new_customer_raw_df, source_name='...')`
- **detailed_inference_function**: `customer_cluster_predict_detailed(...)`
- **pca_used_for_clustering**: `True`
- **processed_feature_count**: `3`
- **final_k**: `2`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **demo_source**: `external_test_demo`
- **demo_rows**: `12`
- **raw_schema_required_columns**:
  
  - Year_Birth
  - Education
  - Marital_Status
  - Income
  - Kidhome
  - Teenhome
  - Dt_Customer
  - Recency
  - MntWines
  - MntFruits
  - MntMeatProducts
  - MntFishProducts
  - MntSweetProducts
  - MntGoldProds
  - NumDealsPurchases
  - NumWebPurchases
  - NumCatalogPurchases
  - NumStorePurchases
  - NumWebVisitsMonth
  - AcceptedCmp1
  - AcceptedCmp2
  - AcceptedCmp3
  - AcceptedCmp4
  - AcceptedCmp5
- **optional_columns_auto_filled**:
  
  - ID
  - Response

---

## 4. Result (Kết quả)

- **quality_checks**:
  
  - {'check': 'Phase 28 completed before Phase 29', 'value': True, 'critical': True}
  - {'check': 'Feature engineer is fitted', 'value': True, 'critical': True}
  - {'check': 'Phase 8 preprocessor is fitted', 'value': True, 'critical': True}
  - {'check': 'PCA transform available when selected by Phase 8', 'value': True, 'critical': True}
  - {'check': 'Final K-Means model is fitted', 'value': True, 'critical': True}
  - {'check': 'Demo inference row count preserved', 'value': True, 'critical': True}
  - {'check': 'Demo inference produced valid clusters', 'value': True, 'critical': True}
  - {'check': 'Demo model matrix matches processed feature count', 'value': True, 'critical': True}
  - {'check': 'Persona lookup attached', 'value': True, 'critical': False}
  - {'check': 'Phase 29 does not refit feature engineer, preprocessor, PCA, or K-Means', 'value': True, 'critical': True}
- **confidence_summary**:
  
  - {'metric': 'n_scored_rows', 'value': 12.0, 'interpretation': 'Number of raw rows scored by the inference helper.'}
  - {'metric': 'observed_clusters', 'value': 2.0, 'interpretation': 'Number of clusters present in this inference batch.'}
  - {'metric': 'mean_centroid_distance', 'value': 1.2618786316957238, 'interpretation': 'Lower usually means closer to assigned centroid.'}
  - {'metric': 'median_centroid_distance', 'value': 1.327222656672844, 'interpretation': 'Typical distance from assigned centroid.'}
  - {'metric': 'mean_confidence_proxy', 'value': 0.20566111049688915, 'interpretation': 'Margin between nearest and second-nearest centroid, scaled by second-nearest distance; higher is clearer assignment.'}
  - {'metric': 'min_confidence_proxy', 'value': 0.01999411971590434, 'interpretation': 'Lowest assignment confidence in the demo batch.'}
- **demo_distribution**:
  
  - {'Cluster': 0, 'Cluster_Label': 'Cluster 0', 'customers': 6, 'percent': 50.0}
  - {'Cluster': 1, 'Cluster_Label': 'Cluster 1', 'customers': 6, 'percent': 50.0}
- **logs_saved**:
  
  - phase29_inference_schema_contract.csv
  - phase29_inference_quality_checks.csv
  - phase29_sample_inference_predictions.csv
  - phase29_sample_inference_distribution.csv
  - phase29_sample_inference_confidence_summary.csv
- **usage_doc**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase29_inference_usage.md`

---

## 5. Conclusion (Kết luận)

Phase 29 created a reusable inference helper for scoring new raw customer rows. The helper returns Cluster, Cluster_Label, distance diagnostics, persona, strategy, message, KPI, and activation channel when available.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Confidence_Proxy is not probability; it is a centroid-margin diagnostic.
- New data should be monitored for drift before trusting cluster distributions operationally.
- Inference must use the same raw schema as training feature engineering.
- Do not refit preprocessing or K-Means on a production scoring batch.

---

**File log tương ứng JSON**: `phase_29_log.json`
