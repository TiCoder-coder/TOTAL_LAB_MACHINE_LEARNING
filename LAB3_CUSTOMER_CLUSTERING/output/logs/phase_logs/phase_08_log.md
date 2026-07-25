# phase_08 — Nhật ký thực nghiệm

**Mã phase**: `phase_08`
**Thời điểm ghi log**: `2026-07-10T02:40:04.819872`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: low silhouette should be improved through validation-only experiments over balanced feature subsets, skew/outlier-aware preprocessing, optional PCA retained spaces, using one fixed reference K without tuning on test.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **selection_scope**: `Validation only`
- **test_usage**: `Transformed for later diagnostics/evaluation only; not used in Phase 8 selection`
- **feature_subsets**:
  
  - S0_phase7_original
  - S1_balanced_core
  - S2_log_value_core
  - S3_compact_business
  - S4_channel_mix
  - S5_outlier_flags
  - S6_broad_but_balanced
  - S7_phase4_ranked_plus_core
- **preprocessing_specs**:
  
  - baseline_standard
  - raw_robust
  - winsor_robust
  - log1p_robust
  - winsor_log1p_robust
  - yeo_johnson_robust
- **pca_specs**:
  
  - no_pca
  - pca_90
  - pca_95
- **reference_k**: `8`
- **k_role**: `Fixed reference only; not FINAL_K`
- **k_selection_owner**: `Phase 12 K search + Phase 13 FINAL_K selection`
- **selection_score**: `silhouette 30%, Davies-Bouldin 20%, Calinski-Harabasz 12%, Dunn 12%, balance 12%, negative silhouette 8%, stability 4%, generalization gap 2%; then penalties for too many features, missing clusters, and tiny clusters.`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **selected_features**:
  
  - Income
  - TotalSpent
  - TotalPurchases
  - Recency
  - NumWebVisitsMonth
  - Family_Size
- **rows_per_split**:
  - **train**: `1792`
- **validation**: `224`
- **internal_test**: `224`
- **external_test**: `4338`
- **augmented_test**: `4562`
- **full**: `6578`

---

## 4. Result (Kết quả)

- **selected_feature_set_id**: `S3_compact_business`
- **selected_preprocess_id**: `winsor_log1p_robust`
- **selected_pca_id**: `pca_90`
- **pca_used_for_clustering**: `True`
- **phase8_reference_k**: `8`
- **selected_validation_silhouette**: `0.29521145694101436`
- **selected_validation_davies_bouldin**: `1.0469702513367367`
- **selected_validation_dunn_index**: `0.05512235883382157`
- **selected_validation_balance_ratio**: `0.34782608695652173`
- **processed_matrix_shape**:
  - **X_train_processed**:
  
  - 1792
  - 3
- **X_val_processed**:
  
  - 224
  - 3
- **X_test_processed**:
  
  - 4562
  - 3
- **X_internal_test_processed**:
  
  - 224
  - 3
- **X_external_test_processed**:
  
  - 4338
  - 3
- **plots_saved**:
  
  - phase8_model_space_top_configs.png
  - phase8_model_space_selection_summary.png
  - phase7_preprocessing_pipeline_summary.png

---

## 5. Conclusion (Kết luận)

Phase 8 selected S3_compact_business + winsor_log1p_robust + pca_90, fixed reference K=8, validation silhouette=0.2952. Test data was not used to select this configuration. FINAL_K is selected later.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Use Phase 12/13 to make the final K decision on the selected feature space.
- If augmented-test performance remains weak while internal-test performance is acceptable, report distribution shift from Phase 5.4.
- Persona profiling should still be interpreted with original engineered features, even if PCA is selected for the model space.

---

**File log tương ứng JSON**: `phase_08_log.json`
