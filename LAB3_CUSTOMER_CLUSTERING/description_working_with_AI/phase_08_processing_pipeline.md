# Working with AI - Phase 8: Validation-Only Model-Space Improvement Search

## Mục tiêu của phase

Tìm cấu hình feature/preprocessing/PCA tốt hơn cho K-Means bằng validation-only search với một K tham chiếu cố định, sau đó fit preprocessing cuối trên train và transform validation/internal test/external test/augmented test.

## Script tương ứng

Phase 8 được thực thi trong [processing_own_phase/phase_08_processing_pipeline.py](../processing_own_phase/phase_08_processing_pipeline.py).

## AI đã hỗ trợ gì

AI hỗ trợ chuyển Phase 8 từ pipeline cố định `median imputation + StandardScaler` sang thí nghiệm có kiểm soát:

- So sánh nhiều feature subsets cân bằng theo nhóm hành vi.
- Thử preprocessing chống skew/outlier: RobustScaler, winsorization train-fitted, log1p, Yeo-Johnson.
- Thử PCA retained space 90%/95% như một nhánh riêng.
- Dùng một K tham chiếu cố định chỉ để so sánh model-space; Phase 12/13 mới chịu trách nhiệm tìm và chọn FINAL_K.

## Script thực hiện gì

- Tạo candidate feature subsets.
- Tạo candidate preprocessing specs.
- Fit từng cấu hình trên train, predict validation bằng K tham chiếu cố định.
- Tính Silhouette, Davies-Bouldin, Calinski-Harabasz, Dunn, balance ratio, negative silhouette percent và stability ARI.
- Chọn cấu hình bằng composite score trên validation.
- Fit pipeline cuối trên train only.
- Transform validation, internal test, external test, augmented test và full data.

## Input chính

- `train_fe`
- `val_fe`
- `test_fe`
- `internal_test_fe`
- `external_test_fe`
- `CLUSTERING_NUMERIC_FEATURES`

## Output chính

- `phase7_model_selection_results_df`
- `phase7_selected_config_df`
- `phase7_selected_vs_original_df`
- `phase7_preprocessor`
- `phase7_pca_for_clustering`
- `X_train_processed`
- `X_val_processed`
- `X_internal_test_processed`
- `X_external_test_processed`
- `X_test_processed`
- `processed_feature_names`
- `X_train_pca`, `X_val_pca`, `X_test_pca`, `X_full_pca` cho downstream visualization only
- `PHASE8_REFERENCE_K`

## Ghi chú trình bày

Phase này là bước improve chính nhưng vẫn chống leakage: test set chỉ được transform, không dùng để chọn feature, preprocessing hay PCA. Phase này không chọn FINAL_K; K search nằm ở Phase 12 và quyết định FINAL_K nằm ở Phase 13.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science
