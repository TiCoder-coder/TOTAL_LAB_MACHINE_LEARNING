# Working with AI - Phase 27: Inference / Scoring Layer

## Mục tiêu của phase

Tạo bước inference cuối pipeline để scoring khách hàng mới bằng final K-Means model mà không refit bất kỳ object nào.

## Script tương ứng

Phase 27 được thực thi trong [processing_own_phase/phase_27_inference.py](../processing_own_phase/phase_27_inference.py).

## AI đã hỗ trợ gì

AI hỗ trợ đóng gói logic inference thành helper function rõ ràng, dùng lại đúng các object đã fit trên train:

- Phase 5 feature engineer.
- Phase 8 preprocessor.
- Phase 8 PCA nếu được chọn cho clustering.
- Phase 18 final K-Means model.

## Script thực hiện gì

- Kiểm tra inference readiness.
- Tạo schema contract cho raw customer data mới.
- Tạo function `customer_cluster_predict(new_customer_raw_df, source_name="...")`.
- Tạo function `customer_cluster_predict_detailed(...)` để trả thêm engineered data và model matrix.
- Chạy demo inference trên một raw split có sẵn.
- Gắn cluster với persona, recommended strategy, preferred message, KPI và activation channel nếu có.
- Lưu prediction demo, schema, quality checks và usage note.

## Input chính

- Raw customer dataframe mới có cùng schema với dữ liệu training.
- `phase5_feature_engineer`
- `phase7_preprocessor`
- `phase7_pca_for_clustering` nếu Phase 8 chọn PCA.
- `final_kmeans_model`
- `phase15_persona_df`
- `phase15_recommendation_df`

## Output chính

- `customer_cluster_predict`
- `customer_cluster_predict_detailed`
- `phase29_inference_schema_df`
- `phase29_sample_inference_predictions_df`
- `phase29_inference_distribution_df`
- `phase29_confidence_summary_df`
- `output/artifacts/phase29_inference_usage.md`

## Ghi chú trình bày

`Confidence_Proxy` không phải xác suất. Nó là margin diagnostic giữa centroid gần nhất và centroid gần thứ hai; càng cao thì assignment càng rõ.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science
