# Working With AI - Customer Clustering Documentation

Thư mục này lưu các file markdown mô tả quá trình làm việc với AI trong bài lab `CUSTOMER CLUSTERING`.

Các file trong thư mục này đã được đồng bộ với notebook `clustering/Customer_clustering.ipynb` và các script trong `processing_own_phase`. Mỗi phase dùng cùng một số thứ tự từ `phase_01` đến `phase_27`, để khi đọc notebook, source code và documentation thì không bị lệch phase.

## Phase Index

| Phase | Documentation file | Processing script | Nội dung |
|---:|---|---|---|
| 1 | [`phase_01_import_library.md`](phase_01_import_library.md) | [`phase_01_import_library.py`](../processing_own_phase/phase_01_import_library.py) | Import Libraries, Configuration and Display Helpers |
| 2 | [`phase_02_collection_split.md`](phase_02_collection_split.md) | [`phase_02_collection_split.py`](../processing_own_phase/phase_02_collection_split.py) | Data Collection and Immediate 80/10/10 Split |
| 3 | [`phase_03_data_loader.md`](phase_03_data_loader.md) | [`phase_03_data_loader.py`](../processing_own_phase/phase_03_data_loader.py) | Data Loader and Training Preview |
| 4 | [`phase_04_eda.md`](phase_04_eda.md) | [`phase_04_eda.py`](../processing_own_phase/phase_04_eda.py) | Exploratory Data Analysis on Training Set |
| 5 | [`phase_05_preprocessing_data.md`](phase_05_preprocessing_data.md) | [`phase_05_preprocessing_data.py`](../processing_own_phase/phase_05_preprocessing_data.py) | Data Cleaning and Marketing Feature Engineering |
| 5.4 | [`phase_05_4_distribution_shift_diagnostics.md`](phase_05_4_distribution_shift_diagnostics.md) | [`phase_05_4_distribution_shift_diagnostics.py`](../processing_own_phase/phase_05_4_distribution_shift_diagnostics.py) | Distribution Shift Diagnostics Before Model Tuning |
| 6 | [`phase_06_elastic_net_regularization.md`](phase_06_elastic_net_regularization.md) | [`phase_06_elastic_net_regularization.py`](../processing_own_phase/phase_06_elastic_net_regularization.py) | Elastic Net Regularization Feature Signal Check |
| 7 | [`phase_07_define_clustering_feature.md`](phase_07_define_clustering_feature.md) | [`phase_07_define_clustering_feature.py`](../processing_own_phase/phase_07_define_clustering_feature.py) | Define Clustering Feature Set |
| 8 | [`phase_08_processing_pipeline.md`](phase_08_processing_pipeline.md) | [`phase_08_processing_pipeline.py`](../processing_own_phase/phase_08_processing_pipeline.py) | Validation-Only Model-Space Improvement Search |
| 9 | [`phase_09_baseline_default_kmeans.md`](phase_09_baseline_default_kmeans.md) | [`phase_09_baseline_default_kmeans.py`](../processing_own_phase/phase_09_baseline_default_kmeans.py) | Default K-Means Baseline |
| 10 | [`phase_10_feature_subset_fairness.md`](phase_10_feature_subset_fairness.md) | [`phase_10_feature_subset_fairness.py`](../processing_own_phase/phase_10_feature_subset_fairness.py) | Feature Subset Fairness Evaluation |
| 11 | [`phase_11_baseline_comparison.md`](phase_11_baseline_comparison.md) | [`phase_11_baseline_comparison.py`](../processing_own_phase/phase_11_baseline_comparison.py) | Baseline Comparison Before Final K Search |
| 12 | [`phase_12_kmeans_search.md`](phase_12_kmeans_search.md) | [`phase_12_kmeans_search.py`](../processing_own_phase/phase_12_kmeans_search.py) | K-Means K Search |
| 13 | [`phase_13_select_final_k.md`](phase_13_select_final_k.md) | [`phase_13_select_final_k.py`](../processing_own_phase/phase_13_select_final_k.py) | Select FINAL_K with Metrics and Business Interpretation |
| 14 | [`phase_14_bias_variance_diagnostics.md`](phase_14_bias_variance_diagnostics.md) | [`phase_14_bias_variance_diagnostics.py`](../processing_own_phase/phase_14_bias_variance_diagnostics.py) | Bias-Variance Diagnostics for K Choice |
| 15 | [`phase_15_subsample_cv.md`](phase_15_subsample_cv.md) | [`phase_15_subsample_cv.py`](../processing_own_phase/phase_15_subsample_cv.py) | Subsample Cross-Validation for Clustering Stability |
| 16 | [`phase_16_statistical_significance.md`](phase_16_statistical_significance.md) | [`phase_16_statistical_significance.py`](../processing_own_phase/phase_16_statistical_significance.py) | Statistical Significance Check for FINAL_K |
| 17 | [`phase_17_k_evolution.md`](phase_17_k_evolution.md) | [`phase_17_k_evolution.py`](../processing_own_phase/phase_17_k_evolution.py) | K-Evolution Visualization |
| 18 | [`phase_18_final_model.md`](phase_18_final_model.md) | [`phase_18_final_model.py`](../processing_own_phase/phase_18_final_model.py) | Final K-Means Model Training |
| 19 | [`phase_19_kmeans_tracking.md`](phase_19_kmeans_tracking.md) | [`phase_19_kmeans_tracking.py`](../processing_own_phase/phase_19_kmeans_tracking.py) | K-Means Convergence Tracking |
| 20 | [`phase_20_stability_check.md`](phase_20_stability_check.md) | [`phase_20_stability_check.py`](../processing_own_phase/phase_20_stability_check.py) | Stability Check on Train, Validation and Test |
| 21 | [`phase_21_cluster_profiling.md`](phase_21_cluster_profiling.md) | [`phase_21_cluster_profiling.py`](../processing_own_phase/phase_21_cluster_profiling.py) | Cluster Profiling and Marketing Personas |
| 22 | [`phase_22_shap_cluster_interpreter.md`](phase_22_shap_cluster_interpreter.md) | [`phase_22_shap_cluster_interpreter.py`](../processing_own_phase/phase_22_shap_cluster_interpreter.py) | SHAP Cluster Interpreter |
| 23 | [`phase_23_kmeans_test_evaluation.md`](phase_23_kmeans_test_evaluation.md) | [`phase_23_kmeans_test_evaluation.py`](../processing_own_phase/phase_23_kmeans_test_evaluation.py) | K-Means Internal/External/Augmented Test-Only Evaluation |
| 24 | [`phase_24_model_comparison.md`](phase_24_model_comparison.md) | [`phase_24_model_comparison.py`](../processing_own_phase/phase_24_model_comparison.py) | K-Means Final Decision |
| 25 | [`phase_25_save_artifacts.md`](phase_25_save_artifacts.md) | [`phase_25_save_artifacts.py`](../processing_own_phase/phase_25_save_artifacts.py) | Save Artifacts, Logs and Final Outputs |
| 26 | [`phase_26_final_conclusion.md`](phase_26_final_conclusion.md) | [`phase_26_final_conclusion.py`](../processing_own_phase/phase_26_final_conclusion.py) | Final Conclusion and Report Summary |
| 27 | [`phase_27_inference.md`](phase_27_inference.md) | [`phase_27_inference.py`](../processing_own_phase/phase_27_inference.py) | Inference / Scoring Layer For New Customers |

## Cách đọc tài liệu

- Đọc notebook để xem flow chạy thực tế.
- Đọc script `.py` để xem implementation chi tiết của từng phase.
- Đọc file `.md` tương ứng để hiểu AI đã hỗ trợ gì, phase đó nhận input gì và tạo output gì.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science
