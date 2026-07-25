# Customer Clustering — Phase Log Index

**Tổng số phase log**: 42
**Cập nhật lúc**: `2026-07-10T02:41:22.980427`

---

| # | Phase | Hypothesis | Final_K | Status | File log |
|---|-------|------------|---------|--------|----------|
| 1 | `phase_01` | Môi trường chạy notebook phải reproducible 100%. Tất cả thư mục output, logging, artifact phải được tạo sẵn trước khi và | — | OK | [MD](phase_01_log.md) / [JSON](phase_01_log.json) |
| 2 | `phase_02` | Chia dataset 80% train / 10% validation / 10% test với random_state=42 sẽ tạo ra 3 tập tách rời (disjoint) và bao phủ to | — | OK | [MD](phase_02_log.md) / [JSON](phase_02_log.json) |
| 3 | `phase_03` | Sau khi chia split, tập train phải đủ 29 cột như kỳ vọng (Xem `EXPECTED_COLUMNS`). Missing chủ yếu nằm ở `Income` (~1% h | — | OK | [MD](phase_03_log.md) / [JSON](phase_03_log.json) |
| 4 | `phase_04` | Hypothesis: Income phân phối lệch phải (right-skew), một số khách hàng outliers. Year_Birth có một số giá trị rất cũ. Re | — | OK | [MD](phase_04_log.md) / [JSON](phase_04_log.json) |
| 5 | `phase_05_4` | Hypothesis: augmented/external test may be distribution-shifted relative to train/validation, which can explain weak tes | — | OK | [MD](phase_05_4_log.md) / [JSON](phase_05_4_log.json) |
| 6 | `phase_05` | MarketingFeatureEngineer sẽ làm sạch + tạo 30+ feature mới theo hướng outlier-aware. Income/Age/Tenure outliers được giữ | — | OK | [MD](phase_05_log.md) / [JSON](phase_05_log.json) |
| 7 | `phase_07` | Hypothesis: Chọn 4 numeric clustering features làm input cho K-Means. Tất cả features được chọn từ Phase 4 heatmap ranki | — | OK | [MD](phase_07_log.md) / [JSON](phase_07_log.json) |
| 8 | `phase_08` | Hypothesis: low silhouette should be improved through validation-only experiments over balanced feature subsets, skew/ou | — | OK | [MD](phase_08_log.md) / [JSON](phase_08_log.json) |
| 9 | `phase_10` | Hypothesis: Kết hợp 6 yếu tố (silhouette 25%, Davies-Bouldin 20%, Calinski-Harabasz 15%, balance 15%, elbow signal 10%,  | — | OK | [MD](phase_10_log.md) / [JSON](phase_10_log.json) |
| 10 | `phase_11` | Reference_KMeans_K8 (k-means++, n_init=50) sẽ vượt trội so với 3 baselines: Random_Assignment, Single_Cluster (K=1), KMe | — | OK | [MD](phase_11_log.md) / [JSON](phase_11_log.json) |
| 11 | `phase_12` | Hypothesis: Với K ∈ [2..12], K-Means (k-means++, n_init=50, lloyd) sẽ cho inertia giảm đều đặn (elbow curve). Có 1+ giá  | — | OK | [MD](phase_12_log.md) / [JSON](phase_12_log.json) |
| 12 | `phase_13` | Hypothesis: Kết hợp 6 yếu tố (silhouette 25%, Davies-Bouldin 20%, Calinski-Harabasz 15%, balance 15%, elbow signal 10%,  | — | OK | [MD](phase_13_log.md) / [JSON](phase_13_log.json) |
| 13 | `phase_14` | FINAL_K được chọn ở Phase 13 cần cân bằng giữa bias và variance. Bias proxy được đo bằng silhouette gap so với K tốt nhấ | 2 | OK | [MD](phase_14_log.md) / [JSON](phase_14_log.json) |
| 14 | `phase_15_5` | SHAP TreeExplainer se xac dinh duoc top features quyet dinh cluster assignment. Random Forest proxy se dat training accu | — | OK | [MD](phase_15_5_log.md) / [JSON](phase_15_5_log.json) |
| 15 | `phase_15` | FINAL_K=2 sẽ tạo ra clustering ổn định khi train trên nhiều subsamples khác nhau. Nếu mean ARI giữa các cặp subsample >= | — | OK | [MD](phase_15_log.md) / [JSON](phase_15_log.json) |
| 16 | `phase_16` | FINAL_K=2 cần có silhouette ổn định qua bootstrap và nên có bằng chứng thống kê khi so sánh với K lân cận. Nếu CI quá rộ | — | OK | [MD](phase_16_log.md) / [JSON](phase_16_log.json) |
| 17 | `phase_17` | At FINAL_K=2, K-Means should provide a balanced segmentation. K smaller than FINAL_K may merge different customer behavi | — | OK | [MD](phase_17_log.md) / [JSON](phase_17_log.json) |
| 18 | `phase_18` | K-Means cuối cùng được re-fit với n_init=50 và max_iter=500 trên training matrix tại FINAL_K. Phase 18 dùng validation s | — | OK | [MD](phase_18_log.md) / [JSON](phase_18_log.json) |
| 19 | `phase_19` | Hypothesis: PyTorch K-Means tracking implement thủ công (hoặc NumPy fallback nếu không có torch) phải cho cluster labels | — | OK | [MD](phase_19_log.md) / [JSON](phase_19_log.json) |
| 20 | `phase_20` | Hypothesis: Cluster sẽ reproduce được ở validation/test với high stability — metric drift (silhouette, inertia normalize | — | OK | [MD](phase_20_log.md) / [JSON](phase_20_log.json) |
| 21 | `phase_21` | Hypothesis: Mỗi cluster sẽ có profile phân biệt rõ ràng trên demographics (Age, Income, Family_Size) và behavior (TotalS | — | OK | [MD](phase_21_log.md) / [JSON](phase_21_log.json) |
| 22 | `phase_22` | SHAP TreeExplainer se xac dinh duoc top features quyet dinh cluster assignment. Random Forest proxy se dat training accu | — | OK | [MD](phase_22_log.md) / [JSON](phase_22_log.json) |
| 23 | `phase_23` | K-Means final model can be evaluated cleanly on test data without refitting. Internal and external test breakdown helps  | — | OK | [MD](phase_23_log.md) / [JSON](phase_23_log.json) |
| 24 | `phase_24` | Hypothesis: the final project scope uses K-Means as the only operational clustering model. Phase 24 therefore confirms t | — | OK | [MD](phase_24_log.md) / [JSON](phase_24_log.json) |
| 25 | `phase_25` | Hypothesis: Tất cả artifacts (model, scaler, encoder, clustered results, persona, recommendation, profile, decision) đượ | — | OK | [MD](phase_25_log.md) / [JSON](phase_25_log.json) |
| 26 | `phase_26` | Hypothesis: Toàn bộ pipeline K-Means-only đã chạy end-to-end thành công. Customer Clustering pipeline có thể reproducibl | 2 | OK | [MD](phase_26_log.md) / [JSON](phase_26_log.json) |
| 27 | `phase_27` | Hypothesis: Tất cả artifacts (model, scaler, encoder, clustered results, persona, recommendation, profile, decision) đượ | — | OK | [MD](phase_27_log.md) / [JSON](phase_27_log.json) |
| 28 | `phase_28` | Hypothesis: Toàn bộ pipeline K-Means-only đã chạy end-to-end thành công. Customer Clustering pipeline có thể reproducibl | 2 | OK | [MD](phase_28_log.md) / [JSON](phase_28_log.json) |
| 29 | `phase_29` | Hypothesis: final K-Means segmentation can be reused for future raw customer rows by applying the exact train-fitted fea | — | OK | [MD](phase_29_log.md) / [JSON](phase_29_log.json) |
| 30 | `phase_2` | Chia dataset 80% train / 10% validation / 10% test với random_state=42 sẽ tạo ra 3 tập tách rời (disjoint) và bao phủ to | — | OK | [MD](phase_2_log.md) / [JSON](phase_2_log.json) |
| 31 | `phase_3` | Sau khi chia split, tập train phải đủ 29 cột như kỳ vọng (Xem `EXPECTED_COLUMNS`). Missing chủ yếu nằm ở `Income` (~1% h | — | OK | [MD](phase_3_log.md) / [JSON](phase_3_log.json) |
| 32 | `phase_4` | Hypothesis: Income phân phối lệch phải (right-skew), một số khách hàng outliers. Year_Birth có một số giá trị rất cũ. Re | — | OK | [MD](phase_4_log.md) / [JSON](phase_4_log.json) |
| 33 | `phase_5` | MarketingFeatureEngineer sẽ làm sạch + tạo 30+ feature mới. Outliers Income được đánh dấu bằng cờ Income_Outlier (KHÔNG  | — | OK | [MD](phase_5_log.md) / [JSON](phase_5_log.json) |
| 34 | `phase_6` | Hypothesis: Chọn 4 numeric clustering features làm input cho K-Means. Tất cả features được chọn từ Phase 4 heatmap ranki | — | OK | [MD](phase_6_log.md) / [JSON](phase_6_log.json) |
| 35 | `phase_7` | Hypothesis: `ColumnTransformer` gồm numeric pipeline (median-imputer + StandardScaler) và categorical pipeline khi Phase | — | OK | [MD](phase_7_log.md) / [JSON](phase_7_log.json) |
| 36 | `phase_8_5` | FINAL_KMeans (k-means++, n_init=50) sẽ vượt trội so với 3 baselines: Random_Assignment, Single_Cluster (K=1), KMeans_ran | — | OK | [MD](phase_8_5_log.md) / [JSON](phase_8_5_log.json) |
| 37 | `phase_8` | Hypothesis: 2D-PCA sẽ giải thích được ~20–35% variance tổng, đủ để visualize phân bố feature space. Val/Test sẽ transfor | — | OK | [MD](phase_8_log.md) / [JSON](phase_8_log.json) |
| 38 | `phase_9_5` | K đã chọn ở Phase 10 (FINAL_K) sẽ cân bằng giữa bias (silhouette) và variance (cluster size imbalance). Bias proxy: silh | — | OK | [MD](phase_9_5_log.md) / [JSON](phase_9_5_log.json) |
| 39 | `phase_9_6` | FINAL_K=2 sẽ cho ARI >= 0.7 trên 10 subsamples 80%. ARI cao = clustering ổn định, có thể dùng operational. ARI thấp = cl | — | OK | [MD](phase_9_6_log.md) / [JSON](phase_9_6_log.json) |
| 40 | `phase_9_7` | FINAL_K=2 cho silhouette ổn định (CI hẹp) và khác biệt có ý nghĩa thống kê so với K±1. Nếu CI rộng hoặc permutation test | — | OK | [MD](phase_9_7_log.md) / [JSON](phase_9_7_log.json) |
| 41 | `phase_9` | Hypothesis: Với K ∈ [2..12], K-Means (k-means++, n_init=50, lloyd) sẽ cho inertia giảm đều đặn (elbow curve). Có 1+ giá  | — | OK | [MD](phase_9_log.md) / [JSON](phase_9_log.json) |
| 42 | `phase_TEST_FIX` | Test | — | OK | [MD](phase_TEST_FIX_log.md) / [JSON](phase_TEST_FIX_log.json) |

---

## Quy tắc ghi log

- Mỗi phase có 1 file Markdown và 1 file JSON.
- Cấu trúc 6 thành phần: Hypothesis, Configuration, Data & Setup, Result, Conclusion, Note & Insight.
- Folder lưu trữ: `output/logs/phase_logs/`.
- Phase logs được browse ở đây sau khi chạy xong pipeline.