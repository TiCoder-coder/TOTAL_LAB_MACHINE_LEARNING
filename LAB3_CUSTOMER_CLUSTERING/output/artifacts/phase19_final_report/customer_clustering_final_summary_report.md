# Customer Clustering — Final Summary Report

## 1. Project overview

- Project name: **CUSTOMER CLUSTERING**
- Final model: **K-Means**
- Decision mode: **K-Means only**
- FINAL_K: **2**
- Total clustered rows: **4,786**
- Pipeline completion: **17/18 phases (94.44%)**

## 2. Executive summary

| section | summary |
| --- | --- |
| Objective | Build a complete customer clustering pipeline that can segment customers into interpretable groups for marketing actions. |
| Data preparation | The dataset was split into train, validation, and test sets; external data was appended only to the final test set; feature engineering and preprocessing were fitted on training data to reduce leakage risk. |
| Feature space | Customer behavior features were transformed into a processed feature matrix for K-Means clustering. |
| K selection | Phase 21 selected FINAL_K = 2 using clustering metrics, balance, elbow signal, and business interpretability. |
| Final model | K-Means was fit on train, validated on validation in Phase 18, and evaluated on augmented test in Phase 23. |
| Stability | The final stability status is: Needs Review (Unstable / High drift signal). |
| Business interpretation | Each cluster was profiled into a persona with segment meaning, marketing strategy, preferred message, and suggested KPI. |
| Final export | Final model artifacts, tables, metadata, model card, and export package were generated in Phase 25. |

## 3. Final model overview

| item | value | interpretation |
| --- | --- | --- |
| Project name | CUSTOMER CLUSTERING | Final customer segmentation pipeline. |
| Selected final model | K-Means | Operational clustering model selected in Phase 24. |
| Decision mode | K-Means only | The final report no longer compares against another clustering model. |
| FINAL_K | 2 | Final number of customer segments. |
| Total clustered rows | 4786 | Train + validation + test customers with assigned clusters. |
| Validation silhouette | 0.368785 | Validation check from Phase 18 after fitting K-Means on train. |
| Test silhouette | 0.27666 | Final augmented test-only metric from Phase 23. |
| Test Dunn index | 0.00401 | Higher means stronger separation relative to within-cluster diameter on augmented test. |
| Stability status | Needs Review | Overall model stability decision from Phase 20. |
| Stability level | Unstable / High drift signal | Overall drift signal from Phase 20. |
| K-Means decision score | 0.970742 | Weighted final decision score for the selected K-Means model. |

## 4. Validation and augmented test metrics

| split | rows | metric_source | silhouette_score | davies_bouldin_score | calinski_harabasz_score | dunn_index | inertia_wcss | wcss_per_sample | mean_centroid_distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation | 224 | Phase 18 | 0.3687845964820498 | 1.0844535781414504 | 158.1261347116272 |  |  |  | 0.9374925689639539 |
| augmented_test | 4562 | Phase 23 | 0.2766603888246397 | 1.4379618098277054 | 1519.9283966186647 | 0.004010314482214139 | 5563.701631705408 | 1.219575105590839 | 1.0511764340834373 |

## 5. Final decision

| decision_item | value | reason |
| --- | --- | --- |
| Selected final model | K-Means | The project now uses K-Means as the only operational clustering model. |
| External model comparison | Not used | External clustering model evaluation was removed per project scope. |
| FINAL_K | 2 | Carried from the K search and final K selection phases. |
| Test silhouette | 0.27666 | Primary holdout metric from the final K-Means model. |
| Test Davies-Bouldin | 1.437962 | Lower is better; evaluated on the final augmented test set. |
| Decision score | 0.970742 | K-Means-only readiness score from metric availability, test signal, balance, and interpretability. |

## 6. Cluster personas

| cluster | Cluster_Label | persona_name | priority_level | customers | percent_of_full | income_mean | total_spent_mean | recency_mean | business_meaning | recommended_strategy | preferred_message |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Cluster 0 | High-Value Recent Buyers | Very High | 2334 | 35.4819 | 17276.4176 | 893.6881 | 2.0953 | Nhóm khách hàng chi tiêu cao và tương tác gần đây, có giá trị ưu tiên cho giữ chân và upsell. | VIP retention, premium bundles, personalized cross-sell. | Exclusive reward, premium value, early access. |
| 1 | Cluster 1 | Digital-Oriented Buyers | High | 4244 | 64.5181 | 9180.7164 | 401.6357 | 4.444 | Nhóm có xu hướng mua qua kênh web, phù hợp với chiến dịch digital và remarketing. | Email, website personalization, retargeting, online coupons. | Convenience, quick purchase, online-only offer. |

## 7. Marketing recommendations

| cluster | Cluster_Label | persona_name | priority_level | recommended_strategy | preferred_message | main_kpi | activation_channel | business_meaning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Cluster 0 | High-Value Recent Buyers | Very High | VIP retention, premium bundles, personalized cross-sell. | Exclusive reward, premium value, early access. | Repeat purchase rate / revenue per customer | Personalized email + web retargeting + loyalty program | Nhóm khách hàng chi tiêu cao và tương tác gần đây, có giá trị ưu tiên cho giữ chân và upsell. |
| 1 | Cluster 1 | Digital-Oriented Buyers | High | Email, website personalization, retargeting, online coupons. | Convenience, quick purchase, online-only offer. | Repeat purchase rate / revenue per customer | Personalized email + web retargeting + loyalty program | Nhóm có xu hướng mua qua kênh web, phù hợp với chiến dịch digital và remarketing. |

## 8. Stability decision

| rule | value | threshold | status | severity | recommended_action |
| --- | --- | --- | --- | --- | --- |
| All hold-out splits should keep all selected clusters | 0.0 | 0 | Pass | Low | No action needed. |
| Maximum cluster percentage drift from train should be controlled | 30.0095 | Low <= 5%, Medium <= 10%, High > 10% | Review | High | Review before deployment. |
| Hold-out silhouette should not drop heavily from train | 0.133203 | Warning > 0.05, Review > 0.10 | Review | High | Review before deployment. |
| Hold-out Davies-Bouldin should not increase heavily from train | 0.464742 | Warning > 0.30, Review > 0.60 | Warning | Medium | Monitor and explain in limitations. |
| Hold-out centroid distance should not increase heavily from train | 15.9109 | Warning > 10%, Review > 20% | Warning | Medium | Monitor and explain in limitations. |
| Overall stability decision | Needs Review | Unstable / High drift signal | Needs Review | Summary | Review feature scaling, selected K, and cluster interpretability before using segments operationally. |

## 9. Limitations

| limitation | explanation | recommended_action |
| --- | --- | --- |
| Unsupervised labels | Cluster labels are not ground-truth classes; they require business interpretation and monitoring. | Use personas and KPIs to validate whether each segment is useful in campaigns. |
| K-Means geometry | K-Means assumes centroid-based cluster structure and can be sensitive to scaling and feature selection. | Keep preprocessing fixed and review feature importance/profile changes when updating the model. |
| Validation scope | Validation and test stability are internal checks, not proof of future production stability. | Monitor cluster distribution drift when new customer data arrives. |

## 10. Next steps

| step | action | owner |
| --- | --- | --- |
| 1 | Use the Phase 25 final package for reporting or deployment experiments. | Data / ML team |
| 2 | Present cluster personas and marketing recommendations to business stakeholders. | Marketing / Business team |
| 3 | Track campaign KPIs by cluster such as conversion rate, repeat purchase rate, and revenue per customer. | Marketing analytics team |
| 4 | Monitor cluster distribution drift when new data is scored. | Data / ML team |
| 5 | Retrain and re-profile clusters when customer behavior changes meaningfully. | Data / ML team |

## 11. Key exported outputs

| output_name | path | purpose |
| --- | --- | --- |
| Final model package | /Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/models/customer_clustering_final_package.joblib | Main reusable package with model, metadata, and tables. |
| Lightweight K-Means model | /Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/models/customer_clustering_final_kmeans_model.joblib | Compact model-only artifact. |
| Cluster profile | /Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/tables/phase15_cluster_profile.csv | Main cluster interpretation table. |
| Persona table | /Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/tables/phase15_persona.csv | Business persona naming and segment meaning. |
| Marketing recommendations | /Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/tables/phase15_marketing_recommendations.csv | Action plan for each cluster. |
| K-Means test-only summary | /Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/tables/phase25_kmeans_test_summary.csv | Final augmented test set evaluation metrics for K-Means. |
| Final model decision | /Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/tables/phase17_kmeans_final_decision.csv | Final explanation of why K-Means is selected. |
| File manifest | /Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/reports/phase18_file_manifest.csv | List of all exported files with size and checksum. |

## 12. Pipeline completion

| phase | phase_name | complete_variable | is_complete | warning | status |
| --- | --- | --- | --- | --- | --- |
| Phase 1 | Import Library and Project Setup | PHASE_1_COMPLETE | False |  | Missing |
| Phase 2 | Data Collection and Split | PHASE_2_COMPLETE | True |  | Complete |
| Phase 3 | Data Loader and Schema Check | PHASE_3_COMPLETE | True |  | Complete |
| Phase 4 | Exploratory Data Analysis | PHASE_4_COMPLETE | True |  | Complete |
| Phase 5 | Preprocessing Data and Feature Engineering | PHASE_5_COMPLETE | True |  | Complete |
| Phase 6 | Define Clustering Features | PHASE_6_COMPLETE | True |  | Complete |
| Phase 7 | Preprocessing Pipeline | PHASE_7_COMPLETE | True |  | Complete |
| Phase 8 | Model-Space Improvement | PHASE_8_COMPLETE | True |  | Complete |
| Phase 9 | K-Means K Search | PHASE_9_COMPLETE | True |  | Complete |
| Phase 10 | Select Final K | PHASE_10_COMPLETE | True |  | Complete |
| Phase 11 | K-Evolution Visualization | PHASE_11_COMPLETE | True |  | Complete |
| Phase 12 | Final K-Means Model | PHASE_12_COMPLETE | True |  | Complete |
| Phase 13 | PyTorch K-Means Tracking | PHASE_13_COMPLETE | True |  | Complete |
| Phase 14 | Stability Check | PHASE_14_COMPLETE | True | Phase 20 stability status: Needs Review. Review phase14_stability_decision_df. | Complete |
| Phase 15 | Cluster Profiling | PHASE_15_COMPLETE | True | Phase 20 stability status: Needs Review. Review phase14_stability_decision_df. | Complete |
| Phase 16 | K-Means Final Decision | PHASE_16_COMPLETE | True |  | Complete |
| Phase 17 | Export Final Artifacts | PHASE_17_COMPLETE | True |  | Complete |
| Phase 18 | Final Summary Report | PHASE_18_COMPLETE | True |  | Complete |
