# phase_21 — Nhật ký thực nghiệm

**Mã phase**: `phase_21`
**Thời điểm ghi log**: `2026-07-10T02:41:15.176358`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: Mỗi cluster sẽ có profile phân biệt rõ ràng trên demographics (Age, Income, Family_Size) và behavior (TotalSpent, TotalPurchases, Recency). Relative profile index (cluster_mean / global_mean) sẽ highlight cluster có đặc điểm riêng biệt. Personas gắn với keyword (Premium Shopper, Family Shopper…) sẽ match domain knowledge marketing.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **profiling_scope**: `phase12_clustered_results_df (sau khi merge cluster labels)`
- **relative_index_method**: `cluster_mean / global_mean`
- **persona_strategy**: `Auto-generate persona từ top features khác biệt`
- **category_features**:
  
  - Education_Group
  - Marital_Group
- **campaign_features**:
  
  - AcceptedCmp1
  - AcceptedCmp2
  - AcceptedCmp3
  - AcceptedCmp4
  - AcceptedCmp5
  - Response

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **input_clustered_rows**: `6578`
- **input_columns_count**: `67`
- **final_k**: `2`

---

## 4. Result (Kết quả)

- **cluster_profile_count**: `2`
- **persona_count**: `2`
- **recommendation_count**: `2`
- **largest_cluster_percent**: `64.5181`
- **smallest_cluster_percent**: `35.4819`
- **observed_clusters**: `2`
- **feature_availability**:
  
  - {'feature_group': 'core_numeric', 'feature': 'Age', 'available': True, 'missing_count': 0, 'missing_percent': 0.0}
  - {'feature_group': 'core_numeric', 'feature': 'Income', 'available': True, 'missing_count': 0, 'missing_percent': 0.0}
  - {'feature_group': 'core_numeric', 'feature': 'Income_Capped', 'available': True, 'missing_count': 76, 'missing_percent': 1.1554}
  - {'feature_group': 'core_numeric', 'feature': 'Recency', 'available': True, 'missing_count': 0, 'missing_percent': 0.0}
  - {'feature_group': 'core_numeric', 'feature': 'Customer_Tenure_Days', 'available': True, 'missing_count': 0, 'missing_percent': 0.0}
- **personas**: `[]`
- **phase15_warning**: `Phase 20 stability status: Needs Review. Review phase14_stability_decision_df.`
- **csv_logs_saved**:
  
  - phase15_cluster_profile.csv
  - phase15_relative_profile.csv
  - phase15_category_profile.csv
  - phase15_campaign_profile.csv
  - phase15_personas.csv
  - phase15_marketing_recommendations.csv
  - phase15_profiling_feature_availability.csv
  - phase15_quality_checks.csv
- **plots_saved**:
  
  - phase15_cluster_core_profile_bars.png
  - phase15_relative_profile_heatmap.png
  - phase15_standardized_cluster_profile_heatmap.png
  - phase15_category_profile_plot.png
  - phase15_campaign_profile_plot.png

---

## 5. Conclusion (Kết luận)

Đã profile 2 clusters (2 personas, 2 marketing recommendations). Cluster lớn nhất chiếm 64.52%, cluster nhỏ nhất chiếm 35.48%. Có warning: Phase 20 stability status: Needs Review. Review phase14_stability_decision_df.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Personas sinh tự động theo demographic + spending patterns, có thể đổi tên tuỳ domain.
- Relative profile index > 1.0 = cluster cao hơn trung bình, < 1.0 = cluster thấp hơn.
- Marketing recommendations cho mỗi cluster dựa trên top features khác biệt (channel preferred, campaign acceptance, recency).
- Chi tiết trong `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/logs/phase15_persona.csv` và `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/logs/phase15_marketing_recommendations.csv`.

---

**File log tương ứng JSON**: `phase_21_log.json`
