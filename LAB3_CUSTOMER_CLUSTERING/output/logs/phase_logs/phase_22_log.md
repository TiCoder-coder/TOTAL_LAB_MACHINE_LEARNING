# phase_22 — Nhật ký thực nghiệm

**Mã phase**: `phase_22`
**Thời điểm ghi log**: `2026-07-10T02:41:17.050368`

---

## 1. Hypothesis (Giả thuyết)

SHAP TreeExplainer se xac dinh duoc top features quyet dinh cluster assignment. Random Forest proxy se dat training accuracy cao (>0.9) vi cluster co the phan biet tot qua processed features. SHAP values giup interpret business logic cho moi cluster.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **proxy_model**: `RandomForestClassifier(n_estimators=200, class_weight=balanced)`
- **proxy_train_accuracy**: `0.9994`
- **shap_explainer**: `TreeExplainer`
- **shap_sample_size**: `800`
- **n_classes**: `2`
- **FINAL_K**: `2`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **X_train_shape**:
  
  - 1792
  - 3
- **X_val_shape**:
  
  - 224
  - 3
- **n_features**: `3`

---

## 4. Result (Kết quả)

- **rf_train_accuracy**: `0.9994`
- **n_classes**: `2`
- **shap_sample_size**: `800`
- **top_features_table_first_20**:
  
  - {'cluster': 0, 'rank': 1, 'feature_index': 0, 'feature_name': 'feat_0', 'mean_abs_shap': 0.4647}
  - {'cluster': 0, 'rank': 2, 'feature_index': 2, 'feature_name': 'feat_2', 'mean_abs_shap': 0.0367}
  - {'cluster': 0, 'rank': 3, 'feature_index': 1, 'feature_name': 'feat_1', 'mean_abs_shap': 0.0093}
  - {'cluster': 1, 'rank': 1, 'feature_index': 0, 'feature_name': 'feat_0', 'mean_abs_shap': 0.4647}
  - {'cluster': 1, 'rank': 2, 'feature_index': 2, 'feature_name': 'feat_2', 'mean_abs_shap': 0.0367}
  - {'cluster': 1, 'rank': 3, 'feature_index': 1, 'feature_name': 'feat_1', 'mean_abs_shap': 0.0093}
- **plot_saved**: `phase15_5_shap_cluster_importance.png`

---

## 5. Conclusion (Kết luận)

RF proxy dat training accuracy 0.9994. SHAP values giai thich duoc top features cho moi cluster (top 10/cluster).

---

## 6. Note & Insight (Ghi chú & phát hiện)

- RF train accuracy 0.9994 cho thay cluster co the phan biet tot qua features.
- Top feature cho moi cluster (mean |SHAP|) duoc show trong heatmap.
- SHAP giup interpret model: feature X tang/giam se lam sample co kha nang thuoc cluster Y.

---

**File log tương ứng JSON**: `phase_22_log.json`
