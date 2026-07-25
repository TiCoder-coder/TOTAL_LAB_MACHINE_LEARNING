# phase_25 — Nhật ký thực nghiệm

**Mã phase**: `phase_25`
**Thời điểm ghi log**: `2026-07-10T02:41:22.275376`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: Tất cả artifacts (model, scaler, encoder, clustered results, persona, recommendation, profile, decision) được đóng gói thành 1 final package .joblib. Model card .md giúp người vận hành/audit hiểu model nhanh. ZIP export cuối cùng chứa tất cả — reproducible end-to-end chỉ từ 1 file ZIP.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **export_format**: `joblib (model artifacts) + csv (data tables) + png (figures) + md (docs)`
- **zip_compression**: `ZIP_DEFLATED`
- **lightweight_model_strategy**: `Chỉ giữ KMeans core (cluster_centers_ + n_clusters), bỏ preprocessor/fe để size nhỏ`
- **model_card_sections**:
  
  - Project
  - Final decision
  - Main outputs
  - Usage note
  - Important limitation

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **input_model**: `Final K-Means model (Phase 18)`
- **selected_final_model**: `K-Means`
- **final_k**: `2`
- **phase14_stability_status**: `Needs Review`
- **profiled_customers**: `6578`

---

## 4. Result (Kết quả)

- **export_directory**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export`
- **final_model_package_path**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/models/customer_clustering_final_package.joblib`
- **lightweight_model_path**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/models/customer_clustering_final_kmeans_model.joblib`
- **metadata_path**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/reports/phase18_final_metadata.json`
- **model_card_path**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/reports/MODEL_CARD.md`
- **zip_path**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_customer_clustering_final_export.zip`
- **exported_file_count**: `36`
- **total_export_size_mb**: `8.882303`
- **csv_logs_saved_in_reports_dir**:
  
  - phase18_file_manifest.csv
  - phase18_export_summary.csv
  - phase18_key_outputs.csv
  - phase18_reproducibility.csv
  - phase18_quality_checks.csv
- **zip_contains**:
  
  - models/customer_clustering_final_package.joblib
  - models/customer_clustering_final_kmeans_model.joblib
  - tables/ (clustered_results, profiles, personas, recommendations, decisions)
  - reports/MODEL_CARD.md, phase18_final_metadata.json
  - figures/ (9 PNG từ PLOT_DIR)

---

## 5. Conclusion (Kết luận)

Final package đã đóng gói vào ZIP: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_customer_clustering_final_export.zip`. Model card: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase18_final_export/reports/MODEL_CARD.md`. Tổng 36 files, 8.88 MB.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Final package chứa cả preprocessor + feature engineer + K-Means → reproduce end-to-end.
- Lightweight model chỉ giữ core K-Means (cluster_centers_) — phù hợp cho inference trên app/web.
- MODEL_CARD.md cung cấp context cho người không tham gia notebook — giúp onboarding nhanh.
- ZIP chứa các figures chính để hình dung kết quả (selection, clustering, stability, profiling, final K-Means decision).

---

**File log tương ứng JSON**: `phase_25_log.json`
