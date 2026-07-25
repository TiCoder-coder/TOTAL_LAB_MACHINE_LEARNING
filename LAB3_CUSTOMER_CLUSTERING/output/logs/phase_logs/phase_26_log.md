# phase_26 — Nhật ký thực nghiệm

**Mã phase**: `phase_26`
**Thời điểm ghi log**: `2026-07-10T02:41:22.978373`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: Toàn bộ pipeline K-Means-only đã chạy end-to-end thành công. Customer Clustering pipeline có thể reproducible từ dữ liệu đầu vào đến final artifacts. Final model đã được đóng gói, persona + recommendation đã sẵn sàng cho marketing team.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **project_name**: `CUSTOMER CLUSTERING`
- **phase_pipeline**: `Phase 1 -> Phase 26`
- **decision_mode**: `K-Means only`
- **logging_strategy**: `Mỗi phase ghi log narrative vào output/logs/phase_logs/ theo 6 thành phần.`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **raw_data_file**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/data/marketing_campaign.xls`
- **raw_rows**: `6578`
- **split_summary**:
  
  - {'split': 'Train', 'rows': 1792}
  - {'split': 'Validation', 'rows': 224}
  - {'split': 'Test', 'rows': 224}
  - {'split': 'Total', 'rows': 2240}

---

## 4. Result (Kết quả)

- **selected_model_name**: `K-Means`
- **decision_mode**: `K-Means only`
- **final_k**: `2`
- **persona_count**: `2`
- **recommendation_count**: `2`
- **executive_summary_rows**: `8`
- **phase_logs_saved_in**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/logs/phase_logs`
- **markdown_report_path**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase19_final_report/customer_clustering_final_summary_report.md`
- **html_report_path**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase19_final_report/customer_clustering_final_summary_report.html`
- **warning_count**: `1`

---

## 5. Conclusion (Kết luận)

Pipeline hoàn tất từ Phase 1 -> Phase 26. Final model = K-Means với K=2. Đã có 2 personas và 2 marketing recommendations. Tất cả phase logs được ghi tại `output/logs/phase_logs/`.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Final report chỉ còn K-Means-only, không còn so sánh hoặc phụ thuộc mô hình khác.
- Final report Markdown: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase19_final_report/customer_clustering_final_summary_report.md` và HTML: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase19_final_report/customer_clustering_final_summary_report.html` để stakeholder dễ đọc.
- Phase 25 đã đóng gói final package (.joblib), selected figures, metadata và MODEL_CARD.md.
- Reproducibility: cùng random_state=42, cùng pipeline fitting -> kết quả giống nhau giữa các lần chạy.
- Các phase logs có thể tìm thấy trong folder `output/logs/phase_logs/`.

---

**File log tương ứng JSON**: `phase_26_log.json`
