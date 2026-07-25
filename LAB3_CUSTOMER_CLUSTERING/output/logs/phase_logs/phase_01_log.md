# phase_01 — Nhật ký thực nghiệm

**Mã phase**: `phase_01`
**Thời điểm ghi log**: `2026-07-10T02:28:44.443632`

---

## 1. Hypothesis (Giả thuyết)

Môi trường chạy notebook phải reproducible 100%. Tất cả thư mục output, logging, artifact phải được tạo sẵn trước khi vào Phase 2 để tránh lỗi IO. Hệ thống CSS/HTML dùng để hiển thị card/box sẽ chuẩn hoá giao diện cho tất cả phase sau.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **python_version**: `>=3.10`
- **core_libraries**:
  - **numpy**: `>=1.24`
- **pandas**: `>=2.0`
- **scikit-learn**: `>=1.3 (KMeans, StandardScaler, Pipeline)`
- **matplotlib**: `>=3.7`
- **seaborn**: `>=0.13`
- **joblib**: `>=1.3`
- **optional_libraries**:
  
  - torch (CPU) — dùng cho Phase 19 K-Means tracking
- **random_seed**: `42`
- **k_range_search**: `2 to 12 (range(2, 13))`
- **final_k_manual**: `None`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **project_root**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST`
- **data_path**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/data/marketing_campaign.xls`
- **output_dir**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output`
- **plot_dir**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/plots`
- **artifact_dir**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts`
- **log_dir**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/logs`
- **all_directories_exist**: `True`

---

## 4. Result (Kết quả)

- **torch_available**: `True`
- **matplotlib_cache_path**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/matplotlib_cache`
- **pandas_display_max_columns**: `80`
- **pandas_display_width**: `160`
- **seaborn_theme**: `whitegrid`
- **figures_dpi**: `180`
- **ui_color_palette_keys**:
  
  - primary
  - primary_dark
  - blue
  - soft_blue
  - green
  - soft_green
  - yellow
  - soft_yellow
  - red
  - soft_red
  - orange
  - soft_orange
  - purple
  - soft_purple
  - gray
  - border
  - text

---

## 5. Conclusion (Kết luận)

Môi trường đã sẵn sàng ở mức production-level. Toàn bộ đường dẫn output, log, artifact đã tạo tự động. Random seed đã được set cho cả numpy (và torch nếu có) để đảm bảo reproducibility.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- `TORCH_AVAILABLE = True`: Phase 19 K-Means tracking sẽ dùng PyTorch nếu True, fallback NumPy nếu False.
- `RANDOM_SEED = 42` được dùng xuyên suốt toàn bộ pipeline (split, K-Means init, PCA…).
- CSS styles (cc-cover, cc-section, cc-info-box, cc-metric-card) đã được inject vào notebook và sẽ tự động áp dụng cho mọi display output.
- Nếu cần thay đổi palette màu, chỉnh ngay tại `STYLE` dict trong file này.

---

**File log tương ứng JSON**: `phase_01_log.json`
