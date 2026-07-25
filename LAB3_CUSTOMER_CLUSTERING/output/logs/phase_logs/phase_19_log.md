# phase_19 — Nhật ký thực nghiệm

**Mã phase**: `phase_19`
**Thời điểm ghi log**: `2026-07-10T02:41:10.807404`

---

## 1. Hypothesis (Giả thuyết)

Hypothesis: PyTorch K-Means tracking implement thủ công (hoặc NumPy fallback nếu không có torch) phải cho cluster labels trùng với sklearn K-Means ở ARI >= 0.85 và NMI >= 0.75 (vì cùng thuật toán, chỉ backend khác). Inertia tracking sẽ dao động quanh inertia của sklearn với sai số < 1%.

---

## 2. Configuration (Thiết lập thực nghiệm)

- **tracker_library**: `PyTorch (CPU) / NumPy fallback`
- **tracker_max_iter**: `80`
- **tracker_n_init**: `1 (deterministic init from kmeans++ once)`
- **random_seed**: `42`
- **fit_scope**: `Train matrix only`
- **alignment_strategy**: `Hungarian matching (linear_sum_assignment) để map clustered labels`

---

## 3. Data & Setup (Dữ liệu & thiết lập)

- **input_matrix**: `X_train_processed`
- **shape**:
  
  - 1792
  - 3
- **final_k**: `2`

---

## 4. Result (Kết quả)

- **backend**: `PyTorch CPU`
- **torch_available**: `True`
- **actual_iterations**: `8`
- **converged**: `True`
- **tracked_inertia**: `1686.5362548828125`
- **sklearn_inertia**: `1686.5362257068618`
- **inertia_delta_percent**: `1.7299332331786677e-06`
- **ari_to_sklearn_final**: `1.0`
- **nmi_to_sklearn_final**: `1.0`
- **matched_accuracy_percent**: `100.0`
- **artifact_path**: `/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/artifacts/phase13_pytorch_kmeans_tracking.pt`
- **csv_logs_saved**:
  
  - phase13_pytorch_tracking_log.csv
  - phase13_model_comparison.csv
  - phase13_label_alignment.csv
  - phase13_centroid_summary.csv
  - phase13_distribution_comparison.csv
  - phase13_backend_summary.csv
  - phase13_quality_checks.csv
  - phase13_run_summary.json

---

## 5. Conclusion (Kết luận)

Custom tracker (PyTorch CPU) đã reproduce kết quả sklearn với ARI = 1.0000, NMI = 1.0000, matched accuracy = 100.00%. Convergence sau 8 iterations.

---

## 6. Note & Insight (Ghi chú & phát hiện)

- Backend used: PyTorch CPU.
- Hungarian matching (scipy.optimize.linear_sum_assignment) được dùng để map custom labels sang sklearn labels — đảm bảo permutation-invariant comparison.
- Nếu ARI < 0.8, nghi vấn implement có bug — phải xem lại centroid init hoặc convergence criteria.
- Tracking log lưu từng iteration (centroid movement, inertia decay) → giúp debug nếu tracker diverge.
- Nếu không có torch, NumPy fallback chạy chậm hơn nhưng cùng algorithm.

---

**File log tương ứng JSON**: `phase_19_log.json`
