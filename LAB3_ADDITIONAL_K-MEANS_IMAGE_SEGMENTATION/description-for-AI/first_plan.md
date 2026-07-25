# First Plan — Initial Approach

> Kế hoạch ban đầu khi mới bắt đầu dự án (chưa thực thi).
>
> Historical note: this file intentionally preserves the original planning
> direction. For current results, use `latest_plan.md`, `plan.md`, and
> `segment/output_fixed/`. The latest final model uses Elbow `K=5`; Silhouette
> currently prefers the coarser `K=2`.

---

## 1. Initial Thinking

### Goal
Học K-Means clustering qua một ví dụ **trực quan** (image segmentation).

### Initial Pipeline (rough sketch)
```
Load image → Resize → Flatten → K-Means → Show result
```

### Initial Doubts
- Không biết chọn K thế nào?
- K-Means có cho kết quả tốt với ảnh phức tạp không?
- Có cần so sánh với thuật toán khác không?

---

## 2. Initial Decisions

### 2.1. Image choice
- Dùng ảnh **sinh viên ngồi học** (1024×1024 RGB) do user cung cấp
- Lý do: có nhiều vùng màu (da, tóc, áo, background) để K-Means phân biệt

### 2.2. Resize strategy
- Resize 1024→256 (giảm 16× số pixels)
- `cv2.INTER_AREA` cho downsampling tốt
- Giữ aspect ratio 1:1

### 2.3. K range
- Bắt đầu K=2 (binary: subject vs background)
- Thử đến K=12 (đủ detail mà không quá nhiều clusters)

### 2.4. Random seed
- Dùng `random_state=42` để reproducible
- Vì K-Means++ có chút non-determinism ngay cả với seed (do parallel init)

### 2.5. Single library
- Ban đầu định chỉ dùng `scikit-learn`
- Sau đó thêm `cv2.kmeans` để cross-validate (Phase 11)

---

## 3. Initial Phase Plan (10 phases dự kiến ban đầu)

1. **Setup** — imports, paths
2. **Load** — đọc ảnh
3. **Preprocess** — BGR→RGB, resize
4. **Flatten** — ảnh 3D → matrix 2D
5. **K-Means** — fit với K=5 (initial guess)
6. **Visualize** — segmentation result
7. **Elbow** — chọn K optimal
8. **Refit & Save** — final model với K optimal
9. **Inference** — test trên ảnh mới
10. **Documentation** — README

---

## 4. Expansion after the initial plan

Sau khi làm xong 10 phases, user muốn **mở rộng thêm** để có pipeline
production-grade. Current notebook source of truth has Phase 1 to Phase 13;
K-Evolution artifacts are generated inside Phase 7, not as a separate notebook
Phase 14.

11. **Cross-library validation** — sklearn vs OpenCV
12. **Mini-Batch K-Means** — scalability
13. **Silhouette score** — quality cross-validation
14. **K-Evolution Animation** — visualization artifact generated in Phase 7

→ Current executed notebook structure: **13 phases + K-Evolution artifacts**.

---

## 5. Initial Risks

| Risk | Mitigation |
|------|-----------|
| K-Means không converge | Set `max_iter=300`, `n_init=10` |
| Ảnh quá lớn → RAM đầy | Resize 1024→256 (16× reduction) |
| Elbow không rõ ràng | Cross-validate với Silhouette |
| K-Means sai màu | Visual inspection + per-cluster stats |
| Non-deterministic | Set `random_state=42`, document seed |

---

## 6. Initial Tech Choices

| Tool | Reason |
|------|--------|
| **scikit-learn** | Reference K-Means, có inertia, có ARI |
| **OpenCV** | Cross-validate, native `cv2.kmeans` rất nhanh |
| **matplotlib** | Standard plotting, animation support |
| **PIL** | GIF animation without ffmpeg |
| **OpenCV VideoWriter** | MP4 without ffmpeg |

---

## 7. Initial Success Metric

Pipeline thành công nếu:
- Chạy được end-to-end (return 0)
- Segmentation visually có ý nghĩa
- Có thể tái sử dụng model trên ảnh khác

→ (Sau này mở rộng thành 45 sanity checks ở mức chi tiết.)

---

## 8. Initial Timeline

Dự kiến: **~1 phiên làm việc** (~30-60 phút) để có pipeline cơ bản.

→ Thực tế: **14 phiên**, mỗi phiên tập trung 1-3 phases.

---

## 9. Key Learnings (added after completion)

1. **Inertia alone is not enough** — Silhouette provides complementary signal
2. **Mini-batch almost matches full** — ARI=0.9953, worth using for big images
3. **OpenCV deterministic mode closely matches sklearn** — but requires care with initialization
4. **K=5 = elbow, K=2 = silhouette** — 2 methods disagree because they optimize different goals
5. **No ffmpeg needed for GIF/MP4** — pillow + opencv sufficient

---

## 👤 Author

| Field | Value |
|-------|-------|
| **Name** | **Võ Anh Nhật** |
| **Email** | [voanhnhat1612@gmail.com](mailto:voanhnhat1612@gmail.com) |
| **Phone** | [+84 335 052 899](tel:+84335052899) |
| **University** | Ho Chi Minh City University of Transport |
| **Project** | K-Means Image Segmentation Lab |
