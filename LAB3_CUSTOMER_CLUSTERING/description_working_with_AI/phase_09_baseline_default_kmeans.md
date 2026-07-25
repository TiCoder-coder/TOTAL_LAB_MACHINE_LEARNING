# Working with AI - Phase 9: Default K-Means Baseline

## Mục tiêu của phase

Chạy baseline K-Means với cấu hình mặc định để có điểm so sánh trước khi tuning K và hyperparameters.

## Script tương ứng

Phase 9 được thực thi trong [processing_own_phase/phase_09_baseline_default_kmeans.py](../processing_own_phase/phase_09_baseline_default_kmeans.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_09`.

## AI đã hỗ trợ gì

AI thêm baseline thinking để project không chỉ báo kết quả cuối mà còn chứng minh model cuối tốt hơn lựa chọn mặc định.

## Script thực hiện gì

- Fit K-Means mặc định trên train matrix.
- Tính inertia, silhouette, Davies-Bouldin, Calinski-Harabasz.
- Xuất bảng baseline và plot PCA labels.

## Input chính

- X_train_processed

## Output chính

- Default K-Means metrics
- Default labels
- Baseline plots

## Ghi chú trình bày

Baseline giúp người nghe hiểu vì sao các phase search/tuning phía sau là cần thiết.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

