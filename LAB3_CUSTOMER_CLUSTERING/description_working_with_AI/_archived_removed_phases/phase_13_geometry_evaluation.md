# Working with AI - Phase 13: Geometry Evaluation: Cohesion, Separation and Tier Rating

## Mục tiêu của phase

Đánh giá cụm theo cohesion, separation, silhouette per cluster, outlier behavior và rating nhiều mức.

## Script tương ứng

Phase 13 được thực thi trong [processing_own_phase/phase_13_geometry_evaluation.py](../processing_own_phase/phase_13_geometry_evaluation.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_13`.

## AI đã hỗ trợ gì

AI hỗ trợ mở rộng evaluation nội bộ thay vì chỉ dựa vào một metric duy nhất.

## Script thực hiện gì

- Tính cohesion trong cụm.
- Tính separation giữa các centroid.
- Đánh giá outlier P95 theo cluster.
- Vẽ silhouette dashboard, separation heatmap và cohesion bars.

## Input chính

- X_train_processed
- Candidate labels/models

## Output chính

- Geometry score tables
- Silhouette dashboard
- Cohesion/separation visuals

## Ghi chú trình bày

Phase này giúp chọn K theo hình học dữ liệu, không chỉ theo elbow.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

