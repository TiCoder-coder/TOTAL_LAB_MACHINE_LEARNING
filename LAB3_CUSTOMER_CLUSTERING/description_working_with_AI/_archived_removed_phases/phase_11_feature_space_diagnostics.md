# Working with AI - Phase 11: Feature Space Diagnostics with PCA and Correlation

## Mục tiêu của phase

Chẩn đoán không gian feature sau preprocessing bằng PCA, correlation heatmap và các kiểm tra shape/name.

## Script tương ứng

Phase 11 được thực thi trong [processing_own_phase/phase_11_feature_space_diagnostics.py](../processing_own_phase/phase_11_feature_space_diagnostics.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_11`.

## AI đã hỗ trợ gì

AI hỗ trợ bổ sung các bảng kiểm tra để bảo đảm ma trận feature hợp lệ trước khi chạy K search chính thức.

## Script thực hiện gì

- Tạo PCA projection.
- Vẽ correlation heatmap.
- Kiểm tra matrix shape, NaN, duplicated/constant feature.
- Tóm tắt feature groups.

## Input chính

- X_train_processed
- processed_feature_names

## Output chính

- PCA projections
- Correlation plots
- Feature diagnostics tables

## Ghi chú trình bày

Đây là bước soi chất lượng không gian feature trước khi clustering.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

