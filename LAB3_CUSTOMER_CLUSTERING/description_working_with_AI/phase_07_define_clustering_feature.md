# Working with AI - Phase 7: Define Clustering Feature Set

## Mục tiêu của phase

Chọn bộ feature chính thức cho clustering và tách rõ feature dùng để train với feature chỉ dùng để profiling/diễn giải.

## Script tương ứng

Phase 7 được thực thi trong [processing_own_phase/phase_07_define_clustering_feature.py](../processing_own_phase/phase_07_define_clustering_feature.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_07`.

## AI đã hỗ trợ gì

AI hỗ trợ tránh đưa các biến không phù hợp hoặc biến leakage vào clustering, đồng thời lập feature dictionary minh bạch.

## Script thực hiện gì

- Khai báo CLUSTERING_NUMERIC_FEATURES và CLUSTERING_CATEGORICAL_FEATURES.
- Kiểm tra feature tồn tại trong train/val/test.
- Tách feature modeling khỏi feature profiling.
- Tạo bảng giải thích vai trò từng feature.

## Input chính

- train_fe
- val_fe
- test_fe

## Output chính

- CLUSTERING_FEATURES
- Feature selection summary
- Feature role dictionary

## Ghi chú trình bày

Đây là cầu nối giữa feature engineering và preprocessing pipeline.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

