# Phase 5.4 — Distribution Shift Diagnostics

## Mục tiêu

Phase này kiểm tra xem validation, internal test, external test và augmented test có bị lệch phân phối so với train không. Đây là bước chẩn đoán trước khi improve K-Means, giúp giải thích vì sao metric trên augmented test có thể thấp.

## Cách làm

- Dùng feature-engineered data từ Phase 5.
- So sánh từng split/source với train.
- Không fit model, không chọn K, không tune theo test.

## Metric chính

- Mean, median, std, min, max.
- Missing percent.
- Outlier percent theo IQR của train.
- PSI: `>=0.25` là major shift, `0.10-0.25` là moderate shift.
- KS statistic/p-value nếu scipy khả dụng.
- Standardized mean difference: `>=1.0` là major shift, `0.5-1.0` là moderate shift.

## Output

- Bảng shift summary theo từng comparison.
- Bảng feature có moderate/major drift.
- PSI heatmap.
- Boxplot cho các feature lệch nhiều nhất.
- CSV log trong `output/logs/phase_logs/`.
