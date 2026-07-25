# Working with AI - Phase 20: Stability Check on Train, Validation and Test

## Mục tiêu của phase

Đánh giá xem cluster distribution và metric có ổn định giữa train/validation/test hay không.

## Script tương ứng

Phase 20 được thực thi trong [processing_own_phase/phase_20_stability_check.py](../processing_own_phase/phase_20_stability_check.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_20`.

## AI đã hỗ trợ gì

AI hỗ trợ biến evaluation của clustering thành stability-focused vì bài toán không có nhãn thật.

## Script thực hiện gì

- So sánh distribution giữa splits.
- Tính drift metric.
- Kiểm tra centroid distance và segment consistency.
- Tạo bảng cảnh báo nếu lệch nhiều.

## Input chính

- Final model labels trên train/validation/test

## Output chính

- Stability tables
- Distribution plots
- Drift warnings

## Ghi chú trình bày

Nếu stability tốt, model có khả năng tổng quát tốt hơn trên khách hàng mới.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

