# Working with AI - Phase 6: Elastic Net Regularization Feature Signal Check

## Mục tiêu của phase

Dùng Elastic Net như một kiểm tra phụ để nhận diện feature có tín hiệu ổn định và feature có thể gây nhiễu.

## Script tương ứng

Phase 6 được thực thi trong [processing_own_phase/phase_06_elastic_net_regularization.py](../processing_own_phase/phase_06_elastic_net_regularization.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_06`.

## AI đã hỗ trợ gì

AI bổ sung phase này như một lớp kiểm tra feature trước clustering, không dùng để biến bài toán thành supervised chính thức.

## Script thực hiện gì

- Chuẩn bị target/proxy phù hợp cho kiểm tra feature signal.
- Fit Elastic Net hoặc mô hình regularization tương đương.
- Xếp hạng feature theo độ ổn định/tầm ảnh hưởng.
- Xuất bảng nhận xét để hỗ trợ chọn feature.

## Input chính

- Engineered features từ Phase 5

## Output chính

- Elastic Net diagnostic tables
- Feature signal/risk summary

## Ghi chú trình bày

Nên trình bày đây là diagnostic phụ, không phải model clustering cuối.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

