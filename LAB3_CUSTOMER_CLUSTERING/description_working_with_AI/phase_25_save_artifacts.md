# Working with AI - Phase 25: Save Artifacts, Logs and Final Outputs

## Mục tiêu của phase

Lưu toàn bộ model, preprocessor, metrics, plots, logs và output tables để project có thể tái sử dụng.

## Script tương ứng

Phase 25 được thực thi trong [processing_own_phase/phase_25_save_artifacts.py](../processing_own_phase/phase_25_save_artifacts.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_25`.

## AI đã hỗ trợ gì

AI hỗ trợ chuẩn hóa artifact bundle để bài lab có output rõ ràng, không chỉ nằm trong notebook.

## Script thực hiện gì

- Lưu model/preprocessor bằng joblib.
- Export CSV/JSON/Markdown logs.
- Đóng gói figures và final tables.
- Tạo index artifact.

## Input chính

- Final model objects
- Metrics tables
- Plots
- Phase logs

## Output chính

- Artifacts folder
- Logs folder
- Saved model bundle
- Output index

## Ghi chú trình bày

Đây là phase giúp project gần với quy trình triển khai/thực nghiệm thực tế.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

