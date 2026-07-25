# Working with AI - Phase 21: Cluster Profiling and Marketing Personas

## Mục tiêu của phase

Chuyển cluster id kỹ thuật thành persona khách hàng và gợi ý hành động marketing cụ thể.

## Script tương ứng

Phase 21 được thực thi trong [processing_own_phase/phase_21_cluster_profiling.py](../processing_own_phase/phase_21_cluster_profiling.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_21`.

## AI đã hỗ trợ gì

AI hỗ trợ sửa lỗi cluster column và chuẩn hóa profile table để đọc được ý nghĩa từng cluster.

## Script thực hiện gì

- Gắn label cluster vào feature frame.
- Tính mean/median/count theo cluster.
- So sánh spending, income, age, family, recency, purchase channels.
- Tạo persona và recommendation marketing.

## Input chính

- train_fe
- phase12_train_labels

## Output chính

- Cluster profile tables
- Persona cards
- Marketing recommendations

## Ghi chú trình bày

Đây là phase business-facing quan trọng nhất: biến kết quả model thành insight hành động.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

