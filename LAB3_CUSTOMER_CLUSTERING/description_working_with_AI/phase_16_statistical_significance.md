# Working with AI - Phase 16: Statistical Significance Check for FINAL_K

## Mục tiêu của phase

Kiểm tra lựa chọn K có khác biệt đủ rõ so với K lân cận hoặc baseline ngẫu nhiên hay không.

## Script tương ứng

Phase 16 được thực thi trong [processing_own_phase/phase_16_statistical_significance.py](../processing_own_phase/phase_16_statistical_significance.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_16`.

## AI đã hỗ trợ gì

AI bổ sung statistical check để quyết định FINAL_K có thêm cơ sở định lượng thay vì chỉ nhìn dashboard.

## Script thực hiện gì

- So sánh FINAL_K với K-1/K+1 nếu hợp lệ.
- Tạo confidence interval hoặc permutation-style evidence.
- Tóm tắt mức ý nghĩa của metric chính.

## Input chính

- K search results
- FINAL_K

## Output chính

- Significance tables
- Confidence interval summary
- Decision notes

## Ghi chú trình bày

Đây là phase tăng độ tin cậy cho kết luận chọn K.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

