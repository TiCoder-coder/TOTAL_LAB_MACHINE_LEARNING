# Working with AI - Phase 24: K-Means Final Decision

## Mục tiêu của phase

Chốt K-Means làm mô hình phân cụm cuối cùng, tổng hợp metric trên train/validation/test, kiểm tra readiness và tạo bảng quyết định cuối.

## Script tương ứng

Phase 24 được thực thi trong [processing_own_phase/phase_24_model_comparison.py](../processing_own_phase/phase_24_model_comparison.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_24`.

## AI đã hỗ trợ gì

AI hỗ trợ tạo decision matrix có weight để quyết định K-Means minh bạch theo mục tiêu business.

## Script thực hiện gì

- Tổng hợp metric của K-Means trên train/validation/test.
- Chấm điểm theo tiêu chí chất lượng, stability, interpretability, predictability.
- Tạo bảng quyết định final K-Means model.

## Input chính

- Final K-Means results
- Stability results
- Persona/recommendation results

## Output chính

- K-Means final model summary
- Decision matrix
- Final model decision

## Ghi chú trình bày

Kết luận phase này dùng K-Means làm operational model và không so sánh với mô hình phân cụm khác.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science
