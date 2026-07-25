# Working with AI - Phase 15: Subsample Cross-Validation for Clustering Stability

## Mục tiêu của phase

Kiểm tra độ ổn định của cluster khi lấy nhiều subsample từ train set.

## Script tương ứng

Phase 15 được thực thi trong [processing_own_phase/phase_15_subsample_cv.py](../processing_own_phase/phase_15_subsample_cv.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_15`.

## AI đã hỗ trợ gì

AI hỗ trợ thêm kiểm tra ổn định vì clustering không có y_true nên cần đánh giá robustness bằng nhiều lần lấy mẫu.

## Script thực hiện gì

- Chạy nhiều subsample.
- Fit K-Means với FINAL_K.
- So sánh label consistency bằng ARI/NMI hoặc metric tương đương.
- Tổng hợp mean/std và kết luận ổn định.

## Input chính

- X_train_processed
- FINAL_K

## Output chính

- Subsample CV metrics
- Stability plots
- Robustness conclusion

## Ghi chú trình bày

Phase này giúp chứng minh cluster không phụ thuộc quá mạnh vào một lần lấy mẫu train.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

