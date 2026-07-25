Phiên bản v9. Chuẩn hóa bảng model selection cho báo cáo
Bước 1. Xác định mục tiêu nâng cấp
Bảng model selection cần đủ thông tin để người đọc hiểu vì sao chọn model cuối.
Không chỉ hiển thị best score mà cần hiển thị toàn bộ candidate.
Bước 2. Chuẩn hóa các cột chính
Hiển thị rank.
Hiển thị algorithm.
Hiển thị branch.
Hiển thị threshold.
Hiển thị target_met.
Hiển thị objective_score.
Hiển thị validation accuracy, precision, recall, F1 và F2.
Hiển thị train metrics để kiểm tra overfit.
Bước 3. Tô màu kết quả
Tô màu rank 1.
Tô màu target_met.
Tô màu metric cao nhất hoặc thấp nhất tùy chiều tốt.
Tô màu FPR nếu cần cảnh báo false positive cao.
Bước 4. Thêm bảng default parameter reference
Liệt kê tham số NB.
Liệt kê tham số SVM.
Giải thích chức năng từng tham số.
Ghi rõ source là notebook scratch hoặc tham khảo API tương tự.
Bước 5. Viết kết luận dưới bảng
Nêu branch nào được chọn.
Nêu vì sao branch đó thắng.
Nêu test set chưa được dùng ở bước này.
Bước 6. Kết luận optuna v9
Version này biến kết quả tuning thành phần trình bày minh bạch.
Người xem có thể tự kiểm chứng vì sao final model được chọn.
