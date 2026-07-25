Phiên bản v8. Kiểm tra threshold target và trade-off recall/accuracy
Bước 1. Xác định mục tiêu nâng cấp
Notebook cần giải thích rõ vì sao threshold không cố định 0.5.
Trong bài spam, recall và accuracy có thể đánh đổi với nhau.
Bước 2. Tạo threshold grid cho từng model
Với Naive Bayes, threshold nằm trên spam probability.
Với SVM, threshold nằm trên decision score.
Không dùng chung khoảng threshold cho hai loại score nếu scale khác nhau.
Bước 3. Tính metric theo từng threshold
Tính accuracy.
Tính precision.
Tính recall.
Tính F1.
Tính F2.
Tính FPR và FNR.
Bước 4. Chọn threshold theo recall target
Lọc các threshold đạt RECALL_TARGET.
Trong nhóm đạt target, ưu tiên accuracy và F1.
Nếu không đạt target, chọn threshold có F1 tốt nhất hoặc recall cao nhất tùy rule.
Bước 5. Diễn giải trade-off
Threshold thấp thường làm recall tăng nhưng FPR cũng tăng.
Threshold cao thường làm precision tăng nhưng có thể bỏ sót spam.
Validation set quyết định điểm cân bằng phù hợp.
Bước 6. Kết luận optuna v8
Version này làm rõ threshold tuning là một phần quan trọng của model selection.
Nó giúp người xem hiểu vì sao cùng một model có thể cho recall/accuracy khác nhau khi đổi threshold.
