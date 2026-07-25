Phiên bản v7. Bổ sung giải thích vì sao Optuna không luôn thắng default
Bước 1. Xác định vấn đề cần giải thích
Trong quá trình tuning, Optuna có thể tìm tham số tốt nhưng không nhất thiết vượt default branch.
Nếu default branch đứng rank 1, cần giải thích rõ đây là kết quả hợp lệ.
Bước 2. So sánh default và Optuna trên cùng validation set
Train default branch trên X_train.
Train Optuna branch trên X_train.
Chọn threshold cho cả hai bằng cùng recall target.
So sánh accuracy, precision, recall, F1 và F2 trên validation.
Bước 3. Giải thích nguyên nhân Optuna không cải thiện
Search budget có thể nhỏ để phù hợp thời gian lab.
Default parameter có thể đã phù hợp với dữ liệu.
Metric objective có thể ưu tiên cân bằng thay vì recall cao nhất.
Không gian tìm kiếm rộng không đảm bảo trial tốt hơn default trong mọi lần chạy.
Bước 4. Ghi nhận tính minh bạch
Vẫn giữ Optuna branch trong bảng ranking.
Không xóa kết quả Optuna dù nó không thắng.
Chọn branch rank 1 theo tiêu chí validation đã định trước.
Bước 5. Kết luận optuna v7
Version này giúp báo cáo tránh hiểu nhầm rằng cứ dùng Optuna là kết quả phải tốt hơn.
Optuna là công cụ tìm kiếm tham số, còn quyết định cuối dựa trên validation metrics.
