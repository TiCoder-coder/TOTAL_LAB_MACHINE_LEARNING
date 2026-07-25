Phiên bản v7. Điều chỉnh feature selection sau khi phát hiện số feature bị giảm quá mạnh
Bước 1. Xác định vấn đề sau feature-engineering v6
Qua quá trình kiểm tra, manual variance threshold có thể làm số feature giảm quá sâu.
Khi số feature còn quá ít, validation F1 và recall có thể tụt mạnh.
Điều này cho thấy feature selection không chỉ cần đúng công thức mà còn cần hợp lý về mặt hiệu năng.
Bước 2. Kiểm tra lại số feature qua từng giai đoạn
Ghi nhận số feature baseline ban đầu.
Ghi nhận số feature TF-IDF word và char.
Ghi nhận số feature sau khi ghép keyword và numeric.
Ghi nhận số feature sau variance threshold.
Ghi nhận số feature sau chi-square.
So sánh từng mốc để phát hiện bước nào giảm chiều quá mạnh.
Bước 3. Đánh giá tác động của feature count lên validation
Train nhanh Complement Naive Bayes trên full enhanced features.
Train nhanh Complement Naive Bayes trên features sau manual selection.
So sánh accuracy, precision, recall và F1.
Nếu feature giảm mạnh nhưng F1 giảm rõ, cần điều chỉnh selection strategy.
Bước 4. Chuyển trọng tâm sang SHAP TOP_K sweep
Không cố định top-k quá nhỏ.
Tạo nhiều candidate TOP_K khác nhau.
Đánh giá từng candidate trên validation set.
Ghi nhận resource saving và train-validation gap.
Bước 5. Giữ metadata để rollback khi cần
Lưu full feature names trước selection.
Lưu selected indices sau selection.
Lưu feature count trước và sau selection.
Lưu source của selection là manual hoặc SHAP.
Bước 6. Kết luận feature-engineering v7
Version này ghi lại vòng chỉnh sửa khi phát hiện selection quá gắt.
Kết quả là notebook chuyển sang chọn TOP_K cân bằng hơn thay vì chỉ dựa vào threshold cố định.
