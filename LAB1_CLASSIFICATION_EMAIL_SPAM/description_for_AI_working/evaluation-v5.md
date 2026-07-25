Phiên bản v5. Error analysis và interpretability trong evaluation
Bước 1. Xác định mục tiêu nâng cấp so với evaluation v4
Không chỉ báo metric mà còn xem model sai ở đâu.
Tách false positives và false negatives để phân tích.
Bước 2. Tạo test details dataframe
Ghép y_true, y_pred và score.
Thêm raw_text_preview.
Thêm clean_text_preview hoặc model_text_preview.
Thêm label_name và predicted_label.
Bước 3. Phân tích false positives
Lọc các dòng y_true bằng Ham nhưng y_pred bằng Spam.
Sắp xếp theo score giảm dần.
Hiển thị top false positives.
Quan sát vì sao Ham bị model hiểu là Spam.
Bước 4. Phân tích false negatives
Lọc các dòng y_true bằng Spam nhưng y_pred bằng Ham.
Sắp xếp theo score tăng dần hoặc margin âm nhất.
Hiển thị top false negatives.
Quan sát vì sao Spam bị bỏ sót.
Bước 5. Liên hệ lỗi với metric
False positives làm precision giảm và FPR tăng.
False negatives làm recall giảm và FNR tăng.
Nếu mục tiêu là không bỏ sót Spam, cần ưu tiên giảm FN.
Nếu mục tiêu là không làm phiền người dùng, cần ưu tiên giảm FP.
Bước 6. So sánh lỗi giữa NB và SVM
Xem model nào có FPR thấp hơn.
Xem model nào có FNR thấp hơn.
Xem model nào phù hợp hơn với mục tiêu bài toán.
Bước 7. Kết luận evaluation v5
Error analysis giúp biến các chỉ số thành insight thực tế.
Nó giải thích model sai vì pattern nào, không chỉ nói accuracy bao nhiêu.
