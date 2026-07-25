Phiên bản v4. Bổ sung outlier handling và tạo model_text
Bước 1. Xác định mục tiêu nâng cấp so với processing-data v3
Giữ clean_text đầy đủ để phân tích.
Tạo model_text riêng để dùng cho model.
Xử lý email quá dài bằng cap length thay vì xóa dòng.
Bước 2. Tính độ dài phục vụ outlier
Tính raw_char_length.
Tính raw_word_count.
Tính clean_length.
Tính avg_word_length.
Group theo label để xem thống kê độ dài.
Bước 3. Xác định cap threshold
Tính cap_word_limit từ quantile p99 hoặc cấu hình tương ứng.
Chỉ học cap threshold từ train set nếu đã split.
Nếu cap trước split, cần ghi rõ đây là preprocessing global và không dùng label test để chọn threshold.
Ưu tiên học threshold từ train trong pipeline cuối để tránh leakage.
Bước 4. Tạo hàm cap_text_to_max_words
Nhận đầu vào là text và max_words.
Split text thành danh sách từ.
Nếu số từ nhỏ hơn hoặc bằng max_words thì giữ nguyên.
Nếu số từ lớn hơn max_words thì cắt đến max_words.
Join lại thành chuỗi model_text.
Bước 5. Tạo các cột outlier
Tạo model_text.
Tạo model_length.
Tạo is_length_outlier.
Tạo words_removed_by_cap.
Kiểm tra không có model_text rỗng.
Bước 6. Trực quan trước và sau cap
Hiển thị top longest raw messages.
Hiển thị top clean length outliers.
Hiển thị preview model_text sau cap.
Tạo bảng số email bị cap và số từ bị cắt.
Bước 7. Kết luận thay đổi của processing-data v4
model_text giúp giảm resource khi vector hóa.
is_length_outlier và words_removed_by_cap giữ lại thông tin outlier cho model.
Pipeline không xóa email dài một cách tùy tiện.
