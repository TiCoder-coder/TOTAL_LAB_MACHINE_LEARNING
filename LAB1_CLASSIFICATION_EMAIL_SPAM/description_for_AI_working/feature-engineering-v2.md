Phiên bản v2. Baseline hybrid feature engineering từ scratch
Bước 1. Xác định mục tiêu nâng cấp so với feature-engineering v1
Giữ lại ý tưởng unigram, bigram, keyword và numeric features.
Bổ sung character n-gram.
Tổ chức lại bằng các class OOP from scratch.
Tạo metadata để giải thích từng nhóm feature.
Bước 2. Chọn cột text đầu vào
Ưu tiên sử dụng model_text nếu đã có xử lý outlier.
Nếu chưa có model_text, dùng clean_text.
Gán TEXT_COLUMN_FOR_MODEL để các bước sau dùng thống nhất.
Kiểm tra train, validation và test đều có cột này.
Bước 3. Tạo unigram vocabulary
Tokenize model_text trong train set.
Đếm document frequency.
Loại token có df nhỏ hơn min_df.
Sắp xếp theo tần suất giảm dần.
Giới hạn MAX_UNIGRAM_FEATURES bằng 4000.
Gắn prefix uni: cho từng feature.
Bước 4. Tạo bigram vocabulary
Tạo bigram từ token train set.
Đếm document frequency.
Loại bigram hiếm.
Giới hạn MAX_BIGRAM_FEATURES bằng 800.
Gắn prefix bi: cho từng feature.
Bước 5. Tạo character n-gram vocabulary
Tạo character n-gram từ model_text.
Dùng n-gram range từ 3 đến 5.
Đếm document frequency.
Giới hạn MAX_CHAR_FEATURES bằng 800.
Gắn prefix ch: cho từng feature.
Bước 6. Tạo text matrix
Ghép unigram, bigram và character n-gram vocabulary.
Transform train, validation và test bằng vocabulary học từ train.
Đếm số lần xuất hiện của từng feature.
Áp dụng log_count bằng log1p(count).
Đảm bảo tất cả giá trị không âm.
Bước 7. Tạo keyword features
Định nghĩa keyword patterns như free, win, prize, claim, urgent, cash, offer, call, click và account.
Kiểm tra từng email có chứa keyword hay không.
Gán 1 nếu có keyword và 0 nếu không.
Tạo cùng số cột keyword cho train, validation và test.
Bước 8. Tạo numeric spam/outlier features
Tạo has_url, has_number, digit_count, special_char_count, exclamation_count, uppercase_ratio.
Tạo model_length, is_length_outlier và words_removed_by_cap.
Log-transform các count feature.
Scale numeric theo thống kê học từ train.
Bước 9. Ghép hybrid feature matrix
Ghép text matrix, keyword matrix và numeric matrix.
Tạo X_train, X_val và X_test.
Tạo y_train, y_val và y_test.
Tạo all_feature_names đúng thứ tự cột.
Bước 10. Kiểm tra output baseline
Kiểm tra X_train shape.
Kiểm tra số feature từng nhóm.
Kiểm tra tổng feature baseline là 5619.
Kiểm tra feature không âm.
Kiểm tra không có NaN.
Tạo bảng All Feature Names by Group để giải thích từng feature.
