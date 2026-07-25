Phiên bản v3. Enhanced TF-IDF scratch builder
Bước 1. Xác định mục tiêu nâng cấp so với feature-engineering v2
Baseline log-count cho kết quả dễ hiểu nhưng chưa cân nhắc độ phổ biến toàn cục của token.
Bổ sung TF-IDF để giảm trọng số token quá phổ biến.
Giữ nguyên nguyên tắc fit vocabulary và IDF chỉ trên train set.
Bước 2. Xây dựng TfidfVectorizerScratch
Tạo class TfidfVectorizerScratch.
Hỗ trợ analyzer word.
Hỗ trợ analyzer char_wb.
Hỗ trợ ngram_range.
Hỗ trợ min_df, max_df và max_features.
Hỗ trợ sublinear_tf.
Hỗ trợ L2 normalization.
Bước 3. Fit word TF-IDF
Dùng train_df["model_text"] để fit.
Tách word token bằng regex.
Tạo unigram và bigram vì word n-gram range là (1, 2).
Tính document frequency.
Tính IDF từ train set.
Giới hạn vocabulary word TF-IDF là 6000.
Bước 4. Transform word TF-IDF
Transform train, validation và test bằng word vocabulary đã fit.
Không fit lại trên validation hoặc test.
Tạo X_train_word_tfidf, X_val_word_tfidf và X_test_word_tfidf.
Kiểm tra các giá trị không âm.
Bước 5. Fit char TF-IDF
Dùng analyzer char_wb.
Tạo character n-gram với range (3, 5).
Tính document frequency và IDF trên train.
Giới hạn vocabulary char TF-IDF là 3000.
Tạo feature giúp bắt pattern ký tự, lỗi chính tả và token biến dạng.
Bước 6. Transform char TF-IDF
Transform train, validation và test bằng char vocabulary đã fit.
Tạo X_train_char_tfidf, X_val_char_tfidf và X_test_char_tfidf.
Kiểm tra shape và non-negative.
Bước 7. Ghép text TF-IDF
Ghép word TF-IDF và char TF-IDF theo chiều cột.
Tổng text TF-IDF features là 9000.
Tính sparsity percent non-zero.
Hiển thị sample word n-grams và sample char n-grams.
Bước 8. Kết luận thay đổi của feature-engineering v3
TF-IDF là feature representation mới, không phải cộng trực tiếp vào baseline 5619.
Word TF-IDF 6000 và char TF-IDF 3000 tạo tổng 9000 text features.
Các feature này sẽ được ghép thêm keyword và numeric ở bước tiếp theo.
