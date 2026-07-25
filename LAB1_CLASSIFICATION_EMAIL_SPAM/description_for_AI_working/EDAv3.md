Phiên bản v3. Mở rộng EDA cho text cleaning, spam signals và word frequency
Bước 1. Xác định mục tiêu nâng cấp so với EDAv2
Giữ lại raw data quality diagnostics.
Bổ sung phân tích nội dung email sau cleaning.
Bổ sung spam-signal features lấy từ raw_text trước khi mất thông tin do cleaning.
Bổ sung word frequency, bigram và trigram để hiểu rõ nội dung Ham và Spam.
Bước 2. Tạo spam-signal features từ raw_text
Tạo has_url để kiểm tra email có chứa link hay không.
Tạo has_number để kiểm tra email có chữ số hay không.
Tạo digit_count để đếm số chữ số.
Tạo special_char_count để đếm ký tự đặc biệt.
Tạo exclamation_count để đếm dấu chấm than.
Tạo uppercase_ratio để đo tỷ lệ chữ in hoa.
Bước 3. So sánh spam signals giữa Ham và Spam
Group theo label_name.
Tính mean của từng spam-signal feature.
Tạo cột difference_spam_minus_ham.
Vẽ bar chart so sánh Ham và Spam cho từng signal.
Ghi nhận signal nào có khả năng phân biệt hai lớp tốt nhất.
Bước 4. Tạo clean_text để phục vụ EDA sau cleaning
Lowercase toàn bộ text.
Xóa URL.
Xóa email address.
Xóa ký tự đặc biệt không cần thiết.
Chuẩn hóa whitespace.
Loại dòng clean_text rỗng nếu có.
Bước 5. So sánh raw_text và clean_text
Tính số dòng trước và sau text cleaning.
Đếm URL, email pattern, special chars và uppercase trước cleaning.
Đếm lại các thành phần này sau cleaning.
Tạo bảng Text Cleaning Quality Summary.
Hiển thị preview raw_text và clean_text cạnh nhau.
Bước 6. Phân tích độ dài trước và sau cleaning
Tính raw_word_count và raw_char_length.
Tính clean_length.
So sánh phân phối độ dài trước và sau cleaning.
Vẽ histogram hoặc boxplot cho độ dài theo label.
Ghi nhận xem cleaning có làm text gọn hơn nhưng vẫn giữ thông tin chính hay không.
Bước 7. Phân tích top words
Tạo stopword list cơ bản.
Lọc token rỗng, token quá ngắn, token toàn số và token nhiễu.
Đếm top words cho Ham.
Đếm top words cho Spam.
Vẽ horizontal bar chart để so sánh.
Bước 8. Phân tích bigram và trigram
Tạo bigram từ token đã lọc.
Tạo trigram từ token đã lọc.
Đếm top bigram và trigram theo từng label.
Tìm các cụm có tín hiệu spam như click here, free prize, call now hoặc bank account.
Ghi nhận các cụm từ này làm cơ sở cho n-gram feature engineering.
Bước 9. Kết luận thay đổi của EDAv3
EDA v3 chứng minh text sau cleaning tốt hơn dữ liệu raw.
Spam signals cho thấy URL, số, dấu chấm than, uppercase và ký tự đặc biệt có thể hữu ích.
Word frequency và n-gram analysis giúp giải thích vì sao cần unigram, bigram và keyword features.
Đầu ra quan trọng gồm clean_text, clean_length, signal_summary và các biểu đồ frequency.
