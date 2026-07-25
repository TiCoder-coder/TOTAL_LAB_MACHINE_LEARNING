Phiên bản v5. Chuẩn hóa train/validation/test split và chống data leakage
Bước 1. Xác định mục tiêu nâng cấp so với processing-data v4
Đảm bảo dữ liệu sau cleaning được chia đúng vai trò.
Tách train, validation và test theo stratified split.
Quy định rõ thông tin nào được học từ train và thông tin nào chỉ được transform.
Bước 2. Chuẩn bị dataframe trước split
Kiểm tra df có label, raw_text, clean_text và model_text.
Kiểm tra label chỉ gồm 0 và 1.
Kiểm tra không còn missing text.
Kiểm tra không còn clean_text rỗng.
Bước 3. Chia dữ liệu stratified
Tạo hàm stratified_split_dataframe.
Shuffle index theo từng label bằng random_state cố định.
Chia từng label thành train, validation và test.
Ghép lại từng split và reset index.
Đảm bảo tỷ lệ xấp xỉ 80/10/10.
Bước 4. Kiểm tra split size
Tạo bảng Train / Validation / Test Size Summary.
Hiển thị rows, columns, shape và percent_of_total.
Kiểm tra tổng rows ba split bằng len(df).
Kiểm tra không trùng index sau reset nếu cần.
Bước 5. Kiểm tra label distribution sau split
Tạo bảng label distribution cho từng split.
Tính count và percent Ham/Spam.
So sánh tỷ lệ Spam giữa train, validation và test.
Xác nhận split không làm lệch class distribution quá mạnh.
Bước 6. Quy tắc chống data leakage
Vocabulary chỉ fit trên train_df.
IDF chỉ fit trên train_df.
Numeric scaler chỉ fit trên train_df.
Feature selector chỉ fit hoặc chọn bằng train/validation.
Threshold chỉ chọn bằng validation.
Test set chỉ dùng cho đánh giá cuối.
Bước 7. Kết luận thay đổi của processing-data v5
Sau version này, notebook có train_df, val_df và test_df rõ ràng.
Các bước feature engineering và model selection phía sau có thể dùng đúng vai trò từng split.
Đây là nền tảng để kết quả test cuối cùng khách quan hơn.
