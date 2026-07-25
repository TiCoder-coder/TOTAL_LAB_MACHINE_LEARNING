Phiên bản v3. Chuẩn hóa text cleaning và kiểm chứng chất lượng sau cleaning
Bước 1. Xác định mục tiêu nâng cấp so với processing-data v2
Giữ lại cleaning missing, invalid label và duplicate.
Bổ sung text cleaning có kiểm chứng định lượng.
Không chỉ tạo clean_text mà còn chứng minh clean_text tốt hơn raw_text.
Bước 2. Định nghĩa hàm clean_text
Chuyển text thành string.
Lowercase toàn bộ text.
Xóa URL bằng regex.
Xóa email address bằng regex.
Thay ký tự không phải chữ, số hoặc khoảng trắng bằng khoảng trắng.
Chuẩn hóa nhiều khoảng trắng thành một khoảng trắng.
Strip khoảng trắng đầu cuối.
Bước 3. Tạo clean_text
Áp dụng clean_text lên cột text.
Lưu kết quả vào df["clean_text"].
Tính clean_length bằng số token trong clean_text.
Kiểm tra số dòng clean_text rỗng.
Loại dòng rỗng sau cleaning nếu có.
Bước 4. So sánh raw_text và clean_text
Đếm số dòng có URL trong raw_text.
Đếm số dòng có URL trong clean_text.
Đếm email pattern trước và sau cleaning.
Đếm special characters trước và sau cleaning.
Đếm uppercase trước và sau cleaning.
Tạo bảng Text Cleaning Quality Summary.
Bước 5. Preview text trước và sau cleaning
Tạo raw_text_preview.
Tạo clean_text_preview.
Hiển thị label_name, raw length, clean length và preview.
Kiểm tra bằng mắt xem cleaning có xóa quá mức không.
Ghi nhận các token nhiễu còn lại nếu có.
Bước 6. Kiểm tra độ dài sau cleaning
Tính raw_word_count nếu chưa có.
So sánh raw_word_count với clean_length.
Vẽ biểu đồ phân phối clean_length.
Kiểm tra email quá ngắn sau cleaning.
Kiểm tra email quá dài sau cleaning.
Bước 7. Kết luận thay đổi của processing-data v3
clean_text trở thành cột chuẩn cho phân tích text.
raw_text vẫn giữ lại cho spam-signal và inference preview.
Text cleaning được chứng minh bằng bảng so sánh thay vì chỉ mô tả bằng lời.
