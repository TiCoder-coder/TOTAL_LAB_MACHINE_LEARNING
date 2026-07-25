Phiên bản v2. Làm rõ cleaning raw data và bảo toàn raw_text
Bước 1. Xác định mục tiêu nâng cấp so với processing-data v1
Giữ lại luồng đọc dữ liệu, chuẩn hóa nhãn và xử lý null.
Bổ sung nguyên tắc không clean/filter quá sớm.
Tách rõ raw_text, clean_text và model_text.
Đảm bảo các bước cleaning có thống kê trước và sau.
Bước 2. Đọc dữ liệu và tạo raw view
Đọc spam.csv vào df_raw.
Lấy hai cột đầu làm label và text.
Tạo df_raw_view để tránh thao tác trực tiếp trên df_raw.
Tạo raw_text bằng bản sao của text.
Tạo label_normalized để chuẩn hóa label phục vụ kiểm tra.
Bước 3. Ghi nhận vấn đề trước cleaning
Đếm missing label.
Đếm missing text.
Đếm blank text.
Đếm invalid label.
Đếm duplicate label + text.
Ghi lại before_rows để so sánh với after_rows.
Bước 4. Clean missing và invalid label
Chỉ giữ label_normalized thuộc ham hoặc spam.
Loại dòng missing text.
Loại dòng blank text.
Map ham thành 0.
Map spam thành 1.
Tạo label_name để dùng cho visualization.
Bước 5. Xử lý duplicate
Đếm số dòng trước khi drop duplicate.
Drop duplicate theo cặp label và text.
Reset index sau khi drop.
Tính duplicate_removed.
Không drop duplicate theo text đơn thuần nếu label khác nhau mà chưa kiểm tra kỹ.
Bước 6. Tạo cleaning summary
Tạo bảng rows before cleaning.
Thêm số missing label removed.
Thêm số invalid label removed.
Thêm số missing message removed.
Thêm số blank message removed.
Thêm số duplicate rows removed.
Thêm rows after cleaning.
Bước 7. Kiểm tra sau cleaning
Kiểm tra df không còn label ngoài 0 và 1.
Kiểm tra text không null.
Kiểm tra raw_text vẫn tồn tại.
Kiểm tra label_name không bị thiếu.
Kiểm tra index đã reset.
Bước 8. Kết luận thay đổi của processing-data v2
Processing v2 làm rõ dữ liệu bị loại vì lý do gì.
raw_text được bảo toàn để phục vụ spam-signal analysis.
df sau cleaning đủ điều kiện để bước text cleaning và EDA tiếp tục chạy ổn định.
