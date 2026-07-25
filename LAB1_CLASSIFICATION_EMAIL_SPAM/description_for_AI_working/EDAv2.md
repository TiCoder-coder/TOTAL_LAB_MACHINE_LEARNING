Phiên bản v2. Bổ sung EDA trực quan và kiểm tra chất lượng dữ liệu raw
Bước 1. Xác định mục tiêu nâng cấp so với EDAv1
Giữ lại các kiểm tra dữ liệu cơ bản của EDAv1.
Bổ sung bảng tổng quan dữ liệu raw bằng HTML để dễ trình bày.
Tập trung làm rõ missing values, invalid labels, blank text, duplicate rows và header-like rows.
Ghi nhận rõ các cột được dùng cho modeling và các cột bị bỏ qua.
Bước 2. Load dữ liệu raw và tạo bảng schema summary
Đọc file spam.csv bằng encoding phù hợp.
In raw shape để biết số dòng và số cột ban đầu.
Hiển thị danh sách cột gốc.
Tạo bảng gồm column, dtype, missing_count, missing_percent và unique_count.
Tô màu các cột có missing hoặc unique bất thường để dễ quan sát.
Bước 3. Xây dựng raw modeling view
Chỉ lấy hai cột đầu làm label và text.
Đổi tên cột về label và text để notebook thống nhất.
Tạo raw_text bằng bản sao của text.
Tạo label_normalized bằng cách strip và lower label gốc.
Ghi nhận các cột phụ không dùng cho mô hình.
Bước 4. Trực quan missing values
Tính số lượng missing theo từng cột.
Tính tỷ lệ phần trăm missing theo từng cột.
Vẽ bar chart missing_count.
Vẽ bar chart missing_percent.
Ghi chú nếu missing tập trung ở text hoặc label vì hai cột này ảnh hưởng trực tiếp đến training.
Bước 5. Kiểm tra label bất thường
Đếm các giá trị label sau khi normalize.
Xác định label hợp lệ chỉ gồm ham và spam.
Đếm invalid labels nếu có.
Kiểm tra repeated header như label bằng tên cột hoặc text giống header.
Tạo bảng label quality để chuẩn bị cho bước cleaning.
Bước 6. Kiểm tra duplicate và blank text
Đếm text bị null.
Đếm text rỗng hoặc chỉ chứa khoảng trắng.
Đếm duplicate theo cặp label và text.
Tạo bảng tổng hợp data quality issue.
Ghi nhận số dòng có thể bị loại ở bước cleaning.
Bước 7. Phân tích label distribution trước cleaning
Đếm số lượng Ham và Spam ban đầu.
Tính phần trăm từng class.
Vẽ bar chart và pie chart nếu cần.
Ghi nhận dữ liệu có mất cân bằng hay không.
Liên hệ kết quả này với việc phải dùng recall, F1, F2, ROC AUC và PR AUC ở bước evaluation.
Bước 8. Preview nội dung email raw
Tạo text_preview để rút gọn email dài.
Hiển thị một số email Ham và Spam.
Hiển thị riêng các dòng có text quá dài hoặc text nghi ngờ lỗi encoding.
Ghi nhận các pattern như URL, số, chữ in hoa và ký tự đặc biệt.
Bước 9. Kết luận thay đổi của EDAv2
EDA v2 không chỉ xem dữ liệu mà còn đo rõ chất lượng dữ liệu raw.
Kết quả EDA v2 là cơ sở để thiết kế bước clean missing, invalid label, blank text và duplicate.
Các biểu đồ missing và label distribution giúp phần trình bày trực quan hơn.
Đầu ra quan trọng gồm df_raw, df_raw_view, df, overview_df và các bảng diagnostic.
