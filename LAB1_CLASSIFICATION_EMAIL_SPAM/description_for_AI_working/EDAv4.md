Phiên bản v4. Bổ sung outlier analysis và so sánh độ dài email
Bước 1. Xác định mục tiêu nâng cấp so với EDAv3
Giữ lại phân tích text và spam signals.
Bổ sung phân tích sâu về outlier độ dài.
Không xóa outlier tùy tiện mà đo trước ảnh hưởng của chúng.
Chuẩn bị thông tin cho bước tạo model_text và cap length.
Bước 2. Tính thống kê độ dài raw
Tính raw_char_length cho từng email.
Tính raw_word_count cho từng email.
Tính avg_word_length.
Group theo label_name để lấy describe.
Quan sát min, max, mean, median, q75, q95 và q99.
Bước 3. Trực quan phân phối độ dài
Vẽ histogram word count theo Ham và Spam.
Vẽ histogram character length theo Ham và Spam.
Clip biểu đồ ở p99 để tránh một vài email cực dài làm méo trục.
Vẽ boxplot word count theo label.
Vẽ boxplot character length theo label.
Bước 4. Xác định ngưỡng outlier
Tính word_p99 từ raw_word_count.
Tính char_p99 từ raw_char_length.
Đếm số email vượt word_p99.
Đếm số email vượt char_p99 nếu cần.
Tạo bảng Outlier Summary để trình bày rõ ngưỡng và số lượng.
Bước 5. Hiển thị top longest messages
Sắp xếp email theo raw_word_count giảm dần.
Lấy top email dài nhất.
Tạo text_preview để xem nội dung email dài.
Giữ label_name, raw_char_length, raw_word_count và text_preview.
Ghi nhận xem outlier là dữ liệu thật hay lỗi lặp nội dung.
Bước 6. Kiểm tra clean length outliers
Sắp xếp theo clean_length giảm dần.
Hiển thị top clean_text outliers.
So sánh raw_word_count và clean_length.
Kiểm tra xem cleaning có giảm nhiễu nhưng vẫn còn email quá dài hay không.
Bước 7. Định hướng xử lý outlier
Không xóa outlier ngay vì email dài vẫn có thể là dữ liệu hợp lệ.
Tạo model_text bằng cách cap số từ ở ngưỡng hợp lý.
Tạo model_length để đo độ dài sau cap.
Tạo is_length_outlier để model biết email này từng vượt ngưỡng.
Tạo words_removed_by_cap để giữ thông tin lượng text bị cắt.
Bước 8. Kết luận thay đổi của EDAv4
EDA v4 giúp chứng minh vì sao cần outlier handling.
Outlier được xử lý bằng cap length thay vì drop rows.
Chiến lược này giảm chi phí vectorization nhưng vẫn giữ lại email trong dataset.
Đầu ra quan trọng gồm length_summary, longest_messages và outlier_threshold.
