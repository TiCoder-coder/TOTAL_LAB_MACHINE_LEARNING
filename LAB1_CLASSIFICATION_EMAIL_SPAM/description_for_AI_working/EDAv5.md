Phiên bản v5. Chuẩn hóa EDA thành câu chuyện trình bày và flowchart
Bước 1. Xác định mục tiêu nâng cấp so với EDAv4
Không chỉ chạy thống kê mà còn tổ chức EDA thành câu chuyện có thứ tự.
Thêm flowchart để minh họa luồng phân tích.
Tách rõ raw diagnostics, cleaned diagnostics, text analysis và outlier analysis.
Chuẩn bị các bảng biểu có thể đưa thẳng vào báo cáo.
Bước 2. Tạo flowchart EDA tổng quan
Hiển thị sơ đồ data collection.
Hiển thị sơ đồ EDA.
Hiển thị sơ đồ data processing.
Giải thích thứ tự raw data -> quality check -> cleaning -> text analysis -> outlier analysis.
Đặt flowchart ở đầu mỗi cụm lớn để người xem dễ theo dõi.
Bước 3. Chuẩn hóa bảng HTML
Dùng style thống nhất cho caption, header, cell border và màu nền.
Tô màu label Ham và Spam khác nhau.
Tô màu cảnh báo cho missing, invalid, duplicate và outlier.
Format số lượng bằng dấu phẩy.
Format phần trăm bằng hai chữ số thập phân.
Bước 4. Chuẩn hóa biểu đồ
Đặt title rõ ràng cho từng biểu đồ.
Đặt xlabel, ylabel đầy đủ.
Dùng màu nhất quán cho Ham và Spam.
Không để nhãn trục chồng lên nhau.
Clip p99 cho biểu đồ độ dài để dễ đọc.
Bước 5. Tạo phần insight sau mỗi nhóm phân tích
Sau label distribution, nêu dữ liệu có cân bằng hay không.
Sau missing analysis, nêu dòng nào cần xử lý.
Sau text cleaning, nêu dữ liệu sạch hơn như thế nào.
Sau word frequency, nêu từ/cụm nào có tín hiệu Spam.
Sau outlier analysis, nêu lý do dùng cap length.
Bước 6. Liên kết EDA với feature engineering
Từ top words dẫn sang unigram.
Từ top bigrams/trigrams dẫn sang n-gram features.
Từ URL, số, dấu chấm than, uppercase dẫn sang numeric spam signals.
Từ keyword phổ biến dẫn sang keyword binary features.
Từ outlier length dẫn sang model_text và length/outlier features.
Bước 7. Kết luận thay đổi của EDAv5
EDA v5 biến phần phân tích dữ liệu thành một flow trình bày rõ ràng.
Người xem có thể hiểu vì sao mỗi bước feature engineering được tạo ra.
Các bảng và biểu đồ đều có vai trò dẫn chứng, không chỉ là hiển thị số liệu.
