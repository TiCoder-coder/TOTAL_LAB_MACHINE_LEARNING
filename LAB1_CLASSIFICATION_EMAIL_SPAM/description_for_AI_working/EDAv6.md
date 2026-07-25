Phiên bản v6. Final EDA audit cho notebook hoàn chỉnh
Bước 1. Xác định mục tiêu final audit
Kiểm tra lại toàn bộ EDA có khớp với notebook hiện tại hay không.
Đảm bảo không còn phân tích dùng biến cũ hoặc cột cũ.
Đảm bảo các output EDA phục vụ đúng cho data preparing, feature engineering và evaluation.
Bước 2. Audit raw data overview
Kiểm tra df_raw được load thành công.
Kiểm tra raw shape hiển thị đúng.
Kiểm tra hai cột đầu được lấy làm label và text.
Kiểm tra raw_text được preserve trước cleaning.
Kiểm tra ignored columns được ghi nhận rõ.
Bước 3. Audit data quality diagnostics
Kiểm tra missing_count và missing_percent.
Kiểm tra invalid labels.
Kiểm tra blank text.
Kiểm tra duplicate rows.
Kiểm tra header-like rows.
Đảm bảo các lỗi này được xử lý ở bước cleaning phía sau.
Bước 4. Audit label distribution
Kiểm tra label_name đã được tạo đúng từ label.
Kiểm tra Ham và Spam đều tồn tại.
Kiểm tra phần trăm label được tính đúng.
Đảm bảo phân phối label được hiển thị trước và sau cleaning nếu cần.
Bước 5. Audit text cleaning analysis
Kiểm tra clean_text tồn tại.
Kiểm tra clean_length tồn tại.
Kiểm tra raw_text không bị ghi đè.
Kiểm tra bảng so sánh raw_text và clean_text.
Đảm bảo không còn lỗi KeyError do thiếu clean_text.
Bước 6. Audit spam-signal analysis
Kiểm tra has_url, has_number, digit_count, special_char_count, exclamation_count và uppercase_ratio.
Kiểm tra các signal được tính từ raw_text.
Kiểm tra bảng signal_summary có Ham và Spam.
Đảm bảo biểu đồ spam signals không lỗi do thiếu label_name.
Bước 7. Audit n-gram analysis
Kiểm tra stopword list được dùng ổn định.
Kiểm tra top words, bigrams và trigrams chạy được.
Kiểm tra biểu đồ không bị trống do thiếu clean_text.
Đảm bảo token nhiễu được ghi nhận nếu vẫn xuất hiện.
Bước 8. Audit outlier analysis
Kiểm tra raw_word_count và raw_char_length.
Kiểm tra p99 threshold.
Kiểm tra longest raw messages và clean length outliers có text_preview.
Kiểm tra model_text, model_length, is_length_outlier và words_removed_by_cap được tạo trước feature engineering.
Bước 9. Kết luận EDAv6
EDA v6 là phiên bản hoàn chỉnh để trình bày trong báo cáo.
Nó chứng minh dữ liệu đã được hiểu trước khi train model.
Nó tạo cầu nối rõ ràng giữa raw data, cleaning, feature engineering và model evaluation.
