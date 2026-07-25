Bản v1. Kế hoạch xử lý dữ liệu ban đầu
Mục tiêu của bản này là mô tả luồng data processing cơ bản từ raw data đến dữ liệu sạch sẵn sàng cho feature engineering.

Bước 1. Đọc dữ liệu thô
Nạp dữ liệu từ file nguồn vào pandas DataFrame.
Kiểm tra nhanh dữ liệu sau khi đọc bằng cách xem shape và một vài dòng đầu tiên.
Xác định cột chứa nhãn và cột chứa nội dung email.
Đổi tên cột nếu cần để thống nhất cách xử lý trong toàn bộ notebook.
Giữ lại các cột cần thiết cho pipeline, ví dụ cột nhãn và cột văn bản.
Ghi nhận các cột thừa hoặc cột không cần thiết để loại bỏ ở bước xử lý dữ liệu.
Bước 2. Chuẩn hóa nhãn
Chuyển nhãn gốc về định dạng thống nhất.
Map nhãn ham thành 0.
Map nhãn spam thành 1.
Tạo cột mô tả nhãn nếu cần để phục vụ trực quan hóa và thống kê.
Kiểm tra lại việc map nhãn để đảm bảo không bị đảo nhãn.
Xác nhận không còn giá trị nhãn lạ hoặc nhãn bị thiếu.
Đảm bảo cột nhãn số có thể dùng trực tiếp cho mô hình phân loại.
Bước 3. Kiểm tra dữ liệu thiếu và dữ liệu lỗi
Kiểm tra số lượng giá trị null trong từng cột.
Kiểm tra các dòng có nội dung email rỗng, chỉ chứa khoảng trắng hoặc không hợp lệ.
Nếu số lượng dòng lỗi ít, loại bỏ các dòng không thể sử dụng.
Nếu cần giữ dữ liệu, thay giá trị null bằng chuỗi rỗng trước khi xử lý tiếp.
Kiểm tra lại dữ liệu sau khi xử lý null để đảm bảo không còn lỗi nghiêm trọng.
Ghi lại số dòng bị loại bỏ để theo dõi ảnh hưởng của bước cleaning.
Bước 4. Chuẩn hóa cột văn bản gốc
Ép cột văn bản về kiểu chuỗi bằng astype(str).
Lưu lại cột raw_text để giữ nguyên nội dung email gốc.
Sử dụng raw_text cho các bước EDA, so sánh trước và sau cleaning nếu cần.
Tạo cột làm việc chính như text hoặc raw_text tùy theo cấu trúc notebook.
Không ghi đè trực tiếp toàn bộ dữ liệu gốc nếu vẫn cần dùng cho phân tích sau này.
Đảm bảo mọi dòng dữ liệu đều có định dạng văn bản hợp lệ trước khi cleaning.
Bước 5. Tạo các thống kê độ dài ban đầu
Tính raw_char_length theo số ký tự của email gốc.
Tính raw_word_count theo số từ của email gốc.
Dùng các thống kê này để phát hiện email cực ngắn hoặc cực dài.
Tính các thống kê mô tả như min, max, mean, median và quartile.
Ghi nhận các quantile quan trọng như q95 và q99 để chuẩn bị cho bước xử lý outlier.
Sử dụng kết quả này làm cơ sở so sánh với độ dài sau khi cleaning.
Bước 6. Làm sạch văn bản
Chuyển toàn bộ văn bản về chữ thường.
Xóa URL bằng biểu thức chính quy.
Xóa địa chỉ email bằng biểu thức chính quy.
Xóa hoặc thay thế các ký tự không cần thiết như dấu câu đặc biệt.
Giữ lại chữ cái, chữ số và khoảng trắng theo đúng thiết kế của notebook.
Chuẩn hóa nhiều khoảng trắng liên tiếp thành một khoảng trắng duy nhất.
Cắt khoảng trắng ở đầu và cuối chuỗi.
Lưu kết quả sau khi làm sạch vào cột clean_text.
Bước 7. Tính lại độ dài sau cleaning
Tính clean_length là số từ trong clean_text.
So sánh clean_length với raw_word_count để xem cleaning đã loại bỏ bao nhiêu nhiễu.
Kiểm tra xem có dòng nào trở thành chuỗi rỗng sau cleaning hay không.
Nếu có dòng rỗng sau cleaning, cân nhắc loại bỏ vì không còn thông tin ngôn ngữ hữu ích.
Reset lại index sau khi lọc bỏ các dòng không hợp lệ.
Đảm bảo cột clean_text đã sẵn sàng để dùng cho bước xử lý outlier hoặc feature engineering.
Bước 8. Phân tích và xử lý outlier độ dài
Dùng clean_length để phân tích phân bố độ dài email sau cleaning.
Xác định các email quá dài có thể gây nhiễu hoặc làm lệch feature text.
Tính ngưỡng cap độ dài dựa trên phân bố độ dài và OUTLIER_CAP_QUANTILE.
Xây dựng hàm cap_text_to_max_words(text, max_words) để giới hạn số từ tối đa.
Cắt bớt phần cuối của email nếu số từ vượt quá ngưỡng đã chọn.
Lưu văn bản sau khi cap vào cột model_text.
Tính model_length là số từ sau khi xử lý cap.
Tính words_removed_by_cap để biết mỗi email bị cắt bao nhiêu từ.
Nếu cần, tạo thêm cờ is_length_outlier để đánh dấu email quá dài.

Bước 9. Chuẩn bị văn bản đầu vào cuối cùng cho mô hình
Xác định cột văn bản cuối cùng sẽ được dùng cho modeling.
Nếu đã có cột model_text, ưu tiên sử dụng model_text.
Nếu chưa có xử lý outlier, sử dụng clean_text làm cột đầu vào cho mô hình.
Đặt tên thống nhất cho cột được dùng trong modeling, ví dụ TEXT_COLUMN_FOR_MODEL.
Đảm bảo toàn bộ pipeline phía sau chỉ dùng một cột văn bản đầu vào thống nhất.
Kiểm tra một vài dòng mẫu để xác nhận văn bản cuối cùng vẫn giữ được nội dung quan trọng.
Bước 10. Chia dữ liệu thành train, validation và test
Tách dữ liệu thành ba tập train, validation và test.
Đảm bảo nhãn của ba tập được tách tương ứng chính xác với dữ liệu văn bản.
Nếu dùng train_test_split, nên dùng stratify=y để giữ tỷ lệ Ham và Spam ổn định giữa các tập.
Đặt random_state cố định để kết quả chia dữ liệu có thể tái lập.
Sử dụng train set để học vocabulary, scaler và mô hình.
Sử dụng validation set để chọn threshold, chọn hyperparameter hoặc so sánh cấu hình.
Chỉ sử dụng test set ở bước đánh giá cuối cùng.
Bước 11. Tránh data leakage trong toàn bộ pipeline
Không học vocabulary từ validation hoặc test set.
Không tính min, max, mean hoặc các tham số scale từ validation hoặc test set.
Không chọn threshold bằng test set.
Không dùng test set để quyết định cách feature engineering.
Không điều chỉnh hyperparameter dựa trên kết quả test set.
Mọi thống kê phục vụ transform phải được học từ train set.
Sau đó, áp dụng đúng các thống kê đã học từ train set sang validation và test.
Bước 12. Kiểm tra tính hợp lệ của dữ liệu sau xử lý
Kiểm tra lại kích thước của train_df, val_df và test_df.
Kiểm tra không còn giá trị null trong cột văn bản đầu vào cuối cùng.
Kiểm tra độ dài email sau cap không vượt ngưỡng đã chọn.
Kiểm tra phân bố nhãn ở từng tập dữ liệu.
Kiểm tra một vài email mẫu sau cleaning và sau cap.
Đảm bảo cleaning không làm mất toàn bộ nội dung quan trọng của email.
Xác nhận dữ liệu đã sẵn sàng để chuyển sang bước feature engineering.
