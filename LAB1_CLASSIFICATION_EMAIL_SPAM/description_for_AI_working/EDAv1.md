Bản v1. Kế hoạch EDA ban đầu
Mục tiêu của bản này là phác thảo các bước phân tích dữ liệu email spam/ham ở mức nền tảng trước khi notebook được bổ sung thêm trực quan hóa, audit và kiểm chứng chi tiết.

Bước 1. Nạp dữ liệu vào DataFrame
Đọc file dữ liệu gốc vào DataFrame.
Kiểm tra nhanh số dòng và số cột của dữ liệu.
In ra vài dòng đầu tiên để xác nhận dữ liệu đã được đọc đúng.
Xác định cột chứa nhãn và cột chứa nội dung email.
Nếu tên cột gốc chưa rõ ràng, đổi tên về dạng dễ dùng như label_raw và text.
Bước 2. Kiểm tra cấu trúc dữ liệu ban đầu
Kiểm tra kích thước của bảng dữ liệu.
Kiểm tra danh sách tên cột.
Kiểm tra kiểu dữ liệu của từng cột.
Xác nhận rằng cột nhãn là dữ liệu phân loại và cột văn bản là dữ liệu chuỗi.
Nếu phát hiện cột thừa hoặc cột chỉ số không cần thiết, ghi nhận để xử lý ở bước cleaning.
Bước 3. Xem trước nội dung email
Trích một số email đầu tiên để xem mẫu dữ liệu thực tế.
Tạo cột preview rút gọn để nhìn nhanh nội dung mà không quá dài.
Tính trước độ dài của message theo số ký tự.
Tính trước word_count theo số từ.
So sánh nhanh giữa các email ngắn, trung bình và rất dài.
Ghi nhận xem email có chứa URL, chữ in hoa, số, ký tự đặc biệt hoặc pattern spam phổ biến hay không.
Bước 4. Chuẩn hóa nhãn để phục vụ phân tích
Chuyển nhãn văn bản như ham, spam sang nhãn số như 0 và 1 nếu cần.
Tạo thêm cột mô tả nhãn dạng dễ đọc như label_name với hai giá trị Ham và Spam.
Kiểm tra lại xem việc map nhãn có đúng với dữ liệu gốc không.
Đảm bảo không có nhãn ngoài hai lớp chính.
Bước 5. Phân tích phân bố lớp
Đếm số lượng email thuộc lớp Ham.
Đếm số lượng email thuộc lớp Spam.
Tính tỷ lệ phần trăm của từng lớp.
Vẽ biểu đồ cột hoặc biểu đồ tròn để trực quan hóa phân bố lớp.
Kết luận xem dữ liệu có mất cân bằng hay không.
Nếu mất cân bằng, ghi nhận điều này vì nó ảnh hưởng đến cách chọn metric và mô hình.
Bước 6. Phân tích độ dài email ở dữ liệu thô
Tạo cột raw_char_length để lưu số ký tự của email gốc.
Tạo cột raw_word_count để lưu số từ của email gốc.
Tạo thêm cột raw_length nếu muốn chuẩn hóa cách gọi độ dài theo số từ.
Tính các thống kê mô tả như min, max, mean, median và quartile.
Tính thêm các quantile quan trọng như q95 và q99 để quan sát phần đuôi của phân bố.
Kiểm tra xem có email cực ngắn hoặc cực dài bất thường hay không.
Bước 7. So sánh độ dài giữa Ham và Spam
Nhóm dữ liệu theo cột label_name.
Tính thống kê độ dài riêng cho nhóm Ham.
Tính thống kê độ dài riêng cho nhóm Spam.
So sánh mean và median giữa hai lớp.
Kiểm tra xem email Spam có xu hướng ngắn hơn, dài hơn hay biến động nhiều hơn email Ham hay không.
Ghi nhận sự khác biệt này vì độ dài email có thể trở thành một đặc trưng hữu ích cho mô hình.
Bước 8. Tính thêm các thống kê mô tả nội dung
Tính avg_word_length để xem trung bình mỗi từ dài bao nhiêu ký tự.
Kiểm tra tần suất xuất hiện của chữ số trong email.
Kiểm tra tần suất xuất hiện của URL trong email.
Kiểm tra tần suất xuất hiện của dấu chấm than, ký tự đặc biệt và chữ in hoa.
So sánh các đặc điểm này giữa hai lớp Ham và Spam.
Ghi nhận xem các pattern như URL, số điện thoại, ký tự đặc biệt hoặc chữ in hoa có xuất hiện nổi bật hơn ở lớp Spam hay không.
Bước 9. Trực quan hóa phân bố độ dài email
Vẽ histogram cho số ký tự hoặc số từ của email.
Vẽ boxplot để so sánh độ dài email giữa hai lớp Ham và Spam.
Nếu cần, dùng thêm KDE hoặc density plot để quan sát hình dạng phân bố.
Kiểm tra xem phân bố độ dài có bị lệch phải hay không.
Xác định xem có nhiều outlier ở phía các email quá dài hay không.
Ghi nhận các điểm bất thường để cân nhắc xử lý trong bước cleaning hoặc feature engineering.
Bước 10. Phân tích token và các từ phổ biến
Tách từ từ dữ liệu văn bản thô hoặc dữ liệu đã làm sạch sơ bộ.
Đếm tần suất xuất hiện của từng token trong toàn bộ dữ liệu.
Lọc bỏ các token quá nhiễu như token rỗng, token chỉ chứa ký tự lạ hoặc token không có ý nghĩa.
Lấy danh sách các từ xuất hiện nhiều nhất trong toàn bộ tập dữ liệu.
Lấy danh sách các từ xuất hiện nhiều nhất trong nhóm Ham.
Lấy danh sách các từ xuất hiện nhiều nhất trong nhóm Spam.
So sánh sự khác biệt giữa các từ phổ biến của hai nhóm để tìm tín hiệu phân biệt Ham và Spam.
Bước 11. Phân tích cụm từ hai từ nếu cần
Tạo bigram từ chuỗi token của email.
Đếm tần suất xuất hiện của các bigram phổ biến.
Quan sát các cụm từ có tín hiệu spam như claim prize, call now, free entry hoặc click here.
So sánh bigram phổ biến giữa lớp Ham và Spam.
Ghi nhận rằng nhiều tín hiệu spam có thể xuất hiện rõ hơn ở cấp cụm từ thay vì từng từ đơn lẻ.
Sử dụng kết quả này làm cơ sở để cân nhắc dùng n-gram trong bước vectorization.
Bước 12. Rút ra kết luận từ quá trình EDA
Xác nhận bộ dữ liệu là bài toán phân loại nhị phân giữa Ham và Spam.
Xác nhận phân bố nhãn có thể bị mất cân bằng.
Xác nhận độ dài email có phân bố lệch và có thể tồn tại outlier.
Xác nhận văn bản chứa nhiều tín hiệu hữu ích như URL, chữ số, dấu chấm than, chữ in hoa, từ khóa quảng cáo và cụm từ spam.
Kết luận rằng cần thực hiện các bước làm sạch văn bản, xử lý dữ liệu nhiễu và thiết kế đặc trưng trước khi huấn luyện mô hình.
Ghi nhận rằng pipeline mô hình nên kết hợp cả text feature và numeric feature nếu các thống kê EDA cho thấy chúng có khả năng phân biệt tốt.
