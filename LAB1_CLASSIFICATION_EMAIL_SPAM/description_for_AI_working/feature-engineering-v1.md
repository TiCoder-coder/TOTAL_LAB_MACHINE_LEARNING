Bản v1. Kế hoạch feature engineering ban đầu
Mục tiêu của bản này là phác thảo cách chuyển email text thành feature matrix bằng unigram, bigram, keyword và numeric spam-signal features.

Bước 1. Chọn cột văn bản đầu vào cho mô hình
Xác định cột văn bản cuối cùng sẽ được dùng để tạo feature cho mô hình.
Nếu đã có cột model_text, sử dụng model_text làm đầu vào chính.
Nếu chưa có model_text, sử dụng clean_text làm đầu vào thay thế.
Gán tên thống nhất cho cột văn bản này để các bước phía sau dùng chung một nguồn dữ liệu.
Đảm bảo train, validation và test đều sử dụng cùng một cột văn bản đầu vào.
Ghi nhận đây là bước quan trọng để tránh việc mỗi tập dữ liệu dùng một phiên bản text khác nhau.
Bước 2. Tokenize văn bản
Xây dựng hàm tokenize(text) để tách văn bản thành các token.
Tách văn bản chủ yếu dựa trên khoảng trắng sau khi dữ liệu đã được cleaning.
Đảm bảo token thu được tương đối sạch và có thể dùng trực tiếp cho bước tạo n-gram.
Không dùng tokenizer quá phức tạp nếu mục tiêu là xây dựng pipeline đơn giản, dễ giải thích.
Giữ cách tokenize ổn định giữa train, validation và test.
Kiểm tra thử một vài email để xác nhận kết quả tokenize hợp lý.
Bước 3. Tạo n-gram từ token
Xây dựng hàm make_ngrams_from_tokens(tokens, n).
Với n bằng 1, tạo unigram từ từng token đơn lẻ.
Với n bằng 2, tạo bigram từ hai token liên tiếp.
Nếu số lượng token nhỏ hơn n, trả về danh sách rỗng.
Giữ nguyên thứ tự xuất hiện của token để bigram phản ánh đúng ngữ cảnh trong câu.
Sử dụng kết quả n-gram này làm nền tảng cho Bag-of-Words unigram và bigram.
Bước 4. Xây dựng vocabulary cho unigram
Chỉ sử dụng train set để học vocabulary unigram.
Duyệt qua từng email trong train set.
Tokenize văn bản thành các token đơn.
Dùng document frequency để đếm mỗi từ xuất hiện trong bao nhiêu email.
Loại bỏ các từ có document frequency nhỏ hơn MIN_DF.
Sắp xếp các từ theo tần suất giảm dần.
Giới hạn số lượng unigram bằng MAX_UNIGRAM_FEATURES.
Gắn tiền tố uni: cho từng unigram để phân biệt với các nhóm feature khác.
Lưu kết quả dưới dạng từ điển unigram_vocab.
Bước 5. Xây dựng vocabulary cho bigram
Chỉ sử dụng train set để học vocabulary bigram.
Với từng email trong train set, tokenize văn bản thành token.
Tạo danh sách bigram từ các token đã tách.
Dùng document frequency để đếm mỗi bigram xuất hiện trong bao nhiêu email.
Loại bỏ các bigram có document frequency nhỏ hơn MIN_DF.
Sắp xếp các bigram theo tần suất giảm dần.
Giới hạn số lượng bigram bằng MAX_BIGRAM_FEATURES.
Gắn tiền tố bi: cho từng bigram để phân biệt với unigram.
Lưu kết quả dưới dạng từ điển bigram_vocab.
Bước 6. Gộp các vocabulary text
Dùng hàm combine_vocabularies để nối unigram_vocab và bigram_vocab.
Đảm bảo mỗi term sau khi gộp có một chỉ số cột duy nhất.
Kiểm tra tổng số feature text sau khi gộp vocabulary.
Giữ thứ tự gộp ổn định để tránh lệch chỉ số feature ở các bước sau.
Đảm bảo tên feature vẫn giữ prefix uni: hoặc bi: để dễ phân tích và diễn giải.
Lưu vocabulary cuối cùng để dùng chung cho train, validation và test.
Bước 7. Chuyển text thành ma trận count
Xây dựng hàm text_to_ngram_count_matrix(texts, vocab).
Với mỗi email, tokenize văn bản thành danh sách token.
Tạo unigram và bigram từ danh sách token đó.
Chuyển từng term về đúng tên có prefix như uni: hoặc bi:.
Đếm số lần xuất hiện của từng term bằng Counter.
Gán count của từng term vào đúng cột trong ma trận đặc trưng.
Tạo ma trận count riêng cho train, validation và test.
Luôn dùng chung vocabulary đã học từ train set để tránh data leakage.
Bước 8. Biến đổi count text feature
Xác định chế độ biến đổi text feature thông qua TEXT_FEATURE_MODE.
Nếu mode là count, giữ nguyên số lần xuất hiện của từng term.
Nếu mode là binary, chuyển mọi count lớn hơn 0 thành 1.
Nếu mode là log_count, dùng log1p(count) để giảm ảnh hưởng của các count quá lớn.
Trong notebook hiện tại, text features được dùng ở dạng log_count.
Áp dụng cùng một quy tắc transform cho train, validation và test.
Đảm bảo sau khi biến đổi, các giá trị feature vẫn không âm.
Bước 9. Tạo keyword binary features
Xây dựng danh sách hoặc từ điển các keyword có tín hiệu spam mạnh.
Các keyword có thể gồm free, win, prize, claim, urgent, cash, offer và các từ tương tự.
Với mỗi email, kiểm tra từng keyword có xuất hiện trong nội dung hay không.
Nếu keyword xuất hiện, gán giá trị 1 cho feature tương ứng.
Nếu keyword không xuất hiện, gán giá trị 0 cho feature tương ứng.
Tạo cùng số lượng cột keyword cho train, validation và test.
Các feature keyword giúp mô hình dễ diễn giải hơn khi phân tích lý do email bị gán là Spam.
Bước 10. Tạo numeric spam-signal features
Tạo feature has_url để đánh dấu email có chứa URL hay không.
Tạo feature has_number để đánh dấu email có chứa chữ số hay không.
Tạo feature digit_count để đếm số lượng chữ số trong email.
Tạo feature special_char_count để đếm số lượng ký tự đặc biệt.
Tạo feature exclamation_count để đếm số lượng dấu chấm than.
Tạo feature uppercase_ratio để đo tỷ lệ chữ in hoa trong email.
Bổ sung feature độ dài như model_length nếu muốn đưa trực tiếp vào mô hình.
Bổ sung feature outlier như is_length_outlier hoặc words_removed_by_cap nếu notebook có sử dụng.
Các numeric feature này giúp bổ sung tín hiệu ngoài nội dung từ vựng đơn thuần.
Bước 11. Biến đổi numeric feature về miền phù hợp
Đảm bảo toàn bộ numeric feature đều không âm vì Complement Naive Bayes yêu cầu input không âm.
Với các feature dạng count, có thể dùng log1p để giảm độ lệch của phân bố.
Với các feature dạng tỷ lệ hoặc giá trị liên tục, scale về khoảng từ 0 đến 1 nếu cần.
Khi scale numeric feature, chỉ học min, max hoặc các tham số cần thiết từ train set.
Áp dụng đúng tham số đã học từ train set sang validation và test.
Kiểm tra lại sau khi scale để đảm bảo không xuất hiện giá trị âm hoặc giá trị bất thường.
Bước 12. Gán trọng số cho từng nhóm feature nếu cần
Nếu notebook có keyword_group_weight, nhân toàn bộ ma trận keyword với trọng số này.
Nếu notebook có numeric_group_weight, nhân toàn bộ ma trận numeric với trọng số này.
Mục đích của bước này là kiểm soát mức ảnh hưởng tương đối của từng nhóm feature.
Trọng số nhóm feature có thể giúp cân bằng giữa text feature, keyword feature và numeric feature.
Việc lựa chọn trọng số có thể được điều chỉnh trong quá trình tuning.
Ghi nhận rõ các trọng số đã dùng để tiện so sánh giữa các cấu hình mô hình.
Bước 13. Ghép toàn bộ feature thành hybrid feature matrix
Chuẩn bị ma trận text features đã được transform.
Chuẩn bị ma trận keyword binary features.
Chuẩn bị ma trận numeric và outlier features.
Ghép các ma trận theo chiều cột để tạo feature matrix cuối cùng.
Tạo X_train, X_val và X_test từ cùng một cấu trúc feature.
Đảm bảo thứ tự cột hoàn toàn giống nhau giữa train, validation và test.
Ghi nhận rằng đây là ma trận đầu vào chính cho bước huấn luyện mô hình.
Bước 14. Tạo danh sách tên feature
Tạo danh sách tên cho các unigram feature.
Tạo danh sách tên cho các bigram feature.
Tạo danh sách tên cho các keyword feature.
Tạo danh sách tên cho các numeric feature.
Ghép các danh sách tên feature theo đúng thứ tự cột trong feature matrix cuối cùng.
Lưu lại danh sách feature_names để phục vụ giải thích mô hình.
Sử dụng danh sách này cho các bước phân tích feature importance, SHAP hoặc kiểm tra lỗi feature.
Bước 15. Kiểm tra chất lượng feature matrix
In ra shape của X_train, X_val và X_test.
Kiểm tra tổng số feature trong từng nhóm feature.
Kiểm tra tổng số feature sau khi ghép thành hybrid feature matrix.
Kiểm tra toàn bộ feature có giá trị không âm hay không.
Kiểm tra không có cột bị lệch giữa train, validation và test.
Kiểm tra một vài hàng mẫu để xác nhận feature được tạo đúng.
Nếu phát hiện lỗi shape, lỗi thứ tự cột hoặc giá trị âm, cần xử lý trước khi huấn luyện mô hình.
Bước 16. Tùy chọn feature selection bằng SHAP
Huấn luyện một mô hình tạm trên X_train.
Lấy một tập con feature hoạt động mạnh để tránh SHAP bị lỗi trên dữ liệu quá nhiều chiều.
Tính SHAP values trên tập con feature đã chọn.
Tính mean absolute SHAP value cho từng feature.
Chọn top_k feature quan trọng nhất dựa trên giá trị SHAP trung bình.
Tạo feature_mask để lọc X_train, X_val và X_test.
Dùng các ma trận đã giảm chiều cho bước huấn luyện hoặc so sánh tiếp theo.
Ghi nhận danh sách feature được chọn để phục vụ giải thích kết quả mô hình.
