Bản v1. Kế hoạch train model ban đầu
Mục tiêu của bản này là mô tả quy trình huấn luyện Complement Naive Bayes và chuẩn bị threshold/feature mask trước evaluation.

Bước 1. Xác định dữ liệu đầu vào cho quá trình huấn luyện
Sử dụng các ma trận đặc trưng đã được tạo ở bước feature engineering gồm X_train, X_val và X_test.
Sử dụng các nhãn tương ứng gồm y_train, y_val và y_test.
Kiểm tra lại shape của từng ma trận để chắc chắn số cột đặc trưng giữa train, validation và test hoàn toàn giống nhau.
Kiểm tra lại toàn bộ feature đều không âm vì mô hình Complement Naive Bayes trong notebook yêu cầu điều này.
Kiểm tra lại không có giá trị NaN trong X_train, X_val và X_test trước khi bắt đầu huấn luyện.
Ghi nhận đây là bước kiểm tra quan trọng để tránh lỗi khi fit mô hình.
Bước 2. Xác định cột văn bản và cấu hình feature dùng cho mô hình
Xác nhận cột văn bản cuối cùng được dùng cho modeling là model_text nếu cột này đã được tạo.
Nếu chưa có model_text, sử dụng clean_text làm cột văn bản đầu vào.
Xác nhận text feature mode đang dùng là log_count.
Xác nhận feature matrix cuối cùng là hybrid feature matrix.
Hybrid feature matrix là ma trận được ghép từ unigram features, bigram features, keyword features và numeric spam-signal features.
Ghi nhận lại cấu hình số chiều hiện tại của mô hình để tiện theo dõi trong quá trình huấn luyện và đánh giá.
Bước 3. Xác nhận thành phần của feature matrix trước khi train
Kiểm tra số lượng unigram features đã được giữ lại từ vocabulary train set.
Kiểm tra số lượng bigram features đã được giữ lại từ vocabulary train set.
Kiểm tra số lượng keyword binary features.
Kiểm tra số lượng numeric spam/outlier features.
Tính tổng số feature cuối cùng trong hybrid feature matrix.
Trong notebook hiện tại, tổng số feature cuối cùng là 5019.
Cấu hình này gồm 3500 unigram features, 1500 bigram features, 10 keyword features và 9 numeric features.
Bước 4. Xây dựng lớp mô hình Complement Naive Bayes từ scratch
Tạo class ComplementNaiveBayes để tự cài đặt logic huấn luyện và suy luận.
Khai báo tham số alpha trong hàm khởi tạo để phục vụ smoothing.
Khai báo các thuộc tính cần thiết như classes_, class_log_prior_ và feature_log_prob_.
Đảm bảo class này có đầy đủ các hàm fit, decision_scores, predict_proba và predict.
Mục tiêu của bước này là làm rõ toàn bộ quy trình học của mô hình thay vì chỉ gọi thư viện có sẵn.
Việc tự xây dựng model cũng giúp dễ kiểm soát threshold và dễ giải thích cách mô hình hoạt động.
Bước 5. Huấn luyện class prior trong hàm fit
Trong hàm fit, lấy danh sách các lớp duy nhất từ y_train.
Tính tổng số mẫu huấn luyện để làm mẫu số cho class prior.
Với từng lớp c, tính xác suất tiên nghiệm của lớp đó bằng số mẫu thuộc lớp c chia cho tổng số mẫu train.
Lấy log của xác suất tiên nghiệm để tạo class_log_prior_.
Lưu class_log_prior_ để dùng ở bước tính decision score sau này.
Class prior giúp mô hình biết trước tỷ lệ xuất hiện tương đối của từng lớp trong dữ liệu train.
Bước 6. Huấn luyện complement counts cho từng lớp
Với mỗi lớp c, không dùng trực tiếp dữ liệu của lớp c để tính xác suất feature.
Thay vào đó, lấy toàn bộ các mẫu không thuộc lớp c, tức là phần complement của lớp đó.
Cộng tổng giá trị feature trên tập complement này theo từng cột.
Cộng thêm alpha vào mỗi cột để thực hiện smoothing.
Tính tổng tất cả complement counts sau smoothing để làm mẫu số chuẩn hóa.
Chia từng complement count cho complement total rồi lấy log để tạo feature_log_prob_ cho lớp tương ứng.
Lưu toàn bộ các vector feature log probability vào ma trận feature_log_prob_.
Bước 7. Tính decision scores cho dữ liệu đầu vào
Xây dựng hàm decision_scores(X) để tính điểm cho từng mẫu trên từng lớp.
Dùng phép nhân ma trận giữa X và feature_log_prob_ để tổng hợp mức độ đóng góp của từng feature.
Đổi dấu âm theo đúng công thức đang được cài trong notebook.
Cộng thêm class_log_prior_ vào score của từng lớp.
Trả về ma trận score với số dòng tương ứng số mẫu và số cột tương ứng số lớp.
Ma trận score này sẽ được dùng cho bước tính xác suất dự đoán và dự đoán nhãn.
Bước 8. Tính xác suất dự đoán bằng predict_proba
Từ decision scores, trừ đi giá trị lớn nhất theo từng dòng để giữ ổn định số học.
Lấy exp của các score đã được chuẩn hóa.
Chia từng exp score cho tổng exp score theo từng dòng để thu được xác suất của từng lớp.
Trả về ma trận xác suất, trong đó mỗi dòng là phân phối xác suất trên hai lớp Ham và Spam.
Bước này giúp mô hình không chỉ dự đoán nhãn mà còn sinh được xác suất spam.
Xác suất spam này sẽ được dùng cho threshold tuning ở giai đoạn validation.
Bước 9. Dự đoán nhãn bằng threshold thay vì chỉ lấy argmax
Xây dựng hàm predict(X, threshold=0.5).
Gọi predict_proba(X) để lấy xác suất dự đoán của từng lớp.
Xác định vị trí của lớp Spam, tức là lớp có giá trị nhãn bằng 1.
Trích xác suất spam_proba từ ma trận xác suất.
So sánh spam_proba với threshold đã chọn.
Nếu spam_proba lớn hơn hoặc bằng threshold, gán nhãn dự đoán là 1.
Nếu spam_proba nhỏ hơn threshold, gán nhãn dự đoán là 0.
Cách làm này giúp mô hình linh hoạt hơn trong bài toán spam filtering, nơi Precision và Recall cần được cân bằng theo mục tiêu thực tế.
Bước 10. Huấn luyện một mô hình tạm để phục vụ SHAP analysis
Trước khi có best_alpha cuối cùng, kiểm tra xem biến best_alpha đã tồn tại hay chưa.
Nếu best_alpha chưa tồn tại, tạm thời dùng alpha bằng 0.1 cho bước SHAP analysis.
Tạo mô hình tạm tmp_model = ComplementNaiveBayes(alpha=alpha_for_shap).
Fit mô hình tạm này trên X_train và y_train.
In ra alpha đang dùng để xác nhận cấu hình mô hình tạm.
In ra danh sách classes_ để xác nhận mô hình đã học đủ hai lớp.
Mục tiêu của mô hình tạm là tạo đầu vào phù hợp cho bước phân tích SHAP, không phải là mô hình cuối cùng để báo cáo kết quả test.
Bước 11. Chuẩn bị dữ liệu cho SHAP feature selection
Chọn một tập con phù hợp từ X_train để giảm chi phí tính toán SHAP.
Nếu số chiều feature quá lớn, chỉ lấy các feature hoạt động mạnh hoặc các cột có tín hiệu rõ.
Chuẩn bị một tập background nhỏ để SHAP dùng làm nền so sánh.
Chuẩn bị một tập sample nhỏ để tính SHAP values.
Đảm bảo dữ liệu đầu vào cho SHAP vẫn giữ đúng thứ tự cột của feature matrix gốc.
Mục đích của bước này là tìm ra những feature có ảnh hưởng lớn nhất đến quyết định của mô hình.
Bước 12. Tính SHAP values cho mô hình tạm
Dùng mô hình tạm đã train để sinh xác suất hoặc decision output cho SHAP explainer.
Tính SHAP values trên tập sample đã chọn.
Gom giá trị SHAP theo từng feature.
Tính mean absolute SHAP value để đo mức ảnh hưởng trung bình của từng feature.
Sắp xếp feature theo độ quan trọng giảm dần.
Bước này giúp chuyển từ ma trận nhiều nghìn chiều sang một tập feature cô đọng hơn.
Các feature có SHAP value lớn thường là những feature đóng góp mạnh hơn vào quyết định của mô hình.
Bước 13. Chọn tập feature quan trọng nhất từ SHAP
Chọn top_k feature có mean absolute SHAP value cao nhất.
Tạo feature_mask hoặc danh sách chỉ số cột được giữ lại.
Áp dụng feature_mask đó lên X_train, X_val và X_test.
Tạo ra các ma trận đặc trưng đã giảm chiều nhưng vẫn tương thích với mô hình Complement Naive Bayes.
Ghi lại danh sách selected features để phục vụ giải thích mô hình và báo cáo sau này.
Đảm bảo train, validation và test đều được lọc theo cùng một feature_mask để tránh lệch cột.
Bước 14. Xác định alpha cuối cùng để huấn luyện mô hình chính
Sau khi đã có dữ liệu đầu vào cuối cùng, xác định giá trị alpha sẽ dùng cho mô hình chính.
Nếu notebook có bước tuning riêng, lấy alpha tốt nhất từ quá trình tuning.
Nếu chưa có tuning hoàn chỉnh, sử dụng giá trị alpha mặc định hoặc giá trị đang cho kết quả tốt trên validation.
Ghi nhận rõ alpha cuối cùng vì đây là siêu tham số quan trọng của Complement Naive Bayes.
Alpha giúp smoothing xác suất feature và giảm rủi ro xác suất bằng 0.
Việc chọn alpha phù hợp có thể ảnh hưởng đến khả năng tổng quát hóa của mô hình.
Bước 15. Huấn luyện mô hình Complement Naive Bayes chính trên train set
Tạo model chính với alpha đã chọn.
Fit model trên X_train và y_train.
Nếu notebook đang dùng nhánh SHAP feature selection, fit model trên ma trận train đã được giảm chiều.
Kiểm tra lại classes_ sau khi train để chắc chắn mô hình học đủ hai lớp 0 và 1.
Lưu các tham số đã học như class_log_prior_ và feature_log_prob_.
Các tham số này sẽ được dùng để suy luận trên validation set và test set.
Sau bước này, mô hình chính đã sẵn sàng cho threshold tuning.
Bước 16. Dự đoán trên validation set để chọn threshold
Gọi predict_proba trên X_val để lấy xác suất spam cho từng email trong validation set.
Thử nhiều threshold khác nhau thay vì cố định threshold bằng 0.5.
Với mỗi threshold, chuyển xác suất spam thành nhãn dự đoán bằng hàm predict.
Tính các metric như Precision, Recall và F1-score trên validation set.
So sánh kết quả giữa các threshold để chọn best_threshold phù hợp nhất với mục tiêu bài toán.
Không được dùng test set để chọn threshold.
Validation set là nơi duy nhất được dùng để điều chỉnh threshold trước khi đánh giá cuối cùng.
Bước 17. Cố định mô hình và threshold cuối cùng
Sau khi đã chọn được alpha và threshold phù hợp từ train cùng validation, cố định toàn bộ pipeline huấn luyện.
Không thay đổi thêm feature set, alpha hoặc threshold sau khi bắt đầu nhìn vào test set.
Lưu lại mô hình cuối cùng để phục vụ bước đánh giá.
Lưu lại feature_mask cuối cùng nếu có sử dụng SHAP feature selection.
Lưu lại best_threshold cuối cùng đã được chọn từ validation set.
Việc cố định các thành phần này giúp đảm bảo test set được dùng đúng vai trò là dữ liệu đánh giá cuối cùng.
Bước 18. Chuẩn bị đầu ra cho bước đánh giá
Truyền mô hình cuối cùng sang bước evaluation.
Truyền X_test và y_test đúng theo cùng không gian feature đã dùng khi train.
Nếu có SHAP-based feature selection, X_test cũng phải được lọc đúng theo cùng feature_mask.
Dùng best_threshold đã được chọn từ validation để tạo dự đoán nhị phân trên test set.
Đảm bảo toàn bộ quá trình đánh giá sử dụng đúng một mô hình đã được cố định.
Không phát sinh thêm tuning mới ở giai đoạn test evaluation.
Bước 19. Chuẩn bị quy trình suy luận cho email mới
Với email mới, áp dụng đúng pipeline đã dùng trong notebook.
Bắt đầu từ raw email.
Làm sạch văn bản để tạo clean_text.
Nếu có xử lý outlier độ dài, cap văn bản để tạo model_text.
Chuyển email sang hybrid feature vector bằng đúng vocabulary đã học từ train.
Áp dụng đúng keyword rules và numeric rules đã thiết kế trong feature engineering.
Nếu đang dùng SHAP-selected features, lọc feature theo cùng feature_mask.
Đưa feature vector vào Complement Naive Bayes để tính xác suất spam.
So sánh xác suất spam với validation-selected threshold để ra dự đoán cuối cùng là Ham hoặc Spam.
