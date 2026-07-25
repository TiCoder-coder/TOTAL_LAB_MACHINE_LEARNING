Bản v1. Kế hoạch Optuna tuning ban đầu
Mục tiêu của bản này là mô tả cách dùng Optuna để thử nhiều cấu hình feature/model và chọn bộ tham số tốt hơn trên validation set.

Bước 1. Khởi tạo cấu hình tuning bằng Optuna
Thiết lập trạng thái ngẫu nhiên để quá trình tuning có thể tái lập kết quả.
Quy định số lần thử nghiệm của Optuna, trong bài này là 20 trials.
Xác định metric chính cần tối ưu là validation_f1.
Tắt bớt các warning và log không cần thiết để quá trình chạy notebook gọn hơn.
Khởi tạo sampler của Optuna, cụ thể là TPESampler, để Optuna đề xuất các bộ tham số thông minh hơn thay vì thử ngẫu nhiên hoàn toàn.
Tạo study với mục tiêu maximize, nghĩa là tìm bộ tham số làm cho F1-score trên validation set cao nhất.
Bước 2. Định nghĩa bộ tham số mặc định
Tạo một bộ tham số mặc định cho toàn bộ pipeline tuning.
Các tham số này gồm alpha, threshold, min_df, max_unigram_features, use_bigram, max_bigram_features, text_feature_mode, use_keyword_features, keyword_group_weight, use_numeric_features, numeric_group_weight, use_length_cap và cap_quantile.
Bộ tham số mặc định giúp đảm bảo nếu trial không truyền đủ tham số thì pipeline vẫn có giá trị thay thế để chạy được.
Ghi nhận vai trò của từng tham số, ví dụ alpha dùng để smoothing trong Naive Bayes, threshold dùng để quyết định Spam/Ham, còn các tham số feature dùng để kiểm soát cách tạo ma trận đặc trưng.
Đây là nền tảng để Optuna thay đổi từng tham số trong mỗi trial.
Bước 3. Hoàn thiện bộ tham số cho từng trial
Tạo hàm complete_tuning_params để kết hợp tham số mặc định với tham số do Optuna đề xuất.
Nếu trial chọn không dùng bigram, tự động đặt max_bigram_features bằng 0.
Nếu trial chọn không dùng keyword features, tự động đặt keyword_group_weight bằng 0.0.
Nếu trial chọn không dùng numeric features, tự động đặt numeric_group_weight bằng 0.0.
Nếu trial chọn không dùng length cap, tự động đặt cap_quantile bằng None.
Bước này giúp bộ tham số cuối cùng luôn nhất quán, tránh trường hợp một nhóm feature bị tắt nhưng trọng số hoặc số lượng feature vẫn còn được dùng sai.
Bước 4. Để Optuna đề xuất bộ tham số cho từng trial
Trong mỗi trial, Optuna sẽ đề xuất một bộ tham số khác nhau.
Optuna thử alpha trong khoảng từ 0.001 đến 10 theo thang log để tìm mức smoothing phù hợp cho Complement Naive Bayes.
Optuna thử threshold trong khoảng từ 0.2 đến 0.8 để tìm ngưỡng phân loại Spam/Ham tốt nhất.
Optuna thử min_df từ 1 đến 4 để quyết định một từ hoặc cụm từ phải xuất hiện trong ít nhất bao nhiêu email mới được đưa vào vocabulary.
Optuna thử số lượng unigram tối đa, ví dụ 2500, 3000, 3500 hoặc 4000.
Optuna cũng thử các lựa chọn có dùng bigram, keyword features, numeric features và length cap hay không.
Nếu một nhóm feature được bật, Optuna tiếp tục thử các tham số liên quan như max_bigram_features, keyword_group_weight, numeric_group_weight hoặc cap_quantile.
Kết quả của bước này là một bộ trial_params hoàn chỉnh cho một lần thử nghiệm.
Bước 5. Chuẩn bị dữ liệu theo bộ tham số của trial
Với mỗi bộ tham số được Optuna đề xuất, dữ liệu train và validation sẽ được chuẩn bị lại.
Nếu use_length_cap được bật, hệ thống tính cap_word_limit dựa trên quantile độ dài của clean_length trong train set.
Các email quá dài sẽ được cắt về số từ tối đa theo cap_word_limit để giảm ảnh hưởng của outlier độ dài.
Nếu use_length_cap bị tắt, model_text sẽ dùng trực tiếp clean_text mà không cắt độ dài.
Tạo thêm các biến như model_length, is_length_outlier và words_removed_by_cap để theo dõi độ dài sau xử lý.
Điểm quan trọng là ngưỡng cap được học từ train set, sau đó áp dụng cho validation để tránh data leakage.
Bước 6. Xây dựng vocabulary theo tham số của trial
Tạo unigram vocabulary từ model_text của train set.
Vocabulary unigram được kiểm soát bởi min_df và max_unigram_features do Optuna đề xuất.
Nếu use_bigram được bật, tiếp tục tạo bigram vocabulary từ train set.
Nếu use_bigram bị tắt, bigram vocabulary sẽ là rỗng.
Gộp unigram vocabulary và bigram vocabulary thành một vocabulary chung.
Chỉ xây vocabulary từ train set, không dùng validation hoặc test set để tránh rò rỉ dữ liệu.
Bước này quyết định tập từ/cụm từ nào sẽ trở thành feature cho mô hình.
Bước 7. Tạo ma trận đặc trưng văn bản
Chuyển model_text của train và validation thành n-gram count matrix dựa trên vocabulary vừa xây.
Mỗi dòng trong ma trận là một email.
Mỗi cột là một unigram hoặc bigram được chọn.
Giá trị trong ô biểu diễn số lần xuất hiện, trạng thái xuất hiện hoặc log-count tùy theo text_feature_mode.
Nếu text_feature_mode là count, mô hình dùng số lần xuất hiện gốc.
Nếu text_feature_mode là binary, mô hình chỉ quan tâm từ/cụm từ có xuất hiện hay không.
Nếu text_feature_mode là log_count, mô hình dùng log(1 + count) để giảm ảnh hưởng của các từ xuất hiện quá nhiều lần.
Đây là nhóm feature chính của bài toán phân loại email spam.
Bước 8. Bổ sung keyword features nếu được bật
Nếu use_keyword_features bằng True, hệ thống tạo keyword_signal_matrix cho train và validation.
Các keyword có thể gồm free, win, prize, claim, urgent, cash, offer, call, click và account.
Mỗi keyword feature là giá trị nhị phân, bằng 1 nếu email chứa keyword và bằng 0 nếu không chứa.
Sau đó nhóm keyword features được nhân với keyword_group_weight do Optuna đề xuất.
Nếu use_keyword_features bằng False, nhóm keyword features không được thêm vào ma trận đặc trưng.
Bước này giúp Optuna kiểm tra xem các từ khóa spam thủ công có thật sự cải thiện F1-score hay không.
Bước 9. Bổ sung numeric features nếu được bật
Nếu use_numeric_features bằng True, hệ thống tạo các đặc trưng số như has_url, has_number, digit_count, special_char_count, exclamation_count, uppercase_ratio, model_length, is_length_outlier và words_removed_by_cap.
Các thống kê chuẩn hóa numeric features chỉ được fit trên train set.
Sau đó cùng một cách biến đổi được áp dụng cho validation set.
Nhóm numeric features được nhân với numeric_group_weight do Optuna đề xuất.
Nếu use_numeric_features bằng False, nhóm numeric features không được thêm vào ma trận đặc trưng.
Bước này giúp Optuna kiểm tra xem các tín hiệu hình thức của email như URL, số, dấu chấm than, chữ viết hoa và độ dài có giúp cải thiện mô hình hay không.
Bước 10. Ghép ma trận đặc trưng cho trial
Ghép ngang các nhóm feature đã được bật trong trial.
Nếu trial chỉ dùng unigram, ma trận chỉ gồm unigram features.
Nếu trial dùng thêm bigram, keyword hoặc numeric features, các nhóm này sẽ được nối thêm vào bên phải ma trận.
Ép kiểu dữ liệu về float32 để tiết kiệm bộ nhớ và phù hợp với quá trình train mô hình.
Tạo X_train_trial và X_val_trial cho trial hiện tại.
Lưu metadata của trial, bao gồm vocabulary, numeric stats, cap_word_limit và số lượng feature theo từng nhóm.
Bước này tạo ra bộ dữ liệu hoàn chỉnh để train và đánh giá một trial.
Bước 11. Train Complement Naive Bayes cho từng trial
Khởi tạo mô hình Complement Naive Bayes với alpha do Optuna đề xuất.
Train mô hình bằng X_train_trial và y_train.
Mô hình học prior probability của từng class và xác suất feature theo logic Complement Naive Bayes.
Alpha giúp làm mượt xác suất, tránh trường hợp một feature có xác suất bằng 0.
Sau khi fit xong, mô hình có thể dự đoán xác suất Ham/Spam cho validation set.
Bước này giúp kiểm tra xem bộ tham số hiện tại có tạo ra mô hình tốt hay không.
Bước 12. Dự đoán trên validation set
Dùng mô hình của trial để tính predict_proba trên X_val_trial.
Lấy riêng xác suất của class Spam.
So sánh xác suất Spam với threshold do Optuna đề xuất.
Nếu xác suất Spam lớn hơn hoặc bằng threshold, email được dự đoán là Spam.
Nếu xác suất Spam nhỏ hơn threshold, email được dự đoán là Ham.
Việc threshold cũng được tuning giúp mô hình không bị phụ thuộc vào ngưỡng mặc định 0.5.
Điều này đặc biệt quan trọng vì bài toán spam cần cân bằng giữa bắt đúng spam và hạn chế báo nhầm email bình thường.
Bước 13. Tính metric cho trial
So sánh nhãn dự đoán trên validation set với y_val.
Tính accuracy để xem tỷ lệ dự đoán đúng tổng thể.
Tính precision để xem trong các email dự đoán là Spam có bao nhiêu email thật sự là Spam.
Tính recall để xem trong toàn bộ email Spam thật mô hình bắt được bao nhiêu.
Tính F1-score để cân bằng giữa precision và recall.
Trong pipeline này, validation_f1 được chọn làm objective metric.
Điều đó có nghĩa là Optuna sẽ ưu tiên bộ tham số có F1-score cao nhất trên validation set.
Bước 14. Lưu kết quả của từng trial
Lưu validation_accuracy, validation_precision, validation_recall và validation_f1 vào user attributes của trial.
Lưu thêm total_features để biết trial đó dùng bao nhiêu feature.
Lưu cap_word_limit để biết nếu dùng length cap thì email bị giới hạn ở ngưỡng bao nhiêu từ.
Trả validation_f1 về cho Optuna làm score của trial.
Giải phóng các biến trung gian như X_train_trial, X_val_trial, trial_model và các prediction arrays để tiết kiệm bộ nhớ.
Gọi garbage collection để giảm tải bộ nhớ sau mỗi trial.
Bước này giúp quá trình tuning chạy ổn định hơn khi phải thử nhiều cấu hình khác nhau.
Bước 15. Lặp lại quá trình tuning qua nhiều trials
Optuna lặp lại toàn bộ quy trình trên trong 20 trials.
Mỗi trial là một bộ tham số khác nhau.
Mỗi bộ tham số tạo ra một cách xử lý feature khác nhau, một mô hình khác nhau và một validation F1-score khác nhau.
TPESampler sử dụng kết quả của các trial trước để đề xuất các cấu hình có khả năng tốt hơn ở những trial sau.
F1-score giữa các trial có thể dao động vì mỗi trial thử một tổ hợp tham số khác nhau.
Sau khi chạy đủ số trials, Optuna chọn trial có validation_f1 cao nhất làm best_trial.
Bước 16. Trích xuất bộ tham số tốt nhất
Lấy best_trial từ study sau khi Optuna hoàn thành tuning.
Hoàn thiện lại bộ best_optuna_params bằng complete_tuning_params để đảm bảo các tham số nhất quán.
Lưu best_optuna_alpha từ best_optuna_params.
Lưu best_optuna_threshold từ best_optuna_params.
Lưu best_optuna_validation_f1 từ giá trị của best_trial.
Đây là bộ tham số được chọn để dùng cho các bước train và đánh giá tiếp theo.
Trong kết quả của mô hình, các giá trị tối ưu gồm alpha khoảng 1.9643 và threshold khoảng 0.3871.
Bước 17. Build lại feature matrix cuối cùng bằng best params
Sau khi tìm được bộ tham số tốt nhất, hệ thống xây dựng lại ma trận feature cho train, validation và test.
Lần này không chỉ tạo X_train và X_val mà còn tạo thêm X_test.
Việc build lại dùng đúng best_optuna_params để đảm bảo pipeline cuối cùng khớp với cấu hình Optuna chọn.
Lưu lại unigram_vocab, bigram_vocab, vocab, numeric_feature_stats và cap_word_limit_for_model.
Cập nhật các biến cấu hình như TEXT_FEATURE_MODE, MIN_DF, MAX_UNIGRAM_FEATURES và MAX_BIGRAM_FEATURES theo best params.
Tạo train_feature_df, val_feature_df và test_feature_df để lưu phiên bản dữ liệu đã chuẩn bị theo cấu hình tốt nhất.
Kết quả là bộ feature matrix cuối cùng sẵn sàng cho mô hình cuối.
Bước 18. Tổng hợp kết quả các trials
Lấy danh sách các trial đã hoàn thành.
Tạo bảng optuna_trials_summary gồm trial number, validation_f1, validation_precision, validation_recall và total_features.
Sắp xếp bảng theo validation_f1 giảm dần để xem trial nào tốt nhất.
Hiển thị top trials để so sánh các cấu hình có hiệu năng cao.
Bảng này giúp quan sát rằng trial tốt nhất không nhất thiết là trial có recall cao nhất hoặc precision cao nhất, mà là trial cân bằng tốt nhất theo F1-score.
Đây là cơ sở để giải thích vì sao Optuna chọn một cấu hình cụ thể.
Bước 19. Tạo bảng tham số tối ưu
Tạo bảng optuna_best_parameter_table để trình bày bộ tham số tốt nhất.
Bảng này gồm nhóm tham số, tên tham số, chức năng và giá trị tối ưu.
Các nhóm tham số gồm model hyperparameters, decision threshold, text feature parameters, n-gram parameters, keyword signal parameters, numeric spam-signal parameters, outlier handling parameters, objective metric và search budget.
Bảng này giúp người đọc hiểu từng tham số có vai trò gì trong pipeline.
Đây là phần rất quan trọng khi đưa vào báo cáo hoặc slide vì nó giải thích rõ Optuna đã tối ưu những gì.
Bước 20. Trực quan hóa F1-score theo từng trial
Vẽ biểu đồ Optuna Validation F1 by Trial.
Trục ngang biểu diễn số thứ tự trial.
Trục dọc biểu diễn validation F1-score.
Đường xanh thể hiện F1-score của từng trial.
Đường gạch ngang thể hiện best validation F1 mà Optuna tìm được.
Biểu đồ giúp quan sát sự dao động của F1-score qua các trial.
Kết luận rằng Optuna không cải thiện theo kiểu tăng đều, vì mỗi trial là một cấu hình khác nhau, nhưng cuối cùng vẫn chọn được cấu hình có F1-score tốt nhất.
Bước 21. Tổng hợp số lượng feature sau Optuna
Tạo bảng feature_counts_summary để xem cấu hình tối ưu dùng bao nhiêu feature ở từng nhóm.
Đếm số unigram được giữ lại.
Đếm số bigram được giữ lại.
Đếm số keyword features được dùng.
Đếm số numeric features được dùng.
Tính tổng số feature cuối cùng.
Trong kết quả tối ưu, mô hình sử dụng 4000 unigram, không dùng bigram, không dùng keyword features và không dùng numeric features.
Điều này cho thấy với mô hình Complement Naive Bayes trong bài này, unigram binary features là nhóm đặc trưng hiệu quả nhất trên validation set.
Bước 22. Kiểm tra chất lượng feature matrix cuối cùng
In ra best validation F1, best alpha và best threshold.
In shape của X_train, X_val và X_test sau khi build bằng best params.
Kiểm tra toàn bộ feature có không âm hay không.
Kiểm tra ma trận có chứa NaN hay không.
Việc feature không âm rất quan trọng vì Complement Naive Bayes yêu cầu đầu vào dạng count, tần suất hoặc tín hiệu không âm.
Việc không có NaN giúp đảm bảo mô hình có thể train và predict ổn định.
Nếu các kiểm tra đều đạt, feature matrix cuối cùng có thể được dùng cho bước huấn luyện và đánh giá cuối trên test set.
Bước 23. Rút ra kết luận từ quá trình Optuna tuning
Xác nhận Optuna đã tự động tìm kiếm nhiều cấu hình khác nhau cho toàn bộ pipeline.
Xác nhận bộ tham số tốt nhất được chọn dựa trên validation F1-score.
Xác nhận alpha tối ưu giúp điều chỉnh mức smoothing của Complement Naive Bayes.
Xác nhận threshold tối ưu giúp cân bằng giữa phát hiện Spam và hạn chế báo nhầm Ham.
Xác nhận cấu hình feature tốt nhất không nhất thiết phải dùng nhiều nhóm feature nhất, mà là cấu hình đem lại F1-score tốt nhất trên validation set.
Kết luận rằng Optuna giúp chọn được pipeline cuối cùng khách quan hơn so với chọn tham số thủ công.
Kết quả tuning sẽ được dùng làm nền tảng cho bước đánh giá cuối trên test set và quick test với email mới.
