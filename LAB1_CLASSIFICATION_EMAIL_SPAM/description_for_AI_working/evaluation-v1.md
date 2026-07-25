Bản v1. Kế hoạch evaluation ban đầu
Mục tiêu của bản này là mô tả các bước đánh giá mô hình trên test set bằng confusion matrix, point metrics và curve-based metrics.

Bước 1. Chuẩn bị dữ liệu đầu vào cho đánh giá
Lấy tập dữ liệu kiểm tra gồm X_test và y_test.
Nếu mô hình cần scaling, sử dụng đúng scaler đã được fit từ tập train để transform X_test.
Kiểm tra shape của X_test để đảm bảo khớp với mô hình đã huấn luyện.
Kiểm tra số lượng feature của X_test có giống với lúc train hay không.
Đảm bảo thứ tự các feature trong X_test giống hệt thứ tự feature khi huấn luyện mô hình.
Ghi nhận đây là bước quan trọng để tránh sai lệch kết quả đánh giá do dữ liệu đầu vào không đồng nhất.
Bước 2. Lấy xác suất dự đoán và nhãn dự đoán
Dùng mô hình đã huấn luyện để dự đoán xác suất trên test set.
Với bài toán phân loại spam, trích xác suất thuộc lớp Spam.
Lưu xác suất này vào biến test_spam_proba để phục vụ các metric cần xác suất.
Áp dụng best_threshold đã được chọn từ validation set.
Chuyển xác suất dự đoán thành nhãn nhị phân 0 hoặc 1.
Lưu nhãn dự đoán vào biến test_pred để phục vụ tính confusion matrix và các point metrics.
Bước 3. Tính confusion matrix
So sánh nhãn thật y_test với nhãn dự đoán test_pred.
Tính số lượng True Negative, tức email Ham được dự đoán đúng là Ham.
Tính số lượng False Positive, tức email Ham bị dự đoán nhầm thành Spam.
Tính số lượng False Negative, tức email Spam bị bỏ sót và dự đoán nhầm thành Ham.
Tính số lượng True Positive, tức email Spam được dự đoán đúng là Spam.
Sắp xếp các giá trị này thành ma trận nhầm lẫn 2x2.
Dùng confusion matrix để hiểu rõ mô hình đang mắc lỗi theo hướng nào.
Bước 4. Tính các point metrics cơ bản
Tính Accuracy để biết tỷ lệ dự đoán đúng trên toàn bộ test set.
Tính Precision để biết trong các email bị dự đoán là Spam, có bao nhiêu email thật sự là Spam.
Tính Recall để biết trong các email Spam thật sự, mô hình bắt đúng được bao nhiêu.
Tính F1-score để đánh giá sự cân bằng giữa Precision và Recall.
Nếu bài toán cần ưu tiên Precision hoặc Recall, tính thêm F-beta score.
Ghi nhận rằng trong bài toán spam filtering, không nên chỉ nhìn vào Accuracy vì dữ liệu có thể bị mất cân bằng.
Bước 5. Tính các metric liên quan đến lỗi phân loại
Tính True Positive Rate, chính là Recall của lớp Spam.
Tính False Positive Rate để biết tỷ lệ email Ham bị báo nhầm thành Spam.
Tính Specificity để biết khả năng mô hình nhận đúng email Ham.
Tính False Negative Rate để biết tỷ lệ email Spam bị mô hình bỏ sót.
Tính Balanced Accuracy bằng trung bình giữa Recall của lớp Spam và Specificity của lớp Ham.
Ghi nhận các metric này vì trong bài toán spam, lỗi báo nhầm và lỗi bỏ sót có ý nghĩa thực tế khác nhau.
Bước 6. Tính ROC Curve
Sử dụng toàn bộ xác suất test_spam_proba thay vì chỉ dùng nhãn dự đoán cuối cùng.
Duyệt qua nhiều threshold khác nhau để đánh giá mô hình ở nhiều mức quyết định.
Với mỗi threshold, tính True Positive Rate và False Positive Rate.
Tạo bảng hoặc DataFrame chứa các điểm của ROC Curve.
Sắp xếp các điểm theo False Positive Rate tăng dần.
Nếu cần, bổ sung điểm đầu là 0,0 và điểm cuối là 1,1 để đường ROC hoàn chỉnh.
Bước 7. Tính ROC AUC
Lấy hai vector fpr và tpr từ kết quả ROC Curve.
Tính diện tích dưới đường cong ROC bằng phương pháp hình thang.
Nếu môi trường numpy hỗ trợ np.trapezoid, sử dụng np.trapezoid để tính diện tích.
Nếu không hỗ trợ np.trapezoid, dùng fallback sang np.trapz.
Diễn giải ROC AUC như khả năng mô hình xếp email Spam có điểm xác suất cao hơn email Ham trên nhiều threshold khác nhau.
ROC AUC càng cao thì khả năng phân tách hai lớp của mô hình càng tốt.
Bước 8. Tính Precision-Recall Curve
Dùng xác suất test_spam_proba để duyệt qua nhiều threshold khác nhau.
Ở mỗi threshold, tính Precision tương ứng.
Ở mỗi threshold, tính Recall tương ứng.
Tạo DataFrame chứa các điểm của Precision-Recall Curve.
Quan sát sự đánh đổi giữa Precision và Recall khi thay đổi threshold.
Ghi nhận rằng Precision-Recall Curve đặc biệt hữu ích khi dữ liệu bị mất cân bằng giữa Ham và Spam.
Bước 9. Tính PR AUC và Average Precision
Tính diện tích dưới đường Precision-Recall Curve để thu được PR AUC.
Tính Average Precision để đánh giá chất lượng ranking của mô hình theo góc nhìn Precision-Recall.
So sánh PR AUC với ROC AUC để có cái nhìn đầy đủ hơn về hiệu quả mô hình.
Nếu lớp Spam chiếm tỷ lệ nhỏ hơn lớp Ham, PR AUC thường là metric rất đáng quan tâm.
Ghi nhận rằng PR AUC cao cho thấy mô hình duy trì được Precision tốt khi Recall thay đổi.
Bước 10. Tạo bảng tổng hợp metric
Gom toàn bộ các metric quan trọng vào một bảng duy nhất.
Bảng nên gồm tên metric, giá trị metric và giải thích ngắn gọn.
Các metric có thể bao gồm Accuracy, Precision, Recall, F1-score, Specificity, False Positive Rate, False Negative Rate, Balanced Accuracy, ROC AUC, PR AUC và Average Precision.
Nếu cần, bổ sung thêm support của từng lớp Ham và Spam.
Bảng tổng hợp này giúp người đọc hiểu nhanh chất lượng cuối cùng của mô hình trên test set.
Bước 11. In kết quả dạng dễ đọc
In các metric chính ra màn hình theo format rõ ràng và cố định.
In confusion matrix để quan sát trực tiếp số lượng dự đoán đúng và sai.
In threshold đang được sử dụng để chuyển xác suất thành nhãn dự đoán.
Nếu cần, in thêm số lượng email Ham và Spam trong test set.
Đảm bảo phần kết quả đủ rõ để có thể đưa trực tiếp vào notebook demo hoặc báo cáo cuối cùng.
Bước 12. Trực quan hóa kết quả đánh giá
Vẽ confusion matrix dưới dạng heatmap nếu cần.
Vẽ ROC Curve kèm đường baseline của mô hình dự đoán ngẫu nhiên.
Đánh dấu điểm hoạt động tại threshold đã chọn trên ROC Curve.
Vẽ Precision-Recall Curve để quan sát trade-off giữa Precision và Recall.
Ghi rõ giá trị ROC AUC và PR AUC trên biểu đồ.
Sử dụng các biểu đồ này để minh họa trực quan hiệu quả phân loại của mô hình.
Bước 13. Diễn giải kết quả thực tế
Nếu Precision cao, mô hình ít báo nhầm email Ham thành Spam.
Nếu Recall cao, mô hình bắt được phần lớn email Spam thật sự.
Nếu F1-score cao, mô hình đạt sự cân bằng tốt giữa Precision và Recall.
Nếu Specificity thấp, mô hình có xu hướng làm phiền người dùng vì gắn nhầm email bình thường thành Spam.
Nếu False Negative Rate cao, mô hình bỏ sót nhiều email Spam.
Nếu ROC AUC và PR AUC cao, mô hình có khả năng phân tách hai lớp tốt trên nhiều threshold.
Luôn diễn giải kết quả gắn với mục tiêu thực tế của bài toán spam filtering, thay vì chỉ mô tả con số.
Bước 14. So sánh với mô hình hoặc cấu hình khác
Nếu có nhiều mô hình như Naive Bayes, KNN, Logistic Regression hoặc mô hình sau SHAP selection, lập bảng so sánh các metric chính.
So sánh không chỉ Accuracy mà còn Precision, Recall, F1-score, ROC AUC và PR AUC.
So sánh thêm số lượng feature được sử dụng nếu có feature selection.
So sánh thêm độ phức tạp tính toán và khả năng triển khai nếu cần.
Kết luận mô hình hoặc cấu hình nào phù hợp hơn cho bài toán spam filtering.
Giải thích lý do lựa chọn dựa trên cả hiệu quả dự đoán và ý nghĩa thực tế.
