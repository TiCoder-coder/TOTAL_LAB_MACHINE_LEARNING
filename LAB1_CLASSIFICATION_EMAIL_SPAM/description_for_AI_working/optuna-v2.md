Phiên bản v2. Tách default branch và Optuna branch cho model selection
Bước 1. Xác định mục tiêu nâng cấp so với optuna v1
Không dùng Optuna như lựa chọn duy nhất.
Tạo nhánh default parameters để làm baseline công bằng.
Tạo nhánh Optuna parameters để xem tuning có cải thiện không.
So sánh cả hai nhánh trên validation set.
Bước 2. Xác định thuật toán tham gia model selection
Thêm Complement Naive Bayes.
Thêm Linear SVM.
Đảm bảo cả hai thuật toán dùng cùng X_train, X_val, y_train và y_val.
Đảm bảo cả hai dùng cùng selected feature set sau SHAP.
Bước 3. Tạo bảng default parameter reference
Liệt kê tham số mặc định cho Complement Naive Bayes.
Liệt kê tham số mặc định cho Linear SVM.
Ghi rõ chức năng từng tham số.
Ghi rõ tham số nào được expose trong bản from-scratch.
Ghi rõ tham số nào chỉ là tham khảo từ API tương tự.
Bước 4. Đặt recall target
Đặt RECALL_TARGET bằng 0.85.
Threshold selection ưu tiên candidate đạt recall target.
Nếu nhiều candidate đạt target, chọn candidate accuracy và F1 tốt hơn.
Nếu không candidate nào đạt target, chọn candidate có F1 tốt nhất.
Bước 5. Chuẩn hóa cách score model
Complement Naive Bayes dùng spam_probability.
Linear SVM dùng decision_function.
Tạo score kind để build threshold grid phù hợp.
Không so sánh trực tiếp probability của NB với decision score của SVM.
Bước 6. Kết luận optuna v2
Model selection trở nên minh bạch hơn vì có baseline default để so sánh.
Nếu Optuna không cải thiện default, notebook có cơ sở chọn default branch.
Nếu SVM có recall cao nhưng F1 hoặc accuracy thấp hơn, notebook vẫn có bảng để giải thích trade-off.
