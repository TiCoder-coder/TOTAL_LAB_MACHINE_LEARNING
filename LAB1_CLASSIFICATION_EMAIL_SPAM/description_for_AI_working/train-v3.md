Phiên bản v3. Train Linear SVM from scratch để so sánh với Naive Bayes
Bước 1. Xác định mục tiêu nâng cấp so với train v2
Bổ sung Linear SVM làm mô hình so sánh.
Giữ cùng feature set với Naive Bayes để so sánh công bằng.
SVM dùng decision score thay vì probability.
Bước 2. Chuẩn bị input cho SVM
Sử dụng X_train và y_train.
Sử dụng X_val và y_val để chọn threshold.
Chuyển X_train sang sparse matrix nếu cần.
Kiểm tra số feature khớp với NB.
Bước 3. Khởi tạo LinearSVMFromScratch
Khai báo C.
Khai báo class_weight.
Khai báo learning_rate.
Khai báo max_iter.
Khai báo tol.
Khai báo random_state.
Bước 4. Fit SVM
Chuyển label 0/1 thành -1/+1 nếu thuật toán cần.
Tối ưu squared hinge loss.
Cập nhật weights theo nhiều iteration.
Dùng regularization để kiểm soát overfitting.
Lưu weights, bias và n_features_in_.
Bước 5. Tính decision score trên validation
Gọi decision_function trên X_val.
Score càng cao thì càng nghiêng về Spam.
Không diễn giải score này như xác suất.
Bước 6. Chọn threshold cho SVM
Build threshold grid từ validation decision scores.
Sweep threshold.
Tính precision, recall, F1 và F2.
Chọn threshold theo recall target.
Lưu best_svm_threshold.
Bước 7. Kết luận train v3
SVM được train cùng feature set với NB.
SVM có threshold riêng vì score scale khác NB.
Kết quả SVM sẽ được so sánh với NB ở validation và test.
