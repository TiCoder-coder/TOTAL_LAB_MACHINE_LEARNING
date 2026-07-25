Phiên bản v2. Train Complement Naive Bayes from scratch trên feature đã chọn
Bước 1. Xác định mục tiêu nâng cấp so với train v1
Cập nhật train flow theo notebook hiện tại.
Sử dụng feature sau SHAP TOP_K selection.
Tách rõ train model và validation threshold selection.
Bước 2. Chuẩn bị input cho train
Sử dụng X_train và y_train.
Sử dụng X_val và y_val để chọn threshold.
Không sử dụng X_test trong quá trình train.
Kiểm tra X_train, X_val và X_test có cùng số feature.
Bước 3. Kiểm tra feature trước train
Kiểm tra tất cả feature không âm.
Kiểm tra không có NaN.
Kiểm tra số cột của X_train khớp selected feature count.
Kiểm tra y_train chỉ gồm 0 và 1.
Bước 4. Khởi tạo ComplementNaiveBayes
Tạo model với alpha đã chọn từ model selection.
Nếu chưa có alpha tốt nhất, dùng alpha mặc định.
Ghi nhận alpha là tham số smoothing.
Bước 5. Fit model
Tính class prior từ y_train.
Tính complement counts cho từng class.
Áp dụng alpha smoothing.
Tính feature_log_prob_.
Lưu classes_, class_log_prior_ và feature_log_prob_.
Bước 6. Predict validation scores
Gọi predict_proba trên X_val.
Trích xác suất Spam.
Sweep threshold trên validation.
Tính accuracy, precision, recall, F1 và F2 theo từng threshold.
Bước 7. Chọn threshold cuối cho NB
Ưu tiên threshold đạt recall target.
Trong các threshold đạt target, chọn threshold có accuracy/F1 tốt.
Lưu best_threshold.
Không chọn threshold bằng test set.
Bước 8. Kết luận train v2
Sau bước này, model NB đã được fit trên train set.
Threshold NB đã được chọn bằng validation set.
Model sẵn sàng để đánh giá trên test set.
