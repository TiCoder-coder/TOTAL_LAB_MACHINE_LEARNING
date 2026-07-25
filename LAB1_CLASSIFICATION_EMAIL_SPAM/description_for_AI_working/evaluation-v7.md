Phiên bản v7. Chuẩn hóa phần inference/deployment sau evaluation
Bước 1. Xác định mục tiêu sau evaluation
Sau khi đánh giá test set, cần kiểm tra model có thể dùng cho email mới không.
Inference không thay thế evaluation mà chỉ chứng minh pipeline hoạt động end-to-end.
Bước 2. Chuẩn bị sample emails
Tạo một vài email mẫu có tín hiệu spam rõ.
Tạo một vài email mẫu ham bình thường.
Giữ raw_text_preview để người xem hiểu nội dung đầu vào.
Bước 3. Transform sample emails
Áp dụng prepare_feature_frame.
Tạo model_text giống training flow.
Transform bằng word TF-IDF và char TF-IDF đã fit từ train.
Tạo keyword và numeric features.
Áp dụng selected feature indices từ SHAP TOP_K.
Bước 4. Kiểm tra alignment
Kiểm tra full feature shape.
Kiểm tra selected feature shape.
So sánh selected feature count với expected model feature count.
Nếu shape lệch, dừng inference và yêu cầu chạy lại feature/model cells.
Bước 5. Predict bằng NB và SVM
NB trả spam_probability.
SVM trả svm_decision_score.
Mỗi model dùng threshold riêng đã chọn từ validation.
Tạo decision_margin bằng score trừ threshold.
Bước 6. Diễn giải kết quả sample
Nếu decision_margin dương, dự đoán Spam.
Nếu decision_margin âm, dự đoán Ham.
Không dùng 4 sample emails để quyết định model nào tốt hơn.
Model nào tốt hơn phải dựa vào validation/test comparison.
Bước 7. Kết luận evaluation v7
Version này khép lại evaluation bằng inference readiness.
Nó chứng minh deployment bundle dùng đúng vocabulary, scaler, selected features, model và threshold đã học từ training flow.
