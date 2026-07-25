Phiên bản v4. Final selected model evaluation và threshold diagnostics
Bước 1. Xác định mục tiêu nâng cấp so với evaluation v3
Đánh giá model được chọn cuối cùng từ validation.
Hiển thị rõ algorithm, branch và threshold đã được chọn trước test.
Bước 2. Xác định final selected model
Lấy final_selected_model.
Lấy final_selected_algorithm.
Lấy final_selected_branch.
Lấy final_selected_threshold.
Xác định score type là spam_probability hoặc decision_function.
Bước 3. Tạo prediction trên test
Tính test scores.
So sánh với final_selected_threshold.
Tạo final_selected_y_test_pred.
Bước 4. Tạo bảng final selected metrics
Tính accuracy.
Tính precision.
Tính recall.
Tính specificity.
Tính F1 và F2.
Tính balanced accuracy.
Tính MCC và Cohen Kappa.
Bước 5. Threshold sensitivity diagnostic
Sweep nhiều threshold trên test chỉ để phân tích.
Không dùng kết quả này để chọn lại threshold.
Hiển thị top threshold theo F1 hoặc F2 để người xem hiểu độ nhạy.
Đánh dấu validation-selected threshold.
Bước 6. Trực quan final selected model
Vẽ confusion matrix.
Vẽ ROC curve.
Vẽ PR curve.
Đánh dấu selected threshold trên curve nếu có.
Bước 7. Kết luận evaluation v4
Final selected model được đánh giá đúng quy trình.
Test threshold diagnostic chỉ dùng để giải thích, không dùng để tune.
