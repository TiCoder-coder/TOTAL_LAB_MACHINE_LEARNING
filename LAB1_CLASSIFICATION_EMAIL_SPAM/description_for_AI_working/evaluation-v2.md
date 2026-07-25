Phiên bản v2. Đánh giá Complement Naive Bayes trên test set
Bước 1. Xác định mục tiêu nâng cấp so với evaluation v1
Đánh giá test set bằng threshold đã chọn từ validation.
Không chọn lại threshold bằng test.
Tính đầy đủ metric cho lớp Spam và Ham.
Bước 2. Chuẩn bị test input
Sử dụng X_test và y_test.
Kiểm tra số feature của X_test khớp model.
Kiểm tra X_test đã qua SHAP TOP_K selection nếu model train trên selected features.
Bước 3. Tính probability và prediction
Gọi model.predict_proba(X_test).
Lấy spam probability.
So sánh với best_threshold.
Tạo y_test_pred.
Bước 4. Tính confusion matrix
Tính TN.
Tính FP.
Tính FN.
Tính TP.
Tạo ma trận 2x2.
Bước 5. Tính point metrics
Tính accuracy.
Tính precision Spam.
Tính recall Spam.
Tính specificity Ham.
Tính F1.
Tính F2.
Tính balanced accuracy.
Bước 6. Tính error metrics
Tính false positive rate.
Tính false negative rate.
Tính negative predictive value.
Tính support Ham và support Spam.
Bước 7. Tính curve metrics
Tính ROC curve.
Tính ROC AUC.
Tính precision-recall curve.
Tính PR AUC.
Tính average precision.
Bước 8. Trực quan kết quả
Vẽ confusion matrix counts.
Vẽ confusion matrix normalized.
Vẽ ROC curve.
Vẽ Precision-Recall curve.
Bước 9. Kết luận evaluation v2
NB được đánh giá cuối bằng test set.
Threshold đến từ validation.
Kết quả test phản ánh hiệu năng khách quan hơn so với validation.
